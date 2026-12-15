#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import atexit
import base64
import json
import math
import os
import posixpath
import re
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np
from PIL import Image
import sounddevice as sd
import speech_recognition as sr

WEB_HOST = "127.0.0.1"
WEB_PORT = 8080
VOICE_MAX_DURATION_SEC = 10


# ==========================================
# 1. 機載相機幾何換算與 TCP 通訊
# ==========================================
def compute_aerial_scale(img_path, capture_alt_m, fov_h_deg=69.0):
    """
    依據機載下視相機（D435i RGB, HFOV=69°）的取像高度與解析度，
    計算空拍圖每像素公尺數 (m_per_px) 與影像中心像素 (cx, cy)。
    """
    with Image.open(img_path) as im:
        img_w, img_h = im.size
    ground_width_m = 2.0 * float(capture_alt_m) * math.tan(math.radians(float(fov_h_deg) / 2.0))
    m_per_px = ground_width_m / float(img_w)
    return (img_w / 2.0, img_h / 2.0), m_per_px


def pixels_to_enu_from_pose(waypoints_uv, center_uv, scale_m_per_px, inspect_alt_m, cam_e, cam_n, cam_yaw_deg):
    """
    將像素航點以「拍照當下實機位姿 (cam_e, cam_n, cam_yaw_deg)」為錨點，
    轉換為本地 ENU 公尺座標 [E, N, Z]。
    """
    theta = -math.radians(float(cam_yaw_deg))
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    enu_wps = []
    for u, v in waypoints_uv:
        dx_px = float(u - center_uv[0])
        dy_px = -float(v - center_uv[1])
        east_m = float(cam_e) + scale_m_per_px * (cos_t * dx_px - sin_t * dy_px)
        north_m = float(cam_n) + scale_m_per_px * (sin_t * dx_px + cos_t * dy_px)
        enu_wps.append([round(east_m, 3), round(north_m, 3), float(inspect_alt_m)])
    return enu_wps


def is_tcp_open(host, port, timeout=0.8):
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def request_onboard_planner(pi_ip, planner_port, img_path, instruction, alt_m):
    with open(img_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode("utf-8")

    req_data = json.dumps({
        "instruction": instruction,
        "altitude_m": alt_m,
        "image_b64": img_b64
    }).encode("utf-8")

    with socket.create_connection((pi_ip, int(planner_port)), timeout=120) as sock:
        sock.sendall(struct.pack("!I", len(req_data)) + req_data)

        raw_len = bytearray()
        while len(raw_len) < 4:
            chunk = sock.recv(4 - len(raw_len))
            if not chunk:
                raise ConnectionError("機載端回傳長度中斷")
            raw_len.extend(chunk)
        resp_len = struct.unpack("!I", raw_len)[0]

        buf = bytearray()
        while len(buf) < resp_len:
            chunk = sock.recv(resp_len - len(buf))
            if not chunk:
                raise ConnectionError("機載端回傳資料中斷")
            buf.extend(chunk)

        return json.loads(buf.decode("utf-8"))


def parse_spoken_altitude(text, fallback_alt):
    cn_map = {"零": 0, "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
    m = re.search(r"(\d+(?:\.\d+)?)", text)
    if m:
        return float(m.group(1))
    for k, v in cn_map.items():
        if k in text:
            return float(v)
    return float(fallback_alt)


# ==========================================
# 2. VLA ＋ 軌跡追蹤後端控制器
# ==========================================
class GroundStationBackend:
    def __init__(self):
        self.lock = threading.Lock()
        self.proc_bridge = None
        self.proc_gc = None
        self.proc_planner = None

        self.is_connected = False
        self.conn_text = "🟡 系統連線中..."
        self.conn_level = "warn"  # warn | ok | err

        # 4 階段流程：1=高空取像, 2=VLA規劃, 3=軌跡追蹤, 4=返航降落
        self.current_step = 1
        self.is_planning = False
        self.is_flying = False
        self.is_recording = False
        self.voice_btn_text = "🎤 語音輸入"
        self._voice_stop_event = threading.Event()

        # 系統底層參數（由工程師於程式碼維護）
        self.settings = {
            "pi_ip": "127.0.0.1",
            "gcs_ip": "127.0.0.1",
            "gcs_port": 5007,
            "planner_port": 5008,
            "bridge_mode": "wsl",
            "ssh_user": "jetson",
            "bridge_path": "~/UAV/delaypackage_261213.py",
            "wsl_python": "python3",
            "auto_img_path": "PV_panel.png",
            "capture_alt_m": 25.0,
            "camera_fov_h_deg": 69.0,
            "img_yaw_deg": 0.0,
        }

        # 巡檢目標高度（預設 7m，可由語音修改）
        self.alt_m = 7.0

        # 無人機即時實機位姿（由 Port 5009 持續更新）
        self.live_e = 0.0
        self.live_n = 0.0
        self.live_z = 0.0
        self.live_yaw_deg = 0.0
        self.has_live_pose = False

        # 拍照當下鎖定的實機位姿（作為空拍圖對齊 ENU 的錨點）
        self.capture_pose = None

        self.extra_voice_note = ""
        self.last_voice_text = "（可說：高度 10 公尺／重新規劃／開始巡檢／返航）"
        self.status_text = "正在自動連線巡檢機..."

        # 空拍圖接收狀態：waiting | receiving | ready
        self.aerial_state = "waiting"
        self.aerial_img_path = None
        self.aerial_version = 0
        self.aerial_recv_time = ""

        # 航點結果圖狀態：waiting | planning | ready
        self.result_state = "waiting"
        self.result_img_path = "vla_waypoint_result.png"
        self.result_version = 0
        self.ready_enu_waypoints = []

        self.takeoff_confirm_seq = 0

        init_path = self.settings["auto_img_path"].strip()
        self._last_img_mtime = os.path.getmtime(init_path) if os.path.exists(init_path) else 0.0
        self._watcher_active = True

        threading.Thread(target=self._px4_telemetry_listener, daemon=True).start()
        threading.Thread(target=self._auto_connect_worker, daemon=True).start()

    def get_state(self):
        with self.lock:
            wp_count = len(self.ready_enu_waypoints)
            row_count = max(1, wp_count // 2) if wp_count > 0 else 0
            return {
                "is_connected": self.is_connected,
                "conn_text": self.conn_text,
                "conn_level": self.conn_level,
                "current_step": self.current_step,
                "is_planning": self.is_planning,
                "is_flying": self.is_flying,
                "is_recording": self.is_recording,
                "voice_btn_text": self.voice_btn_text,
                "alt_m": self.alt_m,
                "capture_pose": dict(self.capture_pose) if self.capture_pose else None,
                "last_voice_text": self.last_voice_text,
                "status_text": self.status_text,
                "aerial_state": self.aerial_state,
                "aerial_version": self.aerial_version,
                "aerial_recv_time": self.aerial_recv_time,
                "result_state": self.result_state,
                "result_version": self.result_version,
                "wp_count": wp_count,
                "row_count": row_count,
                "can_takeoff": self.is_connected and wp_count > 0 and (not self.is_planning),
                "takeoff_confirm_seq": self.takeoff_confirm_seq,
            }

    def _set_status(self, text):
        with self.lock:
            self.status_text = text

    def _launch_wsl_planner(self):
        bridge_path = self.settings["bridge_path"].strip()
        planner_dir = posixpath.dirname(bridge_path) or "~/UAV"
        py_bin = self.settings["wsl_python"].strip() or "python3"
        creation_flags = subprocess.CREATE_NEW_CONSOLE if sys.platform == "win32" else 0
        wsl_cmd = f"cd {planner_dir} && {py_bin} planner_agent.py; echo '--- 程式已結束 ---'; read -p '按 Enter 關閉視窗...'"
        self.proc_planner = subprocess.Popen(
            ["wsl", "-e", "bash", "-ic", wsl_cmd],
            creationflags=creation_flags
        )

    def _auto_connect_worker(self):
        time.sleep(0.3)
        gcs_ip = self.settings["gcs_ip"].strip()
        pi_ip = self.settings["pi_ip"].strip()
        planner_port = int(self.settings["planner_port"])
        bridge_path = self.settings["bridge_path"].strip()
        mode = self.settings["bridge_mode"]
        creation_flags = subprocess.CREATE_NEW_CONSOLE if sys.platform == "win32" else 0

        try:
            self._set_status("正在啟動橋接與軌跡追蹤控制器...")
            bridge_cmd_str = (
                f"source /opt/ros/humble/setup.bash && "
                f"source ~/ros2_ws/install/setup.bash 2>/dev/null || true; "
                f"python3 {bridge_path} --gcs-ip {gcs_ip}"
            )
            if mode == "wsl":
                cmd_bridge = ["wsl", "-e", "bash", "-lc", bridge_cmd_str]
            else:
                ssh_user = self.settings["ssh_user"].strip()
                cmd_bridge = ["ssh", f"{ssh_user}@{pi_ip}", bridge_cmd_str]
            self.proc_bridge = subprocess.Popen(cmd_bridge, creationflags=creation_flags)

            cmd_gc = [sys.executable, "vla_gc_261213_2.py", "--pi-ip", pi_ip, "--no-confirm"]
            self.proc_gc = subprocess.Popen(cmd_gc, creationflags=creation_flags)

            if mode == "wsl" and not is_tcp_open(pi_ip, planner_port, timeout=0.6):
                self._launch_wsl_planner()

            with self.lock:
                self.is_connected = True
                self.conn_text = "🟢 已自動連線"
                self.conn_level = "ok"
                self.current_step = 1
                self.status_text = "已自動連線，等待巡檢機高空取像回傳..."

            threading.Thread(target=self._aerial_image_watcher, daemon=True).start()
        except Exception as e:
            with self.lock:
                self.is_connected = False
                self.conn_text = "🔴 連線失敗"
                self.conn_level = "err"
                self.status_text = f"自動連線失敗（{e}）"

    def _aerial_image_watcher(self):
        while self._watcher_active and self.is_connected:
            try:
                img_path = self.settings["auto_img_path"].strip()
                if img_path and os.path.exists(img_path):
                    mtime = os.path.getmtime(img_path)
                    if mtime > self._last_img_mtime:
                        self._last_img_mtime = mtime
                        time.sleep(0.3)
                        self.trigger_aerial_received(img_path)
            except Exception:
                pass
            time.sleep(0.5)

    def _snapshot_capture_pose_locked(self):
        cam_e = self.live_e if self.has_live_pose else 0.0
        cam_n = self.live_n if self.has_live_pose else 0.0
        cam_z = self.live_z if (self.has_live_pose and self.live_z >= 2.0) else float(self.settings["capture_alt_m"])
        cam_yaw = self.live_yaw_deg if self.has_live_pose else float(self.settings["img_yaw_deg"])
        self.capture_pose = {
            "e": round(cam_e, 2),
            "n": round(cam_n, 2),
            "z": round(cam_z, 2),
            "yaw_deg": round(cam_yaw, 1),
        }

    def trigger_aerial_received(self, img_path=None):
        target_path = (img_path or self.settings["auto_img_path"]).strip()
        if not target_path or not os.path.exists(target_path):
            self._set_status(f"⚠️ 找不到空拍圖檔案（{target_path}），請確認巡檢機已回傳影像。")
            return

        now_str = time.strftime("%H:%M:%S")
        with self.lock:
            self.current_step = 1
            self.aerial_state = "receiving"
            self.aerial_recv_time = now_str
            self._snapshot_capture_pose_locked()
            self.status_text = f"📥 正在接收高空影像並綁定實機位姿（{now_str}）..."

        def _finish():
            time.sleep(0.6)
            with self.lock:
                self.aerial_img_path = target_path
                self.aerial_state = "ready"
                self.aerial_version += 1
                self.current_step = 2
                self.status_text = f"✅ 已接收高空影像（{now_str}），自動進行 VLA 路線規劃..."
            self.start_vla_planning()

        threading.Thread(target=_finish, daemon=True).start()

    def start_vla_planning(self):
        with self.lock:
            if self.is_planning:
                return
            img_path = self.settings["auto_img_path"].strip()
            if not img_path or not os.path.exists(img_path):
                self.status_text = f"⚠️ 尚未取得空拍圖（找不到 {img_path}）"
                return
            if self.capture_pose is None:
                self._snapshot_capture_pose_locked()

            self.is_planning = True
            self.current_step = 2
            self.result_state = "planning"
            plan_ctx = (
                img_path,
                dict(self.capture_pose),
                float(self.settings["camera_fov_h_deg"]),
                float(self.alt_m),
                self.extra_voice_note,
            )
            self.status_text = "正在執行 VLA 自主巡檢路線規劃..."

        threading.Thread(target=self._vla_worker, args=(plan_ctx,), daemon=True).start()

    def _vla_worker(self, plan_ctx):
        try:
            img_path, cap_pose, fov_h_deg, alt_m, voice_note = plan_ctx
            instruction = f"規劃巡檢路線高度為{alt_m:g}m，類牛耕法，從左上角開始。"
            if voice_note:
                instruction += f" {voice_note}"

            center_uv, scale_m_per_px = compute_aerial_scale(
                img_path,
                capture_alt_m=cap_pose["z"],
                fov_h_deg=fov_h_deg,
            )

            with self.lock:
                self.aerial_img_path = img_path
                self.aerial_state = "ready"
                self.aerial_version += 1

            pi_ip = self.settings["pi_ip"].strip()
            planner_port = int(self.settings["planner_port"])
            if self.settings["bridge_mode"] == "wsl" and not is_tcp_open(pi_ip, planner_port, timeout=0.6):
                if self.proc_planner is None or self.proc_planner.poll() is not None:
                    self._launch_wsl_planner()
                self._set_status("正在等待機載端 VLA 規劃引擎啟動...")
                ready = False
                for _ in range(60):
                    if is_tcp_open(pi_ip, planner_port, timeout=0.5):
                        ready = True
                        break
                    time.sleep(0.5)
                if not ready:
                    raise ConnectionError("Port 5008 逾時未就緒")

            resp = request_onboard_planner(pi_ip, planner_port, img_path, instruction, alt_m)
            if resp.get("status") != "ok":
                raise RuntimeError(resp.get("message", "路線規劃失敗"))

            waypoints_uv = [np.array(pt, dtype=int) for pt in resp["waypoints_uv"]]
            enu_wps = pixels_to_enu_from_pose(
                waypoints_uv,
                center_uv=center_uv,
                scale_m_per_px=scale_m_per_px,
                inspect_alt_m=alt_m,
                cam_e=cap_pose["e"],
                cam_n=cap_pose["n"],
                cam_yaw_deg=cap_pose["yaw_deg"],
            )
            np.savetxt("pv_boustrophedon_waypoints.csv", np.array(enu_wps), delimiter=",", header="X_m,Y_m,Z_m", comments="")

            out_img = "vla_waypoint_result.png"
            with open(out_img, "wb") as f:
                f.write(base64.b64decode(resp["vis_png_b64"]))

            # ====== 加在這裡（緊接在寫入 vla_waypoint_result.png 之後） ======
            if resp.get("aerial_png_b64"):
                cropped_aerial_path = "vla_aerial_cropped.png"
                with open(cropped_aerial_path, "wb") as f:
                    f.write(base64.b64decode(resp["aerial_png_b64"]))
                with self.lock:
                    self.aerial_img_path = cropped_aerial_path
                    self.aerial_version += 1
            # ===============================================================

            rows_est = max(1, len(enu_wps) // 2)
            with self.lock:
                self.ready_enu_waypoints = enu_wps
                self.result_img_path = out_img
                self.result_state = "ready"
                self.result_version += 1
                self.is_planning = False
                self.status_text = f"✅ 規劃完成：共 {rows_est} 排（{len(enu_wps)} 航點），巡檢高度 {alt_m:g}m"
        except Exception as e:
            with self.lock:
                self.is_planning = False
                self.result_state = "waiting" if not self.ready_enu_waypoints else "ready"
                self.status_text = f"規劃失敗：{e}"

    def toggle_voice(self):
        with self.lock:
            if self.is_recording:
                self._voice_stop_event.set()
                self.voice_btn_text = "⏳ 正在辨識語音..."
                return
            self.is_recording = True
            self._voice_stop_event.clear()
            self.status_text = "語音錄音中，說完再按一次按鈕即可立即辨識..."

        threading.Thread(target=self._voice_worker, daemon=True).start()

    def _voice_worker(self):
        fs = 16000
        frames = []

        def _audio_cb(indata, _frames, _time_info, _status):
            frames.append(indata.copy())

        try:
            with sd.InputStream(samplerate=fs, channels=1, dtype="int16", callback=_audio_cb):
                for remain in range(VOICE_MAX_DURATION_SEC, 0, -1):
                    with self.lock:
                        self.voice_btn_text = f"⏹ 停止錄音（剩餘 {remain} 秒）"
                    if self._voice_stop_event.wait(timeout=1.0):
                        break

            with self.lock:
                self.voice_btn_text = "⏳ 正在辨識語音..."

            if not frames:
                raise RuntimeError("未錄到聲音")

            audio_np = np.concatenate(frames, axis=0)
            audio = sr.AudioData(audio_np.tobytes(), fs, 2)
            raw_text = sr.Recognizer().recognize_google(audio, language="zh-TW")

            if any(kw in raw_text for kw in ("返航", "降落", "緊急停止", "中止")):
                with self.lock:
                    self.is_recording = False
                    self.voice_btn_text = "🎤 語音輸入"
                    self.last_voice_text = f"「{raw_text}」（已觸發緊急返航）"
                self.dispatch_rtl()
                return

            if any(kw in raw_text for kw in ("開始巡檢", "起飛", "出發")):
                with self.lock:
                    self.is_recording = False
                    self.voice_btn_text = "🎤 語音輸入"
                    self.last_voice_text = f"「{raw_text}」（請確認起飛視窗）"
                    self.takeoff_confirm_seq += 1
                return

            if any(kw in raw_text for kw in ("重新規劃", "重新產生")):
                with self.lock:
                    self.is_recording = False
                    self.voice_btn_text = "🎤 語音輸入"
                    self.last_voice_text = f"「{raw_text}」（觸發重新規劃）"
                self.start_vla_planning()
                return

            with self.lock:
                alt_val = parse_spoken_altitude(raw_text, self.alt_m)
                self.alt_m = alt_val
                self.extra_voice_note = raw_text
                self.last_voice_text = f"「{raw_text}」（巡檢高度 {alt_val:g}m）"
                self.is_recording = False
                self.voice_btn_text = "🎤 語音輸入"
                self.status_text = "語音辨識完成，正在自動重新規劃路線..."
            self.start_vla_planning()
        except Exception as e:
            with self.lock:
                self.is_recording = False
                self.voice_btn_text = "🎤 語音輸入"
                self.status_text = f"語音辨識失敗（{e}）"

    def dispatch_takeoff(self):
        with self.lock:
            if not self.is_connected or not self.ready_enu_waypoints:
                raise RuntimeError("系統尚未連線或尚未完成路線規劃")
            wps = list(self.ready_enu_waypoints)
            gcs_ip = self.settings["gcs_ip"].strip()
            gcs_port = int(self.settings["gcs_port"])

        payload = json.dumps({"waypoints": wps}).encode("utf-8")
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        for _ in range(3):
            sock.sendto(payload, (gcs_ip, gcs_port))
            time.sleep(0.05)
        sock.close()

        with self.lock:
            self.is_flying = True
            self.current_step = 3
            self.status_text = f"🚀 軌跡追蹤執行中：飛往 WP1 → WP{len(wps)}（高度 {self.alt_m:g}m）"
        return len(wps)

    def dispatch_rtl(self):
        with self.lock:
            gcs_ip = self.settings["gcs_ip"].strip()
            gcs_port = int(self.settings["gcs_port"])

        payload = json.dumps({"command": "RTL"}).encode("utf-8")
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        for _ in range(3):
            sock.sendto(payload, (gcs_ip, gcs_port))
            time.sleep(0.05)
        sock.close()

        with self.lock:
            self.is_flying = False
            self.current_step = 4
            self.status_text = "🛑 已發送緊急返航（RTL）指令，無人機正自主返航降落。"

    def _px4_telemetry_listener(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("0.0.0.0", 5009))
        except OSError:
            return
        while self._watcher_active:
            try:
                data, _ = sock.recvfrom(1024)
                pkt = json.loads(data.decode("utf-8"))
                with self.lock:
                    if "e" in pkt and "n" in pkt:
                        self.live_e = float(pkt["e"])
                        self.live_n = float(pkt["n"])
                        self.has_live_pose = True
                    elif "x" in pkt and "y" in pkt:
                        self.live_e = float(pkt["x"])
                        self.live_n = float(pkt["y"])
                        self.has_live_pose = True

                    if "z" in pkt:
                        self.live_z = float(pkt["z"])
                    elif "alt" in pkt:
                        self.live_z = float(pkt["alt"])

                    if "yaw_deg" in pkt:
                        self.live_yaw_deg = float(pkt["yaw_deg"])
                    elif "heading" in pkt:
                        self.live_yaw_deg = math.degrees(float(pkt["heading"]))
            except Exception:
                pass

    def shutdown(self):
        self._watcher_active = False
        self._voice_stop_event.set()
        for p in (self.proc_gc, self.proc_bridge, self.proc_planner):
            if p and p.poll() is None:
                try:
                    p.terminate()
                except Exception:
                    pass
        self.proc_gc = self.proc_bridge = self.proc_planner = None
        self.is_connected = False


# ==========================================
# 3. 無地圖極簡單頁網頁介面
# ==========================================
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>UAV 太陽能板 VLA 自主巡檢與軌跡追蹤</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --card: #162032;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #22c55e;
    --amber: #f59e0b;
    --red: #ef4444;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%; height: 100%; overflow: hidden;
    background: var(--bg); color: var(--text);
    font-family: "Microsoft JhengHei", "Segoe UI", sans-serif;
  }
  .shell {
    display: grid; grid-template-rows: 54px 1fr;
    width: 100vw; height: 100vh; padding: 8px 10px 10px; gap: 8px;
  }

  /* 頂部 4 階段流程列 */
  .topbar {
    display: flex; align-items: center; justify-content: space-between;
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 0 16px; gap: 12px;
  }
  .brand { display: flex; align-items: center; gap: 12px; flex-shrink: 0; }
  .brand-title { font-size: 16px; font-weight: 800; }
  .conn-pill {
    font-size: 13px; font-weight: 700; padding: 4px 10px;
    border-radius: 999px; background: #0f172a; border: 1px solid var(--border);
  }
  .conn-ok { color: var(--green); border-color: rgba(34,197,94,0.45); }
  .conn-warn { color: var(--amber); border-color: rgba(245,158,11,0.45); }
  .conn-err { color: var(--red); border-color: rgba(239,68,68,0.45); }

  .stepper { display: flex; align-items: center; gap: 8px; flex: 1; justify-content: flex-end; }
  .step {
    font-size: 13.5px; font-weight: 700; color: var(--muted);
    padding: 5px 13px; border-radius: 999px;
    background: #131c2e; border: 1px solid var(--border); white-space: nowrap;
  }
  .step.done { color: #86efac; border-color: rgba(34,197,94,0.4); background: rgba(22,163,74,0.14); }
  .step.active { color: #fff; border-color: var(--accent); background: #0284c7; box-shadow: 0 0 10px rgba(56,189,248,0.35); }
  .step-arrow { color: #475569; font-size: 12px; }

  .app { display: grid; grid-template-columns: 375px 1fr; gap: 10px; min-height: 0; }
  .sidebar {
    display: flex; flex-direction: column; gap: 10px;
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px; overflow: hidden;
  }
  .card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 8px; padding: 12px;
  }
  .card-title { font-size: 13.5px; font-weight: 700; color: var(--accent); margin-bottom: 10px; }

  button {
    cursor: pointer; border: 1px solid var(--border); border-radius: 7px;
    background: #273449; color: var(--text); font-family: inherit;
    font-size: 14px; font-weight: 600; padding: 7px 12px;
    transition: background 0.15s, transform 0.05s;
  }
  button:hover:not(:disabled) { background: #334561; }
  button:active:not(:disabled) { transform: scale(0.98); }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  .btn-mini { padding: 3px 8px; font-size: 12px; }

  .btn-voice {
    width: 100%; padding: 18px 12px; font-size: 18px; font-weight: 800;
    background: #0284c7; border-color: #38bdf8;
  }
  .btn-voice:hover:not(:disabled) { background: #0369a1; }
  .btn-voice.recording { background: #dc2626; border-color: #f87171; animation: pulse 1s infinite; }
  @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.78; } }

  .btn-row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 8px; }
  .btn-primary { background: #16a34a; border-color: #4ade80; padding: 12px; font-size: 15px; }
  .btn-primary:hover:not(:disabled) { background: #15803d; }
  .btn-secondary { padding: 12px; font-size: 15px; }
  .btn-rtl {
    width: 100%; padding: 10px; font-size: 14.5px; font-weight: 700;
    background: rgba(239,68,68,0.14); border-color: rgba(239,68,68,0.55); color: #fca5a5;
  }
  .btn-rtl:hover:not(:disabled) { background: #dc2626; color: #fff; border-color: #f87171; }
  .btn-rtl.active-flight { background: #dc2626; color: #fff; border-color: #fca5a5; }

  .status-card { flex: 1; display: flex; flex-direction: column; gap: 12px; overflow-y: auto; }
  .status-big { font-size: 16.5px; font-weight: 700; line-height: 1.6; word-break: break-word; }
  .voice-text { color: #e2e8f0; }
  .plan-text { color: #38bdf8; }
  .divider { height: 1px; background: var(--border); }

  /* 右側上下雙全寬視窗 */
  .main-area { display: grid; grid-template-rows: 1fr 1fr; gap: 10px; min-width: 0; min-height: 0; }
  .pane {
    display: flex; flex-direction: column;
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; overflow: hidden; min-width: 0; min-height: 0;
  }
  .pane-header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 6px 12px; background: #162032; border-bottom: 1px solid var(--border);
    font-size: 13px; font-weight: 700; color: #e2e8f0; flex-shrink: 0; gap: 8px;
  }
  .pane-body {
    flex: 1; position: relative; background: #0b1120;
    overflow: hidden; display: flex; align-items: center; justify-content: center;
  }
  .pose-badge { font-size: 12.5px; color: #86efac; font-weight: 600; white-space: nowrap; }

  .placeholder { color: #94a3b8; font-size: 16px; font-weight: 700; text-align: center; padding: 16px; }
  .placeholder.receiving { color: #4ade80; }
  #aerialImg { width: 100%; height: 100%; object-fit: contain; display: none; }

  .zoom-controls { display: flex; align-items: center; gap: 6px; }
  .zoom-badge { font-size: 13px; color: var(--accent); min-width: 44px; text-align: right; }
  #resultViewport {
    width: 100%; height: 100%; position: relative; overflow: hidden;
    cursor: grab; user-select: none; display: flex; align-items: center; justify-content: center;
  }
  #resultViewport:active { cursor: grabbing; }
  #resultImg { position: absolute; top: 0; left: 0; transform-origin: 0 0; display: none; pointer-events: none; }

  /* 起飛確認彈窗 */
  .modal-backdrop {
    position: fixed; inset: 0; background: rgba(2, 6, 23, 0.76);
    display: none; align-items: center; justify-content: center; z-index: 9999;
  }
  .modal-backdrop.open { display: flex; }
  .modal {
    width: 460px; max-width: 92vw; background: var(--panel);
    border: 1px solid var(--border); border-radius: 12px; padding: 20px;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.55);
  }
  .modal h3 { margin-bottom: 12px; color: var(--accent); font-size: 18px; }
  .modal-body { font-size: 15px; line-height: 1.75; margin-bottom: 16px; }
  .modal-actions { display: flex; justify-content: flex-end; gap: 8px; }
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div class="brand">
      <div class="brand-title">🛸 太陽能板 VLA 巡檢與軌跡追蹤</div>
      <div id="connLed" class="conn-pill conn-warn">🟡 系統連線中...</div>
    </div>

    <div class="stepper">
      <div id="step1" class="step active">1. 高空取像</div>
      <span class="step-arrow">➔</span>
      <div id="step2" class="step">2. VLA 規劃</div>
      <span class="step-arrow">➔</span>
      <div id="step3" class="step">3. 軌跡追蹤</div>
      <span class="step-arrow">➔</span>
      <div id="step4" class="step">4. 返航降落</div>
    </div>
  </header>

  <div class="app">
    <aside class="sidebar">
      <!-- 1. 語音輸入置頂 -->
      <div class="card">
        <div class="card-title">1. 語音任務控制</div>
        <button id="btnVoice" class="btn-voice" onclick="toggleVoice()">🎤 語音輸入</button>
      </div>

      <!-- 2. 任務執行與安全介入 -->
      <div class="card">
        <div class="card-title">2. 任務執行與安全介入</div>
        <div class="btn-row">
          <button id="btnPlan" class="btn-secondary" onclick="triggerPlan()">🔄 重新規劃</button>
          <button id="btnTakeoff" class="btn-primary" onclick="openTakeoffModal()" disabled>🚀 開始巡檢</button>
        </div>
        <button id="btnRtl" class="btn-rtl" onclick="triggerRtl()">🛑 緊急返航 (RTL)</button>
      </div>

      <!-- 3. 大字體語音內容與即時狀態 -->
      <div class="card status-card">
        <div class="card-title">語音內容與即時狀態</div>
        <div id="lblVoiceText" class="status-big voice-text">語音：（可說：高度 10 公尺／重新規劃／開始巡檢／返航）</div>
        <div class="divider"></div>
        <div id="lblStatus" class="status-big plan-text">正在自動連線巡檢機...</div>
      </div>
    </aside>

    <!-- 右側上下雙全寬視窗：上空拍圖、下航點結果圖 -->
    <main class="main-area">
      <section class="pane">
        <div class="pane-header">
          <span>📷 巡檢機回傳空拍圖</span>
          <span id="capturePoseBadge" class="pose-badge"></span>
        </div>
        <div class="pane-body">
          <div id="aerialPlaceholder" class="placeholder">📡 等待巡檢機高空取像回傳...</div>
          <img id="aerialImg" alt="空拍圖" />
        </div>
      </section>

      <section class="pane">
        <div class="pane-header">
          <span>🗺️ VLA 航點與追蹤目標（滾輪縮放／左鍵拖曳）</span>
          <div class="zoom-controls">
            <button class="btn-mini" onclick="zoomResult(1.25)">🔍 放大</button>
            <button class="btn-mini" onclick="zoomResult(0.8)">🔎 縮小</button>
            <button class="btn-mini" onclick="resetResultView()">↺ 重置</button>
            <span id="lblZoom" class="zoom-badge">100%</span>
          </div>
        </div>
        <div class="pane-body">
          <div id="resultViewport">
            <div id="resultPlaceholder" class="placeholder">🗺️ 接收到空拍圖後將自動執行 VLA 路線規劃</div>
            <img id="resultImg" alt="航點結果圖" />
          </div>
        </div>
      </section>
    </main>
  </div>
</div>

<!-- 開始巡檢最終確認彈窗 -->
<div id="modalTakeoff" class="modal-backdrop">
  <div class="modal">
    <h3>🚀 開始巡檢最終確認</h3>
    <div id="takeoffSummary" class="modal-body"></div>
    <div class="modal-actions">
      <button onclick="closeTakeoffModal()">取消</button>
      <button class="btn-primary" onclick="confirmTakeoff()">確認並開始軌跡追蹤</button>
    </div>
  </div>
</div>

<script>
  let lastState = null, lastAerialVer = -1, lastResultVer = -1, lastTakeoffConfirmSeq = 0;

  const viewport = document.getElementById('resultViewport');
  const resultImg = document.getElementById('resultImg');
  let baseScale = 1, zoomFactor = 1, panX = 0, panY = 0;
  let dragging = false, dragStartX = 0, dragStartY = 0;

  function applyResultTransform() {
    resultImg.style.transform = `translate(${panX}px, ${panY}px) scale(${baseScale * zoomFactor})`;
    document.getElementById('lblZoom').textContent = `${Math.round(zoomFactor * 100)}%`;
  }
  function resetResultView() {
    if (!resultImg.naturalWidth) return;
    const vw = viewport.clientWidth || 600, vh = viewport.clientHeight || 360;
    baseScale = Math.min(vw / resultImg.naturalWidth, vh / resultImg.naturalHeight) * 0.98;
    zoomFactor = 1.0;
    panX = (vw - resultImg.naturalWidth * baseScale) / 2;
    panY = (vh - resultImg.naturalHeight * baseScale) / 2;
    applyResultTransform();
  }
  function zoomResult(factor, cx = null, cy = null) {
    if (!resultImg.naturalWidth) return;
    const newZoom = Math.min(8.0, Math.max(0.5, zoomFactor * factor));
    const ratio = newZoom / zoomFactor;
    const rect = viewport.getBoundingClientRect();
    const ox = cx === null ? rect.width / 2 : cx, oy = cy === null ? rect.height / 2 : cy;
    panX = ox - (ox - panX) * ratio; panY = oy - (oy - panY) * ratio;
    zoomFactor = newZoom; applyResultTransform();
  }
  viewport.addEventListener('wheel', (e) => {
    e.preventDefault();
    const rect = viewport.getBoundingClientRect();
    zoomResult(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX - rect.left, e.clientY - rect.top);
  }, { passive: false });
  viewport.addEventListener('mousedown', (e) => {
    if (!resultImg.naturalWidth) return;
    dragging = true; dragStartX = e.clientX; dragStartY = e.clientY;
  });
  window.addEventListener('mousemove', (e) => {
    if (!dragging) return;
    panX += e.clientX - dragStartX; panY += e.clientY - dragStartY;
    dragStartX = e.clientX; dragStartY = e.clientY; applyResultTransform();
  });
  window.addEventListener('mouseup', () => { dragging = false; });

  async function postJSON(url, body = {}) {
    const r = await fetch(url, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body)
    });
    return r.json();
  }
  async function triggerPlan() { await postJSON('/api/plan'); }
  async function toggleVoice() { await postJSON('/api/voice/toggle'); }
  async function triggerRtl() { await postJSON('/api/rtl'); }

  // 隱藏快捷鍵 F2 / F5：觸發高空影像回傳過場與自動規劃
  window.addEventListener('keydown', async (e) => {
    if (e.key === 'F5' || e.key === 'F2') {
      e.preventDefault();
      await postJSON('/api/simulate_receive');
    }
  });

  function openTakeoffModal() {
    if (!lastState || !lastState.can_takeoff) return;
    document.getElementById('takeoffSummary').innerHTML = `
      請確認以下自主巡檢任務：<br><br>
      • <b>巡檢範圍</b>：共 ${lastState.row_count} 排太陽能板（${lastState.wp_count} 個航點）<br>
      • <b>巡檢高度</b>：${Number(lastState.alt_m).toFixed(1)} 公尺<br><br>
      確認場域淨空並立即開始自主巡檢？
    `;
    document.getElementById('modalTakeoff').classList.add('open');
  }
  function closeTakeoffModal() { document.getElementById('modalTakeoff').classList.remove('open'); }
  async function confirmTakeoff() {
    closeTakeoffModal();
    const res = await postJSON('/api/takeoff');
    if (res.error) alert(res.error);
  }

  async function pollState() {
    try {
      const r = await fetch('/api/state');
      const st = await r.json();
      lastState = st;

      const led = document.getElementById('connLed');
      led.textContent = st.conn_text;
      led.className = 'conn-pill conn-' + st.conn_level;

      for (let i = 1; i <= 4; i++) {
        const el = document.getElementById('step' + i);
        el.className = 'step' + (i < st.current_step ? ' done' : (i === st.current_step ? ' active' : ''));
      }

      const btnVoice = document.getElementById('btnVoice');
      btnVoice.textContent = st.voice_btn_text;
      btnVoice.classList.toggle('recording', st.is_recording);
      btnVoice.disabled = st.voice_btn_text.includes('正在辨識');

      document.getElementById('btnPlan').disabled = st.is_planning;
      document.getElementById('btnTakeoff').disabled = !st.can_takeoff;
      document.getElementById('btnRtl').classList.toggle('active-flight', st.is_flying);

      document.getElementById('lblVoiceText').textContent = '語音：' + st.last_voice_text;
      document.getElementById('lblStatus').textContent = st.status_text;

      // 空拍圖與取像位姿顯示
      const aerialPh = document.getElementById('aerialPlaceholder');
      const aerialImg = document.getElementById('aerialImg');
      const badge = document.getElementById('capturePoseBadge');
      if (st.capture_pose) {
        const p = st.capture_pose;
        badge.textContent = `取像高度 ${p.z}m｜航向 ${p.yaw_deg}°`;
      } else {
        badge.textContent = '';
      }

      if (st.aerial_state === 'waiting') {
        aerialPh.style.display = 'block';
        aerialPh.className = 'placeholder';
        aerialPh.textContent = '📡 等待巡檢機高空取像回傳...';
        aerialImg.style.display = 'none';
      } else if (st.aerial_state === 'receiving') {
        aerialPh.style.display = 'block';
        aerialPh.className = 'placeholder receiving';
        aerialPh.textContent = '📥 正在接收並解碼高空影像...';
        aerialImg.style.display = 'none';
      } else if (st.aerial_state === 'ready' && st.aerial_version !== lastAerialVer) {
        lastAerialVer = st.aerial_version;
        aerialPh.style.display = 'none';
        aerialImg.src = `/api/image/aerial?v=${st.aerial_version}`;
        aerialImg.style.display = 'block';
      }

      const resPh = document.getElementById('resultPlaceholder');
      if (st.result_state === 'waiting') {
        resPh.style.display = 'block';
        resPh.textContent = '🗺️ 接收到空拍圖後將自動執行 VLA 路線規劃';
        resultImg.style.display = 'none';
      } else if (st.result_state === 'planning') {
        resPh.style.display = 'block';
        resPh.textContent = '⏳ 正在執行 VLA 自主巡檢路線規劃...';
        resultImg.style.display = 'none';
      } else if (st.result_state === 'ready' && st.result_version !== lastResultVer) {
        lastResultVer = st.result_version;
        resPh.style.display = 'none';
        resultImg.onload = () => { resultImg.style.display = 'block'; resetResultView(); };
        resultImg.src = `/api/image/result?v=${st.result_version}`;
      }

      if (st.takeoff_confirm_seq > lastTakeoffConfirmSeq) {
        lastTakeoffConfirmSeq = st.takeoff_confirm_seq;
        if (st.can_takeoff) openTakeoffModal();
        else alert('請確認系統已連線且已完成路線規劃。');
      }
    } catch (_) {}
  }

  setInterval(pollState, 400);
  pollState();
</script>
</body>
</html>
"""


# ==========================================
# 4. HTTP 路由處理
# ==========================================
BACKEND = None


class WebHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_json(self, obj, status=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, path):
        if not path or not os.path.exists(path):
            self.send_error(404, "Image not found")
            return
        ext = os.path.splitext(path)[1].lower()
        ctype = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
        with open(path, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            data = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif parsed.path == "/api/state":
            self._send_json(BACKEND.get_state())
        elif parsed.path == "/api/image/aerial":
            with BACKEND.lock:
                p = BACKEND.aerial_img_path
            self._send_file(p)
        elif parsed.path == "/api/image/result":
            with BACKEND.lock:
                p = BACKEND.result_img_path
            self._send_file(p)
        else:
            self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)
        try:
            _ = self._read_json()
            if parsed.path == "/api/plan":
                BACKEND.start_vla_planning()
                self._send_json({"ok": True})
            elif parsed.path == "/api/voice/toggle":
                BACKEND.toggle_voice()
                self._send_json({"ok": True})
            elif parsed.path == "/api/simulate_receive":
                BACKEND.trigger_aerial_received()
                self._send_json({"ok": True})
            elif parsed.path == "/api/takeoff":
                cnt = BACKEND.dispatch_takeoff()
                self._send_json({"ok": True, "count": cnt})
            elif parsed.path == "/api/rtl":
                BACKEND.dispatch_rtl()
                self._send_json({"ok": True})
            else:
                self.send_error(404)
        except Exception as e:
            self._send_json({"ok": False, "error": str(e)}, status=400)


def main():
    global BACKEND
    BACKEND = GroundStationBackend()
    atexit.register(BACKEND.shutdown)

    def _sig_handler(_sig, _frame):
        BACKEND.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    server = ThreadingHTTPServer((WEB_HOST, WEB_PORT), WebHandler)
    url = f"http://{WEB_HOST}:{WEB_PORT}"
    print(f"🌐 UAV 太陽能板 VLA 巡檢與軌跡追蹤系統（無地圖極簡版）已啟動：{url}")
    print("💡 快捷鍵：F2 / F5 = 觸發高空影像回傳與實機位姿綁定")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    finally:
        server.server_close()
        BACKEND.shutdown()


if __name__ == "__main__":
    main()