#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import base64
import io
import json
import math
import os
import posixpath
import re
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
from PIL import Image, ImageTk
import sounddevice as sd
import speech_recognition as sr
import tkintermapview

TILE_SIZE = 256
VOICE_DURATION_SEC = 10
DEFAULT_PROMPT = "規劃巡檢路線高度為7m，類牛耕法，從左上角開始。"


# ==========================================
# 1. 地理投影與機載端 TCP 通訊
# ==========================================
def latlon_to_tile_xy(lat, lon, zoom):
    lat_rad = math.radians(lat)
    n = 2.0 ** zoom
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0 * n
    return x, y


def fetch_map_view_crop(center_lat, center_lon, home_lat, home_lon, zoom, view_w, view_h, crop_ratio=0.72, out_path="map_capture.png"):
    """
    依照地圖中心點、縮放層級與視窗大小裁切中央衛星畫面，
    並以起飛點 (home_lat, home_lon) 相對地圖中心的偏移精準換算像素座標 (home_u, home_v)。
    """
    zoom = min(20, max(15, int(round(zoom))))
    crop_ratio = min(1.0, max(0.25, float(crop_ratio)))

    eff_w = max(240, int(round(max(320, int(view_w)) * crop_ratio)))
    eff_h = max(240, int(round(max(320, int(view_h)) * crop_ratio)))

    cx_tile, cy_tile = latlon_to_tile_xy(center_lat, center_lon, zoom)
    hx_tile, hy_tile = latlon_to_tile_xy(home_lat, home_lon, zoom)

    tl_x = cx_tile - (eff_w / 2.0) / TILE_SIZE
    tl_y = cy_tile - (eff_h / 2.0) / TILE_SIZE
    br_x = cx_tile + (eff_w / 2.0) / TILE_SIZE
    br_y = cy_tile + (eff_h / 2.0) / TILE_SIZE

    tx_min, tx_max = int(math.floor(tl_x)), int(math.floor(br_x))
    ty_min, ty_max = int(math.floor(tl_y)), int(math.floor(br_y))

    full_w = (tx_max - tx_min + 1) * TILE_SIZE
    full_h = (ty_max - ty_min + 1) * TILE_SIZE
    mosaic = Image.new("RGB", (full_w, full_h))

    headers = {"User-Agent": "Mozilla/5.0"}
    for tx in range(tx_min, tx_max + 1):
        for ty in range(ty_min, ty_max + 1):
            url = f"https://mt0.google.com/vt/lyrs=s&hl=en&x={tx}&y={ty}&z={zoom}&s=Ga"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as resp:
                tile_img = Image.open(io.BytesIO(resp.read())).convert("RGB")
            mosaic.paste(tile_img, ((tx - tx_min) * TILE_SIZE, (ty - ty_min) * TILE_SIZE))

    crop_left = int(round((tl_x - tx_min) * TILE_SIZE))
    crop_top = int(round((tl_y - ty_min) * TILE_SIZE))
    cropped = mosaic.crop((crop_left, crop_top, crop_left + eff_w, crop_top + eff_h))
    cropped.save(out_path)

    home_u = (eff_w / 2.0) + (hx_tile - cx_tile) * TILE_SIZE
    home_v = (eff_h / 2.0) + (hy_tile - cy_tile) * TILE_SIZE
    m_per_px = 156543.03392 * math.cos(math.radians(center_lat)) / (2.0 ** zoom)

    return out_path, (home_u, home_v), m_per_px


def pixels_to_enu(waypoints_uv, uv_a, scale_m_per_px, alt_m, yaw_deg=0.0):
    """
    將像素航點轉換為相對起飛點的真實 ENU 公尺座標 [E, N, Z]。
    yaw_deg: 空拍圖正上方相對地圖正北的順時針偏角（度，例如機頭朝東為 90.0）。
    """
    theta = -math.radians(float(yaw_deg))
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    enu_wps = []
    for u, v in waypoints_uv:
        dx_px = float(u - uv_a[0])
        dy_px = -float(v - uv_a[1])
        east_m = scale_m_per_px * (cos_t * dx_px - sin_t * dy_px)
        north_m = scale_m_per_px * (sin_t * dx_px + cos_t * dy_px)
        enu_wps.append([round(east_m, 3), round(north_m, 3), float(alt_m)])
    return enu_wps


def is_tcp_open(host, port, timeout=0.8):
    """檢查遠端 TCP 服務埠是否已開啟"""
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def request_onboard_planner(pi_ip, planner_port, img_path, instruction, alt_m):
    """透過 TCP 將空拍圖與提示詞傳送至機載端 planner_agent.py"""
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
    """從語音辨識文字中擷取高度數值（公尺）"""
    cn_map = {"零": 0, "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
    m = re.search(r"(\d+(?:\.\d+)?)", text)
    if m:
        return float(m.group(1))
    for k, v in cn_map.items():
        if k in text:
            return float(v)
    return float(fallback_alt)


# ==========================================
# 2. VLA 無人機巡檢操作介面
# ==========================================
class VLAMissionUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("UAV 太陽能板 VLA 自主巡檢地面站")
        self.geometry("1600x920")

        self._configure_fonts()

        # 底層子程序與自動連線狀態
        self.proc_bridge = None
        self.proc_gc = None
        self.proc_planner = None
        self.is_connected = False
        self.is_planning = False
        self.protocol("WM_DELETE_WINDOW", self._on_closing)

        # 進階連線與自動空拍圖參數
        self.var_pi_ip = tk.StringVar(value="127.0.0.1")
        self.var_gcs_ip = tk.StringVar(value="127.0.0.1")
        self.var_gcs_port = tk.IntVar(value=5007)
        self.var_planner_port = tk.IntVar(value=5008)
        self.var_bridge_mode = tk.StringVar(value="wsl")
        self.var_ssh_user = tk.StringVar(value="jetson")
        self.var_bridge_path = tk.StringVar(value="~/UAV/delaypackage_261213.py")
        self.var_wsl_python = tk.StringVar(value="python3")
        self.var_auto_img_path = tk.StringVar(value="PV_panel.png")  # 自動讀取的空拍圖（若不存在則自動裁切衛星圖）

        # 巡檢高度、提示詞與起飛點座標
        self.var_alt = tk.DoubleVar(value=7.0)
        self.var_img_yaw_deg = tk.DoubleVar(value=0.0)  # 空拍圖上方相對正北的順時針偏角（度）
        self.var_lat = tk.DoubleVar(value=23.5628895)
        self.var_lon = tk.DoubleVar(value=120.4690680)
        self.var_zoom = tk.IntVar(value=20)
        self.current_prompt = DEFAULT_PROMPT
        self.last_voice_text = "（尚未語音輸入，使用預設：高度 7m、類牛耕法）"

        # 航點狀態
        self.ready_enu_waypoints = []

        # 航點結果圖縮放與平移狀態
        self.preview_pil_img = None
        self.base_scale = 1.0
        self.zoom_factor = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._drag_last = None
        self.tk_img = None
        self.tk_crop_img = None

        self._build_layout()

        # 啟動後自動連線、自動載入空拍圖並自動規劃
        self.px4_home_synced = False
        threading.Thread(target=self._px4_home_listener, daemon=True).start()
        self.after(300, lambda: threading.Thread(target=self._auto_connect_worker, daemon=True).start())

    def _configure_fonts(self):
        self.font_base = ("Microsoft JhengHei", 10)
        self.font_bold = ("Microsoft JhengHei", 10, "bold")
        self.font_action = ("Microsoft JhengHei", 11, "bold")
        self.font_voice_btn = ("Microsoft JhengHei", 12, "bold")
        self.font_status_lg = ("Microsoft JhengHei", 12, "bold")

        self.option_add("*Font", self.font_base)
        style = ttk.Style(self)
        style.configure(".", font=self.font_base)
        style.configure("TLabel", font=self.font_base)
        style.configure("TButton", font=self.font_base, padding=(4, 2))
        style.configure("Action.TButton", font=self.font_action, padding=(6, 6))
        style.configure("Voice.TButton", font=self.font_voice_btn, padding=(8, 10))
        style.configure("TLabelframe.Label", font=self.font_bold)

    def _build_layout(self):
        # 左側極簡控制面板
        left = ttk.Frame(self, padding=10, width=390)
        left.pack(side=tk.LEFT, fill=tk.Y)
        left.pack_propagate(False)

        # --- 區塊 1：起飛點與巡檢高度 ---
        f_home = ttk.LabelFrame(left, text="1. 起飛點與巡檢高度", padding=8)
        f_home.pack(fill=tk.X, pady=4)

        self._add_row(f_home, "起飛點緯度:", self.var_lat, label_w=11)
        self._add_row(f_home, "起飛點經度:", self.var_lon, label_w=11)

        zoom_row = ttk.Frame(f_home)
        zoom_row.pack(fill=tk.X, pady=3)
        ttk.Label(zoom_row, text="地圖縮放:", width=11).pack(side=tk.LEFT)
        ttk.Entry(zoom_row, textvariable=self.var_zoom, width=5).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(zoom_row, text="定位至起飛點", command=self._locate_map).pack(side=tk.RIGHT, expand=True, fill=tk.X)

        alt_row = ttk.Frame(f_home)
        alt_row.pack(fill=tk.X, pady=3)
        ttk.Label(alt_row, text="巡檢高度 (m):", width=11).pack(side=tk.LEFT)
        ttk.Entry(alt_row, textvariable=self.var_alt, width=8).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Label(alt_row, text="（可由語音設定）", foreground="gray").pack(side=tk.LEFT)

        # --- 區塊 2：單一語音輸入按鈕（無文字輸入框） ---
        f_voice = ttk.LabelFrame(left, text="2. 語音任務輸入", padding=8)
        f_voice.pack(fill=tk.X, pady=4)

        self.btn_voice = ttk.Button(
            f_voice,
            text="🎤 語音輸入",
            style="Voice.TButton",
            command=self._start_voice_input
        )
        self.btn_voice.pack(fill=tk.X, pady=2)

        # --- 區塊 3：任務執行 ---
        f_act = ttk.LabelFrame(left, text="3. 任務執行", padding=8)
        f_act.pack(fill=tk.X, pady=4)

        act_row = ttk.Frame(f_act)
        act_row.pack(fill=tk.X, pady=2)

        self.btn_plan = ttk.Button(act_row, text="🔄 重新產生", style="Action.TButton", command=self._start_vla_planning)
        self.btn_plan.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))

        self.btn_takeoff = ttk.Button(act_row, text="🚀 開始巡檢", style="Action.TButton", command=self._confirm_and_takeoff, state=tk.DISABLED)
        self.btn_takeoff.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))

        ttk.Button(f_act, text="⚙️ 進階設定", command=self._open_advanced_settings).pack(fill=tk.X, pady=(6, 0))

        # --- 底部大字體狀態區（顯示語音輸入文字＋規劃結果） ---
        f_status = ttk.LabelFrame(left, text="系統狀態與語音內容", padding=8)
        f_status.pack(fill=tk.BOTH, expand=True, pady=(6, 0))

        self.lbl_voice_text = ttk.Label(
            f_status,
            text=f"語音：{self.last_voice_text}",
            wraplength=345,
            foreground="#2c3e50",
            font=self.font_status_lg
        )
        self.lbl_voice_text.pack(anchor=tk.W, fill=tk.X, pady=(0, 10))

        ttk.Separator(f_status, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=4)

        self.lbl_status = ttk.Label(
            f_status,
            text="狀態：正在自動連線無人機...",
            wraplength=345,
            foreground="#0052cc",
            font=self.font_status_lg
        )
        self.lbl_status.pack(anchor=tk.W, fill=tk.X, pady=(6, 0))

        # 右側主視區：上排（左地圖、右自動取得的空拍圖）／下排（航點結果圖）
        right_area = ttk.Frame(self)
        right_area.pack(side=tk.RIGHT, expand=True, fill=tk.BOTH, padx=6, pady=6)

        top_row = ttk.Frame(right_area, height=340)
        top_row.pack(side=tk.TOP, fill=tk.X, expand=False, pady=(0, 6))
        top_row.pack_propagate(False)

        # 上左：衛星地圖（只選起飛點）
        pane_map = ttk.LabelFrame(top_row, text="🌍 衛星地圖（點擊選取起飛點）", padding=4)
        pane_map.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 3))

        self.map_widget = tkintermapview.TkinterMapView(pane_map, corner_radius=0, height=280)
        self.map_widget.pack(fill=tk.BOTH, expand=True)
        self.map_widget.set_tile_server("https://mt0.google.com/vt/lyrs=s&hl=en&x={x}&y={y}&z={z}&s=Ga", max_zoom=20)
        self.map_widget.set_position(self.var_lat.get(), self.var_lon.get())
        self.map_widget.set_zoom(self.var_zoom.get())
        self.home_marker = self.map_widget.set_marker(self.var_lat.get(), self.var_lon.get(), text="起飛點")
        self.map_widget.add_left_click_map_command(self._on_map_click)

        # 上右：自動取得的空拍圖
        pane_crop = ttk.LabelFrame(top_row, text="📷 空拍圖（自動取得）", padding=4)
        pane_crop.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(3, 0))

        self.crop_canvas = tk.Canvas(pane_crop, bg="#252525")
        self.crop_canvas.pack(fill=tk.BOTH, expand=True)

        # 下方：航點結果圖
        pane_preview = ttk.LabelFrame(right_area, text="🗺️ 航點結果圖（滾輪縮放／左鍵拖曳）", padding=4)
        pane_preview.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True)

        z_bar = ttk.Frame(pane_preview)
        z_bar.pack(fill=tk.X, pady=(0, 4))
        ttk.Button(z_bar, text="🔍 放大", command=lambda: self._zoom_preview(1.25)).pack(side=tk.LEFT, padx=2)
        ttk.Button(z_bar, text="🔎 縮小", command=lambda: self._zoom_preview(0.8)).pack(side=tk.LEFT, padx=2)
        ttk.Button(z_bar, text="↺ 重置視圖", command=self._reset_preview_zoom).pack(side=tk.LEFT, padx=2)
        self.lbl_zoom = ttk.Label(z_bar, text="100%", font=self.font_bold)
        self.lbl_zoom.pack(side=tk.RIGHT, padx=6)

        self.canvas = tk.Canvas(pane_preview, bg="#1e1e1e")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<MouseWheel>", self._on_canvas_wheel)

    def _add_row(self, parent, label_text, var, label_w=16):
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text=label_text, width=label_w).pack(side=tk.LEFT)
        ttk.Entry(row, textvariable=var).pack(side=tk.RIGHT, expand=True, fill=tk.X)

    def _open_advanced_settings(self):
        win = tk.Toplevel(self)
        win.title("進階連線設定")
        win.geometry("500x450")
        win.transient(self)
        win.grab_set()

        frame = ttk.Frame(win, padding=14)
        frame.pack(fill=tk.BOTH, expand=True)

        env_row = ttk.Frame(frame)
        env_row.pack(fill=tk.X, pady=4)
        ttk.Label(env_row, text="執行環境:", width=16).pack(side=tk.LEFT)
        ttk.Radiobutton(env_row, text="WSL", variable=self.var_bridge_mode, value="wsl").pack(side=tk.LEFT, padx=(0, 12))
        ttk.Radiobutton(env_row, text="SSH", variable=self.var_bridge_mode, value="ssh").pack(side=tk.LEFT)

        self._add_row(frame, "自動空拍圖路徑:", self.var_auto_img_path)
        self._add_row(frame, "機載 IP (PI_IP):", self.var_pi_ip)
        self._add_row(frame, "控制器 IP (GCS_IP):", self.var_gcs_ip)
        self._add_row(frame, "航點 UDP Port:", self.var_gcs_port)
        self._add_row(frame, "機載 Planner Port:", self.var_planner_port)
        self._add_row(frame, "橋接腳本路徑:", self.var_bridge_path)
        self._add_row(frame, "SSH 帳號:", self.var_ssh_user)
        self._add_row(frame, "機載 Python 路徑:", self.var_wsl_python)
        self._add_row(frame, "空拍圖偏角 (度,順時針):", self.var_img_yaw_deg)
        ttk.Button(frame, text="確定儲存", style="Action.TButton", command=win.destroy).pack(fill=tk.X, pady=(14, 0))

    def _update_takeoff_state(self):
        if self.is_connected and len(self.ready_enu_waypoints) > 0:
            self.btn_takeoff.config(state=tk.NORMAL)
        else:
            self.btn_takeoff.config(state=tk.DISABLED)

    # --- 自動連線並自動觸發首次規劃 ---
    def _auto_connect_worker(self):
        gcs_ip = self.var_gcs_ip.get().strip()
        pi_ip = self.var_pi_ip.get().strip()
        planner_port = int(self.var_planner_port.get())
        bridge_path = self.var_bridge_path.get().strip()
        mode = self.var_bridge_mode.get()
        creation_flags = subprocess.CREATE_NEW_CONSOLE if sys.platform == "win32" else 0

        try:
            self.after(0, lambda: self._set_status("狀態：正在啟動橋接與控制器..."))
            bridge_cmd_str = (
                f"source /opt/ros/humble/setup.bash && "
                f"source ~/ros2_ws/install/setup.bash 2>/dev/null || true; "
                f"python3 {bridge_path} --gcs-ip {gcs_ip}"
            )
            if mode == "wsl":
                cmd_bridge = ["wsl", "-e", "bash", "-lc", bridge_cmd_str]
            else:
                ssh_user = self.var_ssh_user.get().strip()
                cmd_bridge = ["ssh", f"{ssh_user}@{pi_ip}", bridge_cmd_str]
            self.proc_bridge = subprocess.Popen(cmd_bridge, creationflags=creation_flags)

            cmd_gc = [sys.executable, "vla_gc_261213_2.py", "--pi-ip", pi_ip, "--no-confirm"]
            self.proc_gc = subprocess.Popen(cmd_gc, creationflags=creation_flags)

            if mode == "wsl" and not is_tcp_open(pi_ip, planner_port, timeout=0.6):
                self._launch_wsl_planner()

            self.is_connected = True
            self.after(0, self._update_takeoff_state)
            self.after(0, lambda: self._set_status("狀態：已自動連線，正在自動取得空拍圖並規劃..."))
            # 連線完成後自動取得空拍圖並自動規劃
            self.after(600, self._start_vla_planning)
        except Exception as e:
            err_msg = str(e)
            self.after(0, lambda m=err_msg: self._set_status(f"狀態：自動連線失敗（{m}）"))

    def _disconnect_all(self):
        for p in (self.proc_gc, self.proc_bridge, self.proc_planner):
            if p and p.poll() is None:
                p.terminate()
        self.proc_gc = self.proc_bridge = self.proc_planner = None
        self.is_connected = False

    def _on_closing(self):
        self._disconnect_all()
        self.destroy()

    # --- 起飛點選取與空拍圖顯示 ---
    def _locate_map(self):
        lat, lon, zoom = float(self.var_lat.get()), float(self.var_lon.get()), int(self.var_zoom.get())
        self.map_widget.set_position(lat, lon)
        self.map_widget.set_zoom(zoom)
        self.home_marker.set_position(lat, lon)
        self._set_status(f"狀態：地圖已定位至起飛點 ({lat:.7f}, {lon:.7f})")

    def _on_map_click(self, coords):
        lat, lon = coords
        self.var_lat.set(round(lat, 7))
        self.var_lon.set(round(lon, 7))
        self.home_marker.set_position(lat, lon)
        self._set_status(f"狀態：已選取起飛點 ({lat:.7f}, {lon:.7f})")

    def _show_crop_image(self, img_path):
        pil_img = Image.open(img_path).convert("RGB")
        self.crop_canvas.update_idletasks()
        cw = max(240, self.crop_canvas.winfo_width())
        ch = max(200, self.crop_canvas.winfo_height())
        scale = min(cw / pil_img.width, ch / pil_img.height)
        nw = max(1, int(pil_img.width * scale))
        nh = max(1, int(pil_img.height * scale))
        resized = pil_img.resize((nw, nh), Image.Resampling.LANCZOS)
        self.tk_crop_img = ImageTk.PhotoImage(resized)
        self.crop_canvas.delete("all")
        self.crop_canvas.create_image(cw // 2, ch // 2, anchor=tk.CENTER, image=self.tk_crop_img)

    # --- 航點結果圖顯示與縮放拖曳 ---
    def _show_image_on_canvas(self, img_path):
        self.preview_pil_img = Image.open(img_path).convert("RGB")
        self.canvas.update_idletasks()
        cw = max(480, self.canvas.winfo_width())
        ch = max(320, self.canvas.winfo_height())
        self.base_scale = min(cw / self.preview_pil_img.width, ch / self.preview_pil_img.height, 1.0)
        self.zoom_factor = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._redraw_canvas()

    def _redraw_canvas(self):
        if self.preview_pil_img is None:
            return
        total_scale = self.base_scale * self.zoom_factor
        new_w = max(1, int(self.preview_pil_img.width * total_scale))
        new_h = max(1, int(self.preview_pil_img.height * total_scale))
        resized = self.preview_pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        self.tk_img = ImageTk.PhotoImage(resized)
        self.canvas.delete("all")
        self.canvas.create_image(self.pan_x, self.pan_y, anchor=tk.NW, image=self.tk_img)
        self.lbl_zoom.config(text=f"{int(round(self.zoom_factor * 100))}%")

    def _zoom_preview(self, factor, center_x=None, center_y=None):
        if self.preview_pil_img is None:
            return
        new_zoom = min(8.0, max(0.5, self.zoom_factor * factor))
        ratio = new_zoom / self.zoom_factor
        if center_x is None or center_y is None:
            center_x = self.canvas.winfo_width() / 2.0
            center_y = self.canvas.winfo_height() / 2.0
        self.pan_x = center_x - (center_x - self.pan_x) * ratio
        self.pan_y = center_y - (center_y - self.pan_y) * ratio
        self.zoom_factor = new_zoom
        self._redraw_canvas()

    def _reset_preview_zoom(self):
        self.zoom_factor = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._redraw_canvas()

    def _on_canvas_wheel(self, event):
        factor = 1.15 if event.delta > 0 else (1.0 / 1.15)
        self._zoom_preview(factor, event.x, event.y)

    def _on_canvas_press(self, event):
        self._drag_last = (event.x, event.y)

    def _on_canvas_drag(self, event):
        if self._drag_last is None or self.preview_pil_img is None:
            return
        dx = event.x - self._drag_last[0]
        dy = event.y - self._drag_last[1]
        self._drag_last = (event.x, event.y)
        self.pan_x += dx
        self.pan_y += dy
        self._redraw_canvas()

    # --- 單一語音輸入（同時解析高度與提示詞，完成後自動規劃） ---
    def _record_speech_zh(self):
        recognizer = sr.Recognizer()
        fs = 16000
        recording = sd.rec(int(VOICE_DURATION_SEC * fs), samplerate=fs, channels=1, dtype="int16")
        sd.wait()
        audio = sr.AudioData(recording.tobytes(), fs, 2)
        return recognizer.recognize_google(audio, language="zh-TW")

    def _start_voice_input(self):
        self.btn_voice.config(state=tk.DISABLED)
        self._set_status("狀態：語音錄音中，請說出巡檢指令與高度...")
        threading.Thread(target=self._voice_worker, daemon=True).start()

    def _voice_worker(self):
        try:
            text = self._record_speech_zh()
            alt_val = parse_spoken_altitude(text, self.var_alt.get())
            fixed_prompt = f"規劃巡檢路線高度為{alt_val:g}m，類牛耕法，起點由地圖取得。{text}"
            self.after(0, lambda t=text, a=alt_val, p=fixed_prompt: self._apply_voice_result(t, a, p))
        except Exception as e:
            err_msg = str(e)
            self.after(0, lambda m=err_msg: self._on_voice_error(m))

    def _apply_voice_result(self, raw_text, alt_val, prompt_text):
        self.btn_voice.config(state=tk.NORMAL)
        self.var_alt.set(alt_val)
        self.current_prompt = prompt_text
        self.last_voice_text = raw_text
        self.lbl_voice_text.config(text=f"語音：{raw_text}（高度 {alt_val:g}m）")
        self._set_status("狀態：語音辨識完成，正在自動重新規劃...")
        self._start_vla_planning()

    def _on_voice_error(self, err_msg):
        self.btn_voice.config(state=tk.NORMAL)
        self._set_status(f"狀態：語音辨識失敗（{err_msg}）")

    # --- 自動取得空拍圖並執行軌跡規劃 ---
    def _start_vla_planning(self):
        if self.is_planning:
            return
        self.is_planning = True
        self.btn_plan.config(state=tk.DISABLED)
        self.btn_takeoff.config(state=tk.DISABLED)

        map_center = self.map_widget.get_position()
        plan_ctx = (
            self.var_auto_img_path.get().strip(),
            float(map_center[0]),
            float(map_center[1]),
            float(self.var_lat.get()),
            float(self.var_lon.get()),
            int(self.map_widget.zoom),
            int(self.map_widget.winfo_width()),
            int(self.map_widget.winfo_height()),
            float(self.var_alt.get()),
            self.current_prompt,
        )
        self._set_status("狀態：正在自動取得空拍圖並執行軌跡規劃...")
        threading.Thread(target=self._vla_worker, args=(plan_ctx,), daemon=True).start()

    def _vla_worker(self, plan_ctx):
        try:
            auto_img_path, c_lat, c_lon, home_lat, home_lon, zoom, vw, vh, alt_m, cur_prompt = plan_ctx
            instruction = f"規劃巡檢路線高度為{alt_m:g}m，類牛耕法，從左上角開始。{cur_prompt}"

            # 換算地圖起飛點像素原點與比例尺；若本機存在自動空拍圖則直接讀取，否則自動裁切衛星圖
            map_crop_path, uv_a, scale_m_per_px = fetch_map_view_crop(
                c_lat, c_lon, home_lat, home_lon, zoom, vw, vh, crop_ratio=0.72
            )
            img_path = auto_img_path if (auto_img_path and os.path.exists(auto_img_path)) else map_crop_path
            self.after(0, lambda p=img_path: self._show_crop_image(p))

            pi_ip = self.var_pi_ip.get().strip()
            planner_port = int(self.var_planner_port.get())
            if self.var_bridge_mode.get() == "wsl" and not is_tcp_open(pi_ip, planner_port, timeout=0.6):
                if self.proc_planner is None or self.proc_planner.poll() is not None:
                    self._launch_wsl_planner()
                self.after(0, lambda: self._set_status("狀態：等待規劃引擎啟動..."))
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
                raise RuntimeError(resp.get("message", "軌跡規劃失敗"))

            waypoints_uv = [np.array(pt, dtype=int) for pt in resp["waypoints_uv"]]
            enu_wps = pixels_to_enu(
                waypoints_uv, uv_a, scale_m_per_px, alt_m,
                yaw_deg=float(self.var_img_yaw_deg.get())
            )
            self.ready_enu_waypoints = enu_wps
            np.savetxt("pv_boustrophedon_waypoints.csv", np.array(enu_wps), delimiter=",", header="X_m,Y_m,Z_m", comments="")

            out_img = "vla_waypoint_result.png"
            with open(out_img, "wb") as f:
                f.write(base64.b64decode(resp["vis_png_b64"]))

            self.after(0, lambda: self._on_plan_success(out_img, len(enu_wps), alt_m))
        except Exception as e:
            err_msg = str(e)
            self.after(0, lambda m=err_msg: self._on_plan_error(m))

    def _on_plan_success(self, out_img, wp_count, alt_m):
        self.is_planning = False
        self._show_image_on_canvas(out_img)
        self.btn_plan.config(state=tk.NORMAL)
        self._update_takeoff_state()
        self._set_status(f"規劃結果：完成（共 {wp_count} 個航點，高度 {alt_m:g}m）")

    def _on_plan_error(self, err_msg):
        self.is_planning = False
        self.btn_plan.config(state=tk.NORMAL)
        self._update_takeoff_state()
        self._set_status(f"規劃失敗：{err_msg}")

    # --- 開始巡檢 ---
    def _confirm_and_takeoff(self):
        if not self.is_connected or not self.ready_enu_waypoints:
            return
        gcs_ip = self.var_gcs_ip.get().strip()
        gcs_port = int(self.var_gcs_port.get())

        payload = json.dumps({"waypoints": self.ready_enu_waypoints}).encode("utf-8")
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        for _ in range(3):
            sock.sendto(payload, (gcs_ip, gcs_port))
            time.sleep(0.05)
        sock.close()
        self._set_status(f"狀態：已派發 {len(self.ready_enu_waypoints)} 個航點，開始巡檢")

    def _set_status(self, text):
        self.lbl_status.config(text=text)

    def _launch_wsl_planner(self):
        bridge_path = self.var_bridge_path.get().strip()
        planner_dir = posixpath.dirname(bridge_path) or "~/UAV"
        py_bin = self.var_wsl_python.get().strip() or "python3"
        creation_flags = subprocess.CREATE_NEW_CONSOLE if sys.platform == "win32" else 0
        wsl_cmd = f"cd {planner_dir} && {py_bin} planner_agent.py; echo '--- 程式已結束 ---'; read -p '按 Enter 關閉視窗...'"
        self.proc_planner = subprocess.Popen(
            ["wsl", "-e", "bash", "-ic", wsl_cmd],
            creationflags=creation_flags
        )

    def _px4_home_listener(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("0.0.0.0", 5009))
        while True:
            try:
                data, _ = sock.recvfrom(1024)
                pkt = json.loads(data.decode("utf-8"))
                if pkt.get("xy_global") and "ref_lat" in pkt and "ref_lon" in pkt:
                    lat = float(pkt["ref_lat"])
                    lon = float(pkt["ref_lon"])
                    self.after(0, lambda la=lat, lo=lon: self._apply_px4_home(la, lo))
            except Exception:
                pass

    def _apply_px4_home(self, lat, lon):
        self.var_lat.set(round(lat, 7))
        self.var_lon.set(round(lon, 7))
        self.home_marker.set_position(lat, lon)
        if not self.px4_home_synced:
            self.px4_home_synced = True
            self.map_widget.set_position(lat, lon)
            self._set_status(f"狀態：已自動取得 PX4 經緯度 ({lat:.7f}, {lon:.7f})")

if __name__ == "__main__":
    app = VLAMissionUI()
    app.mainloop()