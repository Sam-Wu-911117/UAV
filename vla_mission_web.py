#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import atexit
import json
import math
import os
import signal
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import cv2
import numpy as np
from PIL import Image

from vla_solar_planner import (
    run_stage1_vlm,
    run_stage2_geometry,
    run_stage3_boustrophedon,
    draw_waypoint_visualization,
)

WEB_HOST = "127.0.0.1"
WEB_PORT = 18080


# ==========================================
# 1. 相機幾何換算
# ==========================================
def compute_aerial_scale(img_path, capture_alt_m, fov_h_deg=69.0):
    with Image.open(img_path) as im:
        img_w, img_h = im.size
    ground_width_m = 2.0 * float(capture_alt_m) * math.tan(math.radians(float(fov_h_deg) / 2.0))
    m_per_px = ground_width_m / float(img_w)
    return (img_w / 2.0, img_h / 2.0), m_per_px


def pixels_to_enu_from_pose(waypoints_uv, center_uv, scale_m_per_px, inspect_alt_m, cam_e, cam_n, cam_yaw_deg):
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


def resolve_default_image_path():
    for candidate in ("PV_panel_resized.jpg", "PV_panel.png", "PV_panel.jpg"):
        if os.path.exists(candidate):
            return candidate
    return "PV_panel_resized.jpg"


# ==========================================
# 2. 巡檢後端控制器
# ==========================================
class GroundStationBackend:
    def __init__(self):
        self.lock = threading.Lock()

        self.is_connected = True
        self.conn_text = "🟢 系統已就緒"
        self.conn_level = "ok"

        self.is_planning = False
        self.is_flying = False

        self.settings = {
            "auto_img_path": resolve_default_image_path(),
            "capture_alt_m": 25.0,
            "camera_fov_h_deg": 69.0,
            "img_yaw_deg": 0.0,
        }

        self.alt_m = 7.0
        self.capture_pose = None

        self.aerial_state = "waiting"
        self.aerial_img_path = None
        self.aerial_version = 0

        self.result_state = "waiting"
        self.result_img_path = "vla_waypoint_result.png"
        self.result_version = 0
        self.ready_enu_waypoints = []

        init_path = self.settings["auto_img_path"].strip()
        self._last_img_mtime = os.path.getmtime(init_path) if os.path.exists(init_path) else 0.0
        self._watcher_active = True

        threading.Thread(target=self._aerial_image_watcher, daemon=True).start()

    def get_state(self):
        with self.lock:
            return {
                "is_connected": self.is_connected,
                "conn_text": self.conn_text,
                "conn_level": self.conn_level,
                "is_planning": self.is_planning,
                "is_flying": self.is_flying,
                "aerial_state": self.aerial_state,
                "aerial_version": self.aerial_version,
                "result_state": self.result_state,
                "result_version": self.result_version,
            }

    def _aerial_image_watcher(self):
        while self._watcher_active:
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
        self.capture_pose = {
            "e": 0.0,
            "n": 0.0,
            "z": round(float(self.settings["capture_alt_m"]), 2),
            "yaw_deg": round(float(self.settings["img_yaw_deg"]), 1),
        }

    def trigger_aerial_received(self, img_path=None):
        target_path = (img_path or self.settings["auto_img_path"]).strip()
        if not target_path or not os.path.exists(target_path):
            target_path = resolve_default_image_path()
            self.settings["auto_img_path"] = target_path
        if not os.path.exists(target_path):
            return

        with self.lock:
            self.aerial_state = "receiving"
            self._snapshot_capture_pose_locked()

        def _finish():
            time.sleep(0.4)
            with self.lock:
                self.aerial_img_path = target_path
                self.aerial_state = "ready"
                self.aerial_version += 1
            self.start_route_planning()

        threading.Thread(target=_finish, daemon=True).start()

    def start_route_planning(self):
        with self.lock:
            if self.is_planning:
                return
            img_path = self.settings["auto_img_path"].strip()
            if not img_path or not os.path.exists(img_path):
                img_path = resolve_default_image_path()
                self.settings["auto_img_path"] = img_path
            if not os.path.exists(img_path):
                return
            if self.capture_pose is None:
                self._snapshot_capture_pose_locked()

            self.is_planning = True
            self.result_state = "planning"
            plan_ctx = (
                img_path,
                dict(self.capture_pose),
                float(self.settings["camera_fov_h_deg"]),
                float(self.alt_m),
            )

        threading.Thread(target=self._planner_worker, args=(plan_ctx,), daemon=True).start()

    def _planner_worker(self, plan_ctx):
        try:
            img_path, cap_pose, fov_h_deg, alt_m = plan_ctx
            instruction = f"規劃巡檢路線高度為{alt_m:g}m，類牛耕法，從左上角開始。"

            center_uv, scale_m_per_px = compute_aerial_scale(
                img_path,
                capture_alt_m=cap_pose["z"],
                fov_h_deg=fov_h_deg,
            )

            with self.lock:
                self.aerial_img_path = img_path
                self.aerial_state = "ready"
                self.aerial_version += 1

            mission_config = run_stage1_vlm(img_path, instruction)
            img, _mask, rows_info = run_stage2_geometry(img_path)
            waypoints_uv, _wp_array, segment_types = run_stage3_boustrophedon(
                rows_info,
                mission_config,
                auto_send=False,
                altitude_m=alt_m,
            )

            vis = draw_waypoint_visualization(img, waypoints_uv, segment_types)
            out_img = "vla_waypoint_result.png"
            cv2.imwrite(out_img, vis)

            enu_wps = pixels_to_enu_from_pose(
                waypoints_uv,
                center_uv=center_uv,
                scale_m_per_px=scale_m_per_px,
                inspect_alt_m=alt_m,
                cam_e=cap_pose["e"],
                cam_n=cap_pose["n"],
                cam_yaw_deg=cap_pose["yaw_deg"],
            )
            np.savetxt(
                "pv_boustrophedon_waypoints.csv",
                np.array(enu_wps),
                delimiter=",",
                header="X_m,Y_m,Z_m",
                comments="",
            )

            with self.lock:
                self.ready_enu_waypoints = enu_wps
                self.result_img_path = out_img
                self.result_state = "ready"
                self.result_version += 1
                self.is_planning = False
        except Exception as e:
            print(f"[規劃錯誤] {e}")
            with self.lock:
                self.is_planning = False
                self.result_state = "waiting" if not self.ready_enu_waypoints else "ready"

    def dispatch_rtl(self):
        with self.lock:
            self.is_flying = False

    def shutdown(self):
        self._watcher_active = False


# ==========================================
# 3. 一般使用者網頁介面（淺色主題）
# ==========================================
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>太陽能板無人機智慧巡檢系統</title>
<style>
  :root {
    --bg: #f1f5f9;
    --panel: #ffffff;
    --card: #f8fafc;
    --border: #cbd5e1;
    --text: #0f172a;
    --muted: #475569;
    --accent: #0284c7;
    --green: #15803d;
    --amber: #b45309;
    --red: #dc2626;
    --shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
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
  .topbar {
    display: flex; align-items: center; justify-content: space-between;
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 0 16px; gap: 12px;
    box-shadow: var(--shadow);
  }
  .brand { display: flex; align-items: center; gap: 12px; flex-shrink: 0; }
  .brand-title { font-size: 16px; font-weight: 800; color: var(--text); }
  .conn-pill {
    font-size: 13px; font-weight: 700; padding: 4px 10px;
    border-radius: 999px; background: #f8fafc; border: 1px solid var(--border);
  }
  .conn-ok { color: var(--green); background: #f0fdf4; border-color: rgba(21,128,61,0.35); }
  .conn-warn { color: var(--amber); background: #fffbeb; border-color: rgba(180,83,9,0.35); }
  .conn-err { color: var(--red); background: #fef2f2; border-color: rgba(220,38,38,0.35); }

  .app { display: grid; grid-template-columns: 375px 1fr; gap: 10px; min-height: 0; }
  .sidebar {
    display: flex; flex-direction: column; gap: 10px;
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px; overflow: hidden;
    box-shadow: var(--shadow);
  }
  .card {
    background: var(--card); border: 1px solid #e2e8f0;
    border-radius: 8px; padding: 12px;
  }
  .card-title { font-size: 13.5px; font-weight: 700; color: var(--accent); margin-bottom: 10px; }
  .voice-hint {
    font-size: 14px; color: var(--muted); margin-bottom: 10px; line-height: 1.5;
  }

  button {
    cursor: pointer; border: 1px solid var(--border); border-radius: 7px;
    background: #f1f5f9; color: var(--text); font-family: inherit;
    font-size: 14px; font-weight: 600; padding: 7px 12px;
    transition: background 0.15s, border-color 0.15s, transform 0.05s;
  }
  button:hover:not(:disabled) { background: #e2e8f0; }
  button:active:not(:disabled) { transform: scale(0.98); }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  .btn-mini { padding: 3px 8px; font-size: 12px; background: #ffffff; }

  .btn-voice {
    width: 100%; padding: 18px 12px; font-size: 18px; font-weight: 800;
    background: #0284c7; border-color: #0369a1; color: #ffffff;
  }
  .btn-voice:hover:not(:disabled) { background: #0369a1; }

  .btn-rtl {
    width: 100%; padding: 12px; font-size: 15px; font-weight: 700;
    background: #fef2f2; border-color: #fca5a5; color: #b91c1c;
  }
  .btn-rtl:hover:not(:disabled) { background: #dc2626; color: #ffffff; border-color: #b91c1c; }
  .btn-rtl.active-flight { background: #dc2626; color: #ffffff; border-color: #991b1b; }

  .main-area { display: grid; grid-template-rows: 1fr 1fr; gap: 10px; min-width: 0; min-height: 0; }
  .pane {
    display: flex; flex-direction: column;
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; overflow: hidden; min-width: 0; min-height: 0;
    box-shadow: var(--shadow);
  }
  .pane-header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 6px 12px; background: #f8fafc; border-bottom: 1px solid #e2e8f0;
    font-size: 13px; font-weight: 700; color: #1e293b; flex-shrink: 0; gap: 8px;
  }
  .pane-body {
    flex: 1; position: relative; background: #eef2f6;
    overflow: hidden; display: flex; align-items: center; justify-content: center;
  }

  .placeholder { color: #64748b; font-size: 16px; font-weight: 700; text-align: center; padding: 16px; }
  .placeholder.receiving { color: #15803d; }
  #aerialImg { width: 100%; height: 100%; object-fit: contain; display: none; }

  .zoom-controls { display: flex; align-items: center; gap: 6px; }
  .zoom-badge { font-size: 13px; font-weight: 700; color: var(--accent); min-width: 44px; text-align: right; }
  #resultViewport {
    width: 100%; height: 100%; position: relative; overflow: hidden;
    cursor: grab; user-select: none; display: flex; align-items: center; justify-content: center;
  }
  #resultViewport:active { cursor: grabbing; }
  #resultImg { position: absolute; top: 0; left: 0; transform-origin: 0 0; display: none; pointer-events: none; }
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div class="brand">
      <div class="brand-title">🛸 太陽能板無人機智慧巡檢系統</div>
      <div id="connLed" class="conn-pill conn-ok">🟢 系統已就緒</div>
    </div>
  </header>

  <div class="app">
    <aside class="sidebar">
      <div class="card">
        <div class="card-title">1. 語音操作</div>
        <div class="voice-hint">例如：「開始巡檢太陽能板」</div>
        <button id="btnVoice" class="btn-voice" type="button">🎤 語音輸入</button>
      </div>

      <div class="card">
        <div class="card-title">2. 安全控制</div>
        <button id="btnRtl" class="btn-rtl" onclick="triggerRtl()">🛑 緊急返航</button>
      </div>
    </aside>

    <main class="main-area">
      <section class="pane">
        <div class="pane-header">
          <span>📷 高空拍攝畫面</span>
        </div>
        <div class="pane-body">
          <div id="aerialPlaceholder" class="placeholder">📡 等待無人機回傳高空畫面...</div>
          <img id="aerialImg" alt="高空拍攝畫面" />
        </div>
      </section>

      <section class="pane">
        <div class="pane-header">
          <span>🗺️ 智慧巡檢路線圖（滾輪縮放／左鍵拖曳）</span>
          <div class="zoom-controls">
            <button class="btn-mini" onclick="zoomResult(1.25)">🔍 放大</button>
            <button class="btn-mini" onclick="zoomResult(0.8)">🔎 縮小</button>
            <button class="btn-mini" onclick="resetResultView()">↺ 重置</button>
            <span id="lblZoom" class="zoom-badge">100%</span>
          </div>
        </div>
        <div class="pane-body">
          <div id="resultViewport">
            <div id="resultPlaceholder" class="placeholder">🗺️ 收到高空畫面後將自動規劃巡檢路線</div>
            <img id="resultImg" alt="智慧巡檢路線圖" />
          </div>
        </div>
      </section>
    </main>
  </div>
</div>

<script>
  let lastAerialVer = -1, lastResultVer = -1;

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
  async function triggerRtl() { await postJSON('/api/rtl'); }

  window.addEventListener('keydown', async (e) => {
    if (e.key === 'F5' || e.key === 'F2') {
      e.preventDefault();
      await postJSON('/api/simulate_receive');
    }
  });

  async function pollState() {
    try {
      const r = await fetch('/api/state');
      const st = await r.json();

      const led = document.getElementById('connLed');
      led.textContent = st.conn_text;
      led.className = 'conn-pill conn-' + st.conn_level;

      document.getElementById('btnRtl').classList.toggle('active-flight', st.is_flying);

      const aerialPh = document.getElementById('aerialPlaceholder');
      const aerialImg = document.getElementById('aerialImg');

      if (st.aerial_state === 'waiting') {
        aerialPh.style.display = 'block';
        aerialPh.className = 'placeholder';
        aerialPh.textContent = '📡 等待無人機回傳高空畫面...';
        aerialImg.style.display = 'none';
      } else if (st.aerial_state === 'receiving') {
        aerialPh.style.display = 'block';
        aerialPh.className = 'placeholder receiving';
        aerialPh.textContent = '📥 正在接收高空畫面...';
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
        resPh.textContent = '🗺️ 收到高空畫面後將自動規劃巡檢路線';
        resultImg.style.display = 'none';
      } else if (st.result_state === 'planning') {
        resPh.style.display = 'block';
        resPh.textContent = '⏳ 正在自動規劃巡檢路線...';
        resultImg.style.display = 'none';
      } else if (st.result_state === 'ready' && st.result_version !== lastResultVer) {
        lastResultVer = st.result_version;
        resPh.style.display = 'none';
        resultImg.onload = () => { resultImg.style.display = 'block'; resetResultView(); };
        resultImg.src = `/api/image/result?v=${st.result_version}`;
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
            if parsed.path == "/api/simulate_receive":
                BACKEND.trigger_aerial_received()
                self._send_json({"ok": True})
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
    print(f"🌐 太陽能板無人機智慧巡檢系統已啟動：{url}")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    finally:
        server.server_close()
        BACKEND.shutdown()


if __name__ == "__main__":
    main()