#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import base64
import io
import json
import math
import posixpath
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk
import sounddevice as sd
import speech_recognition as sr
import tkintermapview

EARTH_RADIUS_M = 6378137.0
TILE_SIZE = 256


# ==========================================
# 1. 地理投影、兩點相似變換與機載端 TCP 通訊
# ==========================================
def latlon_to_tile_xy(lat, lon, zoom):
    lat_rad = math.radians(lat)
    n = 2.0 ** zoom
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0 * n
    return x, y


def fetch_map_view_crop(center_lat, center_lon, home_lat, home_lon, zoom, view_w, view_h, out_path="map_capture.png"):
    """
    依照地圖元件當前的中心點、縮放層級與視窗大小，精準裁切使用者放大後的衛星畫面。
    回傳：(圖片路徑, Home 點在裁切圖上的像素 (home_u, home_v), 每像素公尺數 m_per_px)
    """
    zoom = min(20, max(15, int(round(zoom))))
    view_w = max(320, int(view_w))
    view_h = max(320, int(view_h))

    cx_tile, cy_tile = latlon_to_tile_xy(center_lat, center_lon, zoom)
    hx_tile, hy_tile = latlon_to_tile_xy(home_lat, home_lon, zoom)

    # 計算目前視窗四個邊界對應的圖磚座標範圍
    tl_x = cx_tile - (view_w / 2.0) / TILE_SIZE
    tl_y = cy_tile - (view_h / 2.0) / TILE_SIZE
    br_x = cx_tile + (view_w / 2.0) / TILE_SIZE
    br_y = cy_tile + (view_h / 2.0) / TILE_SIZE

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

    # 依視窗範圍精準裁切
    crop_left = int(round((tl_x - tx_min) * TILE_SIZE))
    crop_top = int(round((tl_y - ty_min) * TILE_SIZE))
    cropped = mosaic.crop((crop_left, crop_top, crop_left + view_w, crop_top + view_h))
    cropped.save(out_path)

    # 計算 Home 點在此裁切圖上的精確像素座標（支援 Home 位於視窗外）
    home_u = (hx_tile - tl_x) * TILE_SIZE
    home_v = (hy_tile - tl_y) * TILE_SIZE
    m_per_px = 156543.03392 * math.cos(math.radians(center_lat)) / (2.0 ** zoom)

    return out_path, (home_u, home_v), m_per_px


def compute_2pt_transform(uv_a, uv_b, enu_a, enu_b):
    """兩點參考點 2D 相似變換：自動解算真實比例尺與任意旋轉角"""
    du = float(uv_b[0] - uv_a[0])
    dv_up = -float(uv_b[1] - uv_a[1])
    px_dist = math.hypot(du, dv_up)
    if px_dist < 1e-6:
        raise ValueError("參考點 A 與 B 像素距離過近，請重新選取。")
    dE = float(enu_b[0] - enu_a[0])
    dN = float(enu_b[1] - enu_a[1])
    real_dist = math.hypot(dE, dN)
    scale = real_dist / px_dist
    delta_theta = math.atan2(dN, dE) - math.atan2(dv_up, du)
    return scale, delta_theta


def pixels_to_enu(waypoints_uv, uv_a, enu_a, scale_m_per_px, delta_theta, alt_m):
    """將像素航點轉換為相對 Home 的真實 ENU 公尺座標 [E, N, Z]"""
    cos_t, sin_t = math.cos(delta_theta), math.sin(delta_theta)
    enu_wps = []
    for u, v in waypoints_uv:
        dx_px = float(u - uv_a[0])
        dy_px = -float(v - uv_a[1])
        east_m = enu_a[0] + scale_m_per_px * (cos_t * dx_px - sin_t * dy_px)
        north_m = enu_a[1] + scale_m_per_px * (sin_t * dx_px + cos_t * dy_px)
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
    """透過 TCP 將影像與指令傳送至機載端 planner_agent.py，取回像素航點與預覽圖"""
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


# ==========================================
# 2. VLA 無人機巡檢操作介面 (精簡版＋左右並排)
# ==========================================
class VLAMissionUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("UAV 太陽能板 VLA 自主巡檢地面站")
        self.geometry("1480x820")

        # 底層子程序與連線狀態
        self.proc_bridge = None
        self.proc_gc = None
        self.proc_planner = None
        self.is_connected = False
        self.protocol("WM_DELETE_WINDOW", self._on_closing)

        # 進階連線參數（收納於進階設定視窗）
        self.var_pi_ip = tk.StringVar(value="127.0.0.1")
        self.var_gcs_ip = tk.StringVar(value="127.0.0.1")
        self.var_gcs_port = tk.IntVar(value=5007)
        self.var_planner_port = tk.IntVar(value=5008)
        self.var_bridge_mode = tk.StringVar(value="wsl")
        self.var_ssh_user = tk.StringVar(value="jetson")
        self.var_bridge_path = tk.StringVar(value="~/python/delaypackage_261213.py")
        self.var_wsl_python = tk.StringVar(value="python3")  # 若使用 venv/conda 可於進階設定改填完整路徑
        self.var_alt = tk.DoubleVar(value=7.0)

        # 狀態資料
        self.current_img_path = None
        self.display_scale = 1.0
        self.ref_uv_a = None
        self.ref_uv_b = None
        self.pick_mode = None
        self.ready_enu_waypoints = []

        self.preview_pil_img = None
        self.base_scale = 1.0
        self.zoom_factor = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._drag_last = None

        self._build_layout()

    def _build_layout(self):
        # 左側精簡操作面板
        left = ttk.Frame(self, padding=10, width=340)
        left.pack(side=tk.LEFT, fill=tk.Y)
        left.pack_propagate(False)

        # --- 區塊 1：無人機連線（精簡使用者視角） ---
        f_conn = ttk.LabelFrame(left, text="1. 無人機連線", padding=8)
        f_conn.pack(fill=tk.X, pady=4)

        mode_row = ttk.Frame(f_conn)
        mode_row.pack(fill=tk.X, pady=2)
        ttk.Radiobutton(mode_row, text="模擬模式", variable=self.var_bridge_mode, value="wsl").pack(side=tk.LEFT, padx=(0, 8))
        ttk.Radiobutton(mode_row, text="實機模式", variable=self.var_bridge_mode, value="ssh").pack(side=tk.LEFT)
        ttk.Button(mode_row, text="⚙️ 進階設定", width=11, command=self._open_advanced_settings).pack(side=tk.RIGHT)

        self._add_row(f_conn, "巡檢高度 (m):", self.var_alt, label_w=14)

        conn_bar = ttk.Frame(f_conn)
        conn_bar.pack(fill=tk.X, pady=(6, 2))
        self.btn_connect = ttk.Button(conn_bar, text="🔌 連線無人機", command=self._toggle_connect)
        self.btn_connect.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 8))
        self.lbl_conn_led = ttk.Label(conn_bar, text="🔴 未連線", foreground="#c0392b", font=("Microsoft JhengHei", 9, "bold"))
        self.lbl_conn_led.pack(side=tk.RIGHT)

        # --- 區塊 2：場域影像來源 ---
        f_src = ttk.LabelFrame(left, text="2. 場域影像來源", padding=8)
        f_src.pack(fill=tk.X, pady=4)

        self.var_source_mode = tk.StringVar(value="map")
        r_frame = ttk.Frame(f_src)
        r_frame.pack(fill=tk.X)
        ttk.Radiobutton(r_frame, text="衛星地圖定位", variable=self.var_source_mode, value="map", command=self._switch_mode).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Radiobutton(r_frame, text="本機空拍圖", variable=self.var_source_mode, value="image", command=self._switch_mode).pack(side=tk.LEFT)

        # 地圖模式子面板
        self.f_map_opts = ttk.Frame(f_src, padding=(0, 6, 0, 0))
        self.f_map_opts.pack(fill=tk.X)
        self.var_lat = tk.DoubleVar(value=23.5628895)
        self.var_lon = tk.DoubleVar(value=120.4690680)
        self.var_zoom = tk.IntVar(value=19)
        self._add_row(self.f_map_opts, "Home 緯度:", self.var_lat, label_w=14)
        self._add_row(self.f_map_opts, "Home 經度:", self.var_lon, label_w=14)
        self._add_row(self.f_map_opts, "地圖縮放:", self.var_zoom, label_w=14)
        ttk.Button(self.f_map_opts, text="定位地圖至 Home", command=self._locate_map).pack(fill=tk.X, pady=3)

        # 圖片模式子面板
        self.f_img_opts = ttk.Frame(f_src, padding=(0, 6, 0, 0))
        ttk.Button(self.f_img_opts, text="📂 選擇本機空拍圖", command=self._load_local_image).pack(fill=tk.X, pady=2)
        btn_ab = ttk.Frame(self.f_img_opts)
        btn_ab.pack(fill=tk.X, pady=2)
        ttk.Button(btn_ab, text="點選 A (Home)", command=lambda: self._start_pick("A")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(btn_ab, text="點選參考點 B", command=lambda: self._start_pick("B")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        self.var_b_east = tk.DoubleVar(value=43.0)
        self.var_b_north = tk.DoubleVar(value=0.0)
        self._add_row(self.f_img_opts, "點 B 東向 E(m):", self.var_b_east, label_w=14)
        self._add_row(self.f_img_opts, "點 B 北向 N(m):", self.var_b_north, label_w=14)
        self.lbl_ref_status = ttk.Label(self.f_img_opts, text="尚未選取參考點 A / B", foreground="gray")
        self.lbl_ref_status.pack(anchor=tk.W)

        # --- 區塊 3：自然語言與語音輸入 ---
        f_lang = ttk.LabelFrame(left, text="3. 任務指令（文字／語音）", padding=8)
        f_lang.pack(fill=tk.X, pady=4)

        self.txt_inst = tk.Text(f_lang, height=3, wrap=tk.WORD)
        self.txt_inst.insert("1.0", "請以類牛耕法從右下角開始、左上角結束，巡檢所有太陽能板，並避開樹木。")
        self.txt_inst.pack(fill=tk.X, pady=2)

        ttk.Button(f_lang, text="🎤 語音輸入指令 (5秒中文)", command=self._start_voice_input).pack(fill=tk.X, pady=2)

        # --- 區塊 4：核心雙按鈕（規劃 ／ 起飛） ---
        f_act = ttk.LabelFrame(left, text="4. 任務執行 (HITL)", padding=8)
        f_act.pack(fill=tk.X, pady=4)

        act_row = ttk.Frame(f_act)
        act_row.pack(fill=tk.X, pady=2)

        self.btn_plan = ttk.Button(act_row, text="▶ 規劃", command=self._start_vla_planning)
        self.btn_plan.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4), ipady=6)

        self.btn_takeoff = ttk.Button(act_row, text="🚀 起飛", command=self._confirm_and_takeoff, state=tk.DISABLED)
        self.btn_takeoff.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0), ipady=6)

        # 狀態日誌
        self.lbl_status = ttk.Label(left, text="請先點擊「🔌 連線無人機」，再進行規劃與起飛。", wraplength=315, foreground="blue")
        self.lbl_status.pack(fill=tk.X, pady=6)

        # 右側主視區：衛星地圖（左）與航點預覽（右）並排
        paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        paned.pack(side=tk.RIGHT, expand=True, fill=tk.BOTH, padx=6, pady=6)

        # 左側窗格：衛星地圖
        pane_map = ttk.LabelFrame(paned, text="🌍 衛星地圖（點擊可設定 Home 位置）", padding=4)
        paned.add(pane_map, weight=1)
        self.map_widget = tkintermapview.TkinterMapView(pane_map, corner_radius=0)
        self.map_widget.pack(fill=tk.BOTH, expand=True)
        self.map_widget.set_tile_server("https://mt0.google.com/vt/lyrs=s&hl=en&x={x}&y={y}&z={z}&s=Ga", max_zoom=20)
        self.map_widget.set_position(self.var_lat.get(), self.var_lon.get())
        self.map_widget.set_zoom(self.var_zoom.get())
        self.home_marker = self.map_widget.set_marker(self.var_lat.get(), self.var_lon.get(), text="Home")
        self.map_widget.add_left_click_map_command(self._on_map_click)

        # 右側窗格：航點預覽與審核（支援滾輪縮放＋拖曳平移）
        pane_preview = ttk.LabelFrame(paned, text="🖼️ 航點預覽與人工審核（滾輪縮放／左鍵拖曳）", padding=4)
        paned.add(pane_preview, weight=1)

        z_bar = ttk.Frame(pane_preview)
        z_bar.pack(fill=tk.X, pady=(0, 4))
        ttk.Button(z_bar, text="🔍 放大 (+)", width=10, command=lambda: self._zoom_preview(1.25)).pack(side=tk.LEFT, padx=2)
        ttk.Button(z_bar, text="🔎 縮小 (-)", width=10, command=lambda: self._zoom_preview(0.8)).pack(side=tk.LEFT, padx=2)
        ttk.Button(z_bar, text="↺ 重置視圖", width=10, command=self._reset_preview_zoom).pack(side=tk.LEFT, padx=2)
        self.lbl_zoom = ttk.Label(z_bar, text="100%")
        self.lbl_zoom.pack(side=tk.RIGHT, padx=6)

        self.canvas = tk.Canvas(pane_preview, bg="#1e1e1e")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<MouseWheel>", self._on_canvas_wheel)

    def _add_row(self, parent, label_text, var, label_w=20):
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text=label_text, width=label_w).pack(side=tk.LEFT)
        ttk.Entry(row, textvariable=var).pack(side=tk.RIGHT, expand=True, fill=tk.X)

    # --- 進階連線設定彈窗（隱藏工程參數） ---
    def _open_advanced_settings(self):
        win = tk.Toplevel(self)
        win.title("進階連線設定（工程參數）")
        win.geometry("380x260")
        win.transient(self)
        win.grab_set()

        frame = ttk.Frame(win, padding=12)
        frame.pack(fill=tk.BOTH, expand=True)
        self._add_row(frame, "機載/WSL IP (PI_IP):", self.var_pi_ip)
        self._add_row(frame, "控制器 IP (GCS_IP):", self.var_gcs_ip)
        self._add_row(frame, "航點 UDP Port:", self.var_gcs_port)
        self._add_row(frame, "機載 Planner Port:", self.var_planner_port)
        self._add_row(frame, "橋接腳本路徑:", self.var_bridge_path)
        self._add_row(frame, "SSH 帳號 (實機用):", self.var_ssh_user)
        self._add_row(frame, "機載 Python 路徑:", self.var_wsl_python)
        ttk.Button(frame, text="確定儲存", command=win.destroy).pack(fill=tk.X, pady=(12, 0))

    def _update_takeoff_state(self):
        if self.is_connected and len(self.ready_enu_waypoints) > 0:
            self.btn_takeoff.config(state=tk.NORMAL)
        else:
            self.btn_takeoff.config(state=tk.DISABLED)

    # --- 單一連線／斷線控制 ---
    def _toggle_connect(self):
        if self.is_connected:
            self._disconnect_all()
            return

        gcs_ip = self.var_gcs_ip.get().strip()
        pi_ip = self.var_pi_ip.get().strip()
        planner_port = int(self.var_planner_port.get())
        bridge_path = self.var_bridge_path.get().strip()
        planner_dir = posixpath.dirname(bridge_path) or "~/python"
        mode = self.var_bridge_mode.get()
        creation_flags = subprocess.CREATE_NEW_CONSOLE if sys.platform == "win32" else 0

        try:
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
            self.btn_connect.config(text="⏹ 斷開連線")
            self.lbl_conn_led.config(text="🟢 已連線", foreground="#27ae60")
            self._update_takeoff_state()
            self._set_status(f"✅ 系統已連線（{'模擬' if mode == 'wsl' else '實機'}模式）。")
        except Exception as e:
            self._disconnect_all()
            messagebox.showerror("連線失敗", str(e))

    def _disconnect_all(self):
        for p in (self.proc_gc, self.proc_bridge, self.proc_planner):
            if p and p.poll() is None:
                p.terminate()
        self.proc_gc = self.proc_bridge = self.proc_planner = None
        self.is_connected = False
        self.btn_connect.config(text="🔌 連線無人機")
        self.lbl_conn_led.config(text="🔴 未連線", foreground="#c0392b")
        self._update_takeoff_state()
        self._set_status("⏹ 已斷開連線，底層服務已停止。")

    def _on_closing(self):
        self._disconnect_all()
        self.destroy()

    # --- 影像來源與參考點 ---
    def _switch_mode(self):
        if self.var_source_mode.get() == "map":
            self.f_img_opts.pack_forget()
            self.f_map_opts.pack(fill=tk.X)
        else:
            self.f_map_opts.pack_forget()
            self.f_img_opts.pack(fill=tk.X)

    def _locate_map(self):
        lat, lon, zoom = self.var_lat.get(), self.var_lon.get(), self.var_zoom.get()
        self.map_widget.set_position(lat, lon)
        self.map_widget.set_zoom(zoom)
        self.home_marker.set_position(lat, lon)

    def _on_map_click(self, coords):
        lat, lon = coords
        self.var_lat.set(round(lat, 7))
        self.var_lon.set(round(lon, 7))
        self.home_marker.set_position(lat, lon)
        self._set_status(f"已更新 Home 座標: ({lat:.7f}, {lon:.7f})")

    def _load_local_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image files", "*.png *.jpg *.jpeg")])
        if not path:
            return
        self.current_img_path = path
        self.ref_uv_a = self.ref_uv_b = None
        self.lbl_ref_status.config(text="請依序點選參考點 A (Home) 與點 B")
        self._show_image_on_canvas(path)

    def _start_pick(self, which):
        if not self.current_img_path:
            messagebox.showwarning("提示", "請先載入本機空拍圖。")
            return
        self.pick_mode = which
        self._set_status(f"請在右側畫布上點擊【參考點 {which}】位置...")

    def _on_canvas_click(self, event):
        if self.pick_mode not in ("A", "B"):
            return
        u = event.x / self.display_scale
        v = event.y / self.display_scale
        if self.pick_mode == "A":
            self.ref_uv_a = (u, v)
            self.canvas.create_oval(event.x - 5, event.y - 5, event.x + 5, event.y + 5, fill="cyan", outline="black", tags="ref")
        else:
            self.ref_uv_b = (u, v)
            self.canvas.create_oval(event.x - 5, event.y - 5, event.x + 5, event.y + 5, fill="orange", outline="black", tags="ref")
        self.pick_mode = None
        self.lbl_ref_status.config(text=f"A={self.ref_uv_a is not None}, B={self.ref_uv_b is not None}")

    def _show_image_on_canvas(self, img_path):
        self.preview_pil_img = Image.open(img_path).convert("RGB")
        self.canvas.update_idletasks()
        cw = max(480, self.canvas.winfo_width())
        ch = max(450, self.canvas.winfo_height())
        self.base_scale = min(cw / self.preview_pil_img.width, ch / self.preview_pil_img.height, 1.0)
        self.zoom_factor = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._redraw_canvas()

    def _redraw_canvas(self):
        if self.preview_pil_img is None:
            return
        total_scale = self.base_scale * self.zoom_factor
        self.display_scale = total_scale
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
        if self.pick_mode in ("A", "B"):
            u = (event.x - self.pan_x) / self.display_scale
            v = (event.y - self.pan_y) / self.display_scale
            if self.pick_mode == "A":
                self.ref_uv_a = (u, v)
                self.canvas.create_oval(event.x - 5, event.y - 5, event.x + 5, event.y + 5, fill="cyan", outline="black", tags="ref")
            else:
                self.ref_uv_b = (u, v)
                self.canvas.create_oval(event.x - 5, event.y - 5, event.x + 5, event.y + 5, fill="orange", outline="black", tags="ref")
            self.pick_mode = None
            self.lbl_ref_status.config(text=f"A={self.ref_uv_a is not None}, B={self.ref_uv_b is not None}")
            return
        self._drag_last = (event.x, event.y)

    def _on_canvas_drag(self, event):
        if self.pick_mode in ("A", "B") or self._drag_last is None or self.preview_pil_img is None:
            return
        dx = event.x - self._drag_last[0]
        dy = event.y - self._drag_last[1]
        self._drag_last = (event.x, event.y)
        self.pan_x += dx
        self.pan_y += dy
        self._redraw_canvas()

    # --- 語音輸入 (sounddevice 相容 Python 3.14) ---
    def _start_voice_input(self):
        self._set_status("🎤 錄音中（5 秒），請說出中文巡檢指令...")
        threading.Thread(target=self._voice_worker, daemon=True).start()

    def _voice_worker(self):
        recognizer = sr.Recognizer()
        try:
            fs = 16000
            duration = 5
            recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype="int16")
            sd.wait()
            audio = sr.AudioData(recording.tobytes(), fs, 2)
            text = recognizer.recognize_google(audio, language="zh-TW")
            self.after(0, lambda t=text: self._apply_voice_text(t))
        except Exception as e:
            err_msg = str(e)
            self.after(0, lambda m=err_msg: self._set_status(f"語音辨識失敗: {m}"))

    def _apply_voice_text(self, text):
        self.txt_inst.delete("1.0", tk.END)
        self.txt_inst.insert("1.0", text)
        self._set_status(f"🎤 語音辨識完成：{text}")

    # --- 執行 VLA 規劃 ---
    def _start_vla_planning(self):
        self.btn_plan.config(state=tk.DISABLED)
        self.btn_takeoff.config(state=tk.DISABLED)
        # 在主執行緒擷取地圖當前的中心點、縮放層級與視窗寬高
        map_center = self.map_widget.get_position()
        map_state = (
            map_center[0],
            map_center[1],
            self.map_widget.zoom,
            self.map_widget.winfo_width(),
            self.map_widget.winfo_height(),
        )
        self._set_status("⏳ 正在擷取地圖當前放大畫面並觸發機載端 VLA 規劃...")
        threading.Thread(target=self._vla_worker, args=(map_state,), daemon=True).start()

    def _vla_worker(self, map_state):
        try:
            mode = self.var_source_mode.get()
            alt_m = float(self.var_alt.get())
            instruction = self.txt_inst.get("1.0", tk.END).strip()

            if mode == "map":
                c_lat, c_lon, cur_zoom, vw, vh = map_state
                img_path, uv_a, scale_m_per_px = fetch_map_view_crop(
                    c_lat, c_lon,
                    self.var_lat.get(), self.var_lon.get(),
                    cur_zoom, vw, vh
                )
                enu_a = (0.0, 0.0)
                delta_theta = 0.0
            else:
                if not self.current_img_path or not self.ref_uv_a or not self.ref_uv_b:
                    raise ValueError("本機圖片模式請先載入圖片並點選參考點 A 與 B。")
                img_path = self.current_img_path
                uv_a = self.ref_uv_a
                enu_a = (0.0, 0.0)
                enu_b = (self.var_b_east.get(), self.var_b_north.get())
                scale_m_per_px, delta_theta = compute_2pt_transform(self.ref_uv_a, self.ref_uv_b, enu_a, enu_b)

            pi_ip = self.var_pi_ip.get().strip()
            planner_port = int(self.var_planner_port.get())
            if self.var_bridge_mode.get() == "wsl" and not is_tcp_open(pi_ip, planner_port, timeout=0.6):
                if self.proc_planner is None or self.proc_planner.poll() is not None:
                    self._launch_wsl_planner()
                self.after(0, lambda: self._set_status("⏳ 正在等待機載端 AI 規劃引擎 (Port 5008) 啟動..."))
                ready = False
                for _ in range(60):  # 最多等待 30 秒供 torch / transformers 載入完成
                    if is_tcp_open(pi_ip, planner_port, timeout=0.5):
                        ready = True
                        break
                    time.sleep(0.5)
                if not ready:
                    raise ConnectionError("機載端 Port 5008 逾時未就緒，請檢查彈出的 WSL 視窗錯誤訊息，或在「進階設定」確認機載 Python 路徑。")

            resp = request_onboard_planner(pi_ip, planner_port, img_path, instruction, alt_m)
            if resp.get("status") != "ok":
                raise RuntimeError(resp.get("message", "機載端規劃失敗"))

            waypoints_uv = [np.array(pt, dtype=int) for pt in resp["waypoints_uv"]]
            enu_wps = pixels_to_enu(waypoints_uv, uv_a, enu_a, scale_m_per_px, delta_theta, alt_m)
            self.ready_enu_waypoints = enu_wps
            np.savetxt("pv_boustrophedon_waypoints.csv", np.array(enu_wps), delimiter=",", header="X_m,Y_m,Z_m", comments="")

            out_img = "vla_waypoint_result.png"
            with open(out_img, "wb") as f:
                f.write(base64.b64decode(resp["vis_png_b64"]))

            self.after(0, lambda: self._on_plan_success(out_img, len(enu_wps), scale_m_per_px))
        except Exception as e:
            err_msg = str(e)
            self.after(0, lambda m=err_msg: self._on_plan_error(m))

    def _on_plan_success(self, out_img, wp_count, m_per_px):
        self._show_image_on_canvas(out_img)
        self.btn_plan.config(state=tk.NORMAL)
        self._update_takeoff_state()
        if self.is_connected:
            self._set_status(f"✅ 規劃完成！共 {wp_count} 個真實航點（{m_per_px:.4f} m/px）。請審核右圖後按「🚀 起飛」。")
        else:
            self._set_status(f"✅ 規劃完成（{wp_count} 點），請點擊「🔌 連線無人機」後即可起飛。")

    def _on_plan_error(self, err_msg):
        self.btn_plan.config(state=tk.NORMAL)
        self._update_takeoff_state()
        self._set_status(f"❌ 規劃失敗：{err_msg}")
        messagebox.showerror("規劃錯誤", err_msg)

    # --- 確認並一鍵起飛 ---
    def _confirm_and_takeoff(self):
        if not self.is_connected or not self.ready_enu_waypoints:
            return
        gcs_ip = self.var_gcs_ip.get().strip()
        gcs_port = int(self.var_gcs_port.get())
        first_wp, last_wp = self.ready_enu_waypoints[0], self.ready_enu_waypoints[-1]

        msg = (
            f"即將派發 {len(self.ready_enu_waypoints)} 個真實 ENU 航點：\n\n"
            f"• 起點 WP1：E={first_wp[0]:.2f}m, N={first_wp[1]:.2f}m, Z={first_wp[2]:.1f}m\n"
            f"• 終點 WP{len(self.ready_enu_waypoints)}：E={last_wp[0]:.2f}m, N={last_wp[1]:.2f}m, Z={last_wp[2]:.1f}m\n\n"
            f"確認航點安全無誤並立即起飛？"
        )
        if not messagebox.askyesno("一鍵起飛最終確認 (HITL)", msg):
            return

        payload = json.dumps({"waypoints": self.ready_enu_waypoints}).encode("utf-8")
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        for _ in range(3):
            sock.sendto(payload, (gcs_ip, gcs_port))
            time.sleep(0.05)
        sock.close()
        self._set_status(f"🚀 已派發 {len(self.ready_enu_waypoints)} 個真實航點，無人機啟動起飛！")

    def _set_status(self, text):
        self.lbl_status.config(text=text)

    def _launch_wsl_planner(self):
        bridge_path = self.var_bridge_path.get().strip()
        planner_dir = posixpath.dirname(bridge_path) or "~/python"
        py_bin = self.var_wsl_python.get().strip() or "python3"
        creation_flags = subprocess.CREATE_NEW_CONSOLE if sys.platform == "win32" else 0
        # 使用 bash -ic 載入 ~/.bashrc 環境，若程式異常退出則保留視窗顯示錯誤訊息
        wsl_cmd = f"cd {planner_dir} && {py_bin} planner_agent.py; echo '--- 程式已結束 ---'; read -p '按 Enter 關閉視窗...'"
        self.proc_planner = subprocess.Popen(
            ["wsl", "-e", "bash", "-ic", wsl_cmd],
            creationflags=creation_flags
        )
    # 在 VLAMissionUI.__init__() 結尾加入：
    self.px4_home_synced = False
    threading.Thread(target=self._px4_home_listener, daemon=True).start()

    # 在 VLAMissionUI 類別內新增以下兩個方法：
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
            self._set_status(f"🛰️ 已自動同步 PX4 真實 Home 座標: ({lat:.7f}, {lon:.7f})")
    
if __name__ == "__main__":
    app = VLAMissionUI()
    app.mainloop()