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
import speech_recognition as sr
import sounddevice as sd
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


def fetch_satellite_crop(center_lat, center_lon, zoom=19, grid_radius=1, out_path="map_capture.png"):
    """
    下載以 (center_lat, center_lon) 為中心之正北 Google 衛星圖磚並無縫拼接。
    回傳：(圖片路徑, 中心點像素 (cx, cy), 每像素公尺數 m_per_px)
    """
    cx_tile, cy_tile = latlon_to_tile_xy(center_lat, center_lon, zoom)
    ix0, iy0 = int(math.floor(cx_tile)), int(math.floor(cy_tile))
    grid_n = 2 * grid_radius + 1
    canvas = Image.new("RGB", (grid_n * TILE_SIZE, grid_n * TILE_SIZE))

    headers = {"User-Agent": "Mozilla/5.0"}
    for dx in range(-grid_radius, grid_radius + 1):
        for dy in range(-grid_radius, grid_radius + 1):
            tx, ty = ix0 + dx, iy0 + dy
            url = f"https://mt0.google.com/vt/lyrs=s&hl=en&x={tx}&y={ty}&z={zoom}&s=Ga"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as resp:
                tile_img = Image.open(io.BytesIO(resp.read())).convert("RGB")
            canvas.paste(tile_img, ((dx + grid_radius) * TILE_SIZE, (dy + grid_radius) * TILE_SIZE))

    home_u = (cx_tile - (ix0 - grid_radius)) * TILE_SIZE
    home_v = (cy_tile - (iy0 - grid_radius)) * TILE_SIZE
    m_per_px = 156543.03392 * math.cos(math.radians(center_lat)) / (2.0 ** zoom)

    canvas.save(out_path)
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


def is_tcp_open(host, port, timeout=1.0):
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
# 2. VLA 無人機巡檢操作介面 (GUI - 控制器端)
# ==========================================
class VLAMissionUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("UAV 太陽能板 VLA 自主巡檢地面站介面 (控制器端｜模擬／實機通用)")
        self.geometry("1280x820")

        # 底層子程序與連線狀態
        self.proc_bridge = None
        self.proc_gc = None
        self.proc_planner = None
        self.is_connected = False
        self.protocol("WM_DELETE_WINDOW", self._on_closing)

        # 狀態資料
        self.current_img_path = None
        self.orig_img_size = (1, 1)
        self.display_scale = 1.0
        self.ref_uv_a = None
        self.ref_uv_b = None
        self.pick_mode = None  # "A" or "B"
        self.ready_enu_waypoints = []

        self._build_layout()

    def _build_layout(self):
        # 左側控制面板
        left = ttk.Frame(self, padding=10, width=395)
        left.pack(side=tk.LEFT, fill=tk.Y)
        left.pack_propagate(False)

        # --- 區塊 1：系統連線設定（單一連線按鈕 ＋ 狀態燈） ---
        f_conn = ttk.LabelFrame(left, text="1. 無人機系統連線設定", padding=8)
        f_conn.pack(fill=tk.X, pady=4)

        self.var_pi_ip = tk.StringVar(value="127.0.0.1")
        self.var_gcs_ip = tk.StringVar(value="127.0.0.1")
        self.var_gcs_port = tk.IntVar(value=5007)
        self.var_planner_port = tk.IntVar(value=5008)
        self.var_alt = tk.DoubleVar(value=7.0)
        self.var_bridge_mode = tk.StringVar(value="wsl")
        self.var_ssh_user = tk.StringVar(value="jetson")
        self.var_bridge_path = tk.StringVar(value="~/python/delaypackage_261213.py")

        self._add_row(f_conn, "機載/WSL IP (PI_IP):", self.var_pi_ip)
        self._add_row(f_conn, "控制器 IP (GCS_IP):", self.var_gcs_ip)
        self._add_row(f_conn, "巡檢高度 (m):", self.var_alt)

        bm_frame = ttk.Frame(f_conn)
        bm_frame.pack(fill=tk.X, pady=2)
        ttk.Label(bm_frame, text="執行環境:", width=16).pack(side=tk.LEFT)
        ttk.Radiobutton(bm_frame, text="WSL 模擬", variable=self.var_bridge_mode, value="wsl").pack(side=tk.LEFT)
        ttk.Radiobutton(bm_frame, text="Jetson 實機", variable=self.var_bridge_mode, value="ssh").pack(side=tk.LEFT)

        self._add_row(f_conn, "機載腳本路徑:", self.var_bridge_path)
        self._add_row(f_conn, "SSH 帳號 (實機用):", self.var_ssh_user)

        conn_bar = ttk.Frame(f_conn)
        conn_bar.pack(fill=tk.X, pady=(6, 2))
        self.btn_connect = ttk.Button(conn_bar, text="🔌 連線無人機系統", command=self._toggle_connect)
        self.btn_connect.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 8))
        self.lbl_conn_led = ttk.Label(conn_bar, text="🔴 未連線", foreground="#c0392b", font=("Microsoft JhengHei", 9, "bold"))
        self.lbl_conn_led.pack(side=tk.RIGHT)

        # --- 區塊 2：影像來源選擇（地圖套件 / 本機圖片） ---
        f_src = ttk.LabelFrame(left, text="2. 場域影像來源", padding=8)
        f_src.pack(fill=tk.X, pady=4)

        self.var_source_mode = tk.StringVar(value="map")
        r_frame = ttk.Frame(f_src)
        r_frame.pack(fill=tk.X)
        ttk.Radiobutton(r_frame, text="地圖套件 (自動正北與尺度)", variable=self.var_source_mode, value="map", command=self._switch_mode).pack(anchor=tk.W)
        ttk.Radiobutton(r_frame, text="本機圖片 (兩點參考點校正)", variable=self.var_source_mode, value="image", command=self._switch_mode).pack(anchor=tk.W)

        # 地圖模式子面板
        self.f_map_opts = ttk.Frame(f_src, padding=(0, 6, 0, 0))
        self.f_map_opts.pack(fill=tk.X)
        self.var_lat = tk.DoubleVar(value=23.5630147)
        self.var_lon = tk.DoubleVar(value=120.4690667)
        self.var_zoom = tk.IntVar(value=19)
        self._add_row(self.f_map_opts, "Home 緯度 (Lat):", self.var_lat)
        self._add_row(self.f_map_opts, "Home 經度 (Lon):", self.var_lon)
        self._add_row(self.f_map_opts, "衛星圖縮放 (18~20):", self.var_zoom)
        ttk.Button(self.f_map_opts, text="定位地圖至 Home 座標", command=self._locate_map).pack(fill=tk.X, pady=3)

        # 圖片模式子面板
        self.f_img_opts = ttk.Frame(f_src, padding=(0, 6, 0, 0))
        ttk.Button(self.f_img_opts, text="📂 選擇本機空拍圖", command=self._load_local_image).pack(fill=tk.X, pady=2)
        btn_ab = ttk.Frame(self.f_img_opts)
        btn_ab.pack(fill=tk.X, pady=2)
        ttk.Button(btn_ab, text="點選參考點 A (Home)", command=lambda: self._start_pick("A")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(btn_ab, text="點選參考點 B", command=lambda: self._start_pick("B")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        self.var_b_east = tk.DoubleVar(value=43.0)
        self.var_b_north = tk.DoubleVar(value=0.0)
        self._add_row(self.f_img_opts, "點 B 相對東向 E (m):", self.var_b_east)
        self._add_row(self.f_img_opts, "點 B 相對北向 N (m):", self.var_b_north)
        self.lbl_ref_status = ttk.Label(self.f_img_opts, text="尚未選取參考點 A / B", foreground="gray")
        self.lbl_ref_status.pack(anchor=tk.W)

        # --- 區塊 3：自然語言與語音輸入 ---
        f_lang = ttk.LabelFrame(left, text="3. 自然語言／語音任務指令", padding=8)
        f_lang.pack(fill=tk.X, pady=4)

        self.txt_inst = tk.Text(f_lang, height=3, wrap=tk.WORD)
        self.txt_inst.insert("1.0", "請以類牛耕法從右下角開始、左上角結束，巡檢所有太陽能板，並避開樹木。")
        self.txt_inst.pack(fill=tk.X, pady=2)

        ttk.Button(f_lang, text="🎤 語音輸入指令 (中文)", command=self._start_voice_input).pack(fill=tk.X, pady=2)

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
        self.lbl_status = ttk.Label(left, text="請先點擊「🔌 連線無人機系統」，再進行規劃與起飛。", wraplength=365, foreground="blue")
        self.lbl_status.pack(fill=tk.X, pady=6)

        # 右側檢視區（分頁：互動地圖 / 圖片與航點預覽）
        right = ttk.Notebook(self)
        right.pack(side=tk.RIGHT, expand=True, fill=tk.BOTH, padx=6, pady=6)
        self.notebook = right

        # 分頁 1：地圖套件
        self.tab_map = ttk.Frame(right)
        right.add(self.tab_map, text="🌍 衛星地圖 (Home 定位)")
        self.map_widget = tkintermapview.TkinterMapView(self.tab_map, corner_radius=0)
        self.map_widget.pack(fill=tk.BOTH, expand=True)
        self.map_widget.set_tile_server("https://mt0.google.com/vt/lyrs=s&hl=en&x={x}&y={y}&z={z}&s=Ga", max_zoom=20)
        self.map_widget.set_position(self.var_lat.get(), self.var_lon.get())
        self.map_widget.set_zoom(self.var_zoom.get())
        self.home_marker = self.map_widget.set_marker(self.var_lat.get(), self.var_lon.get(), text="Home")
        self.map_widget.add_left_click_map_command(self._on_map_click)

        # 分頁 2：航點圖與參考點畫布
        self.tab_preview = ttk.Frame(right)
        right.add(self.tab_preview, text="🖼️ 航點預覽與審核")
        self.canvas = tk.Canvas(self.tab_preview, bg="#1e1e1e")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self._on_canvas_click)

    def _add_row(self, parent, label_text, var):
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text=label_text, width=20).pack(side=tk.LEFT)
        ttk.Entry(row, textvariable=var).pack(side=tk.RIGHT, expand=True, fill=tk.X)

    def _update_takeoff_state(self):
        if self.is_connected and len(self.ready_enu_waypoints) > 0:
            self.btn_takeoff.config(state=tk.NORMAL)
        else:
            self.btn_takeoff.config(state=tk.DISABLED)

    # --- 單一連線／斷線控制（自動管理橋接、控制器與機載 Planner） ---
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
            # 1. 啟動機載端橋接 (delaypackage_261213.py)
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

            # 2. 啟動地面站控制器 (vla_gc_261213_2.py)
            cmd_gc = [sys.executable, "vla_gc_261213_2.py", "--pi-ip", pi_ip, "--no-confirm"]
            self.proc_gc = subprocess.Popen(cmd_gc, creationflags=creation_flags)

            # 3. 若機載端 Planner (Port 5008) 尚未啟動且為 WSL 模式，背景自動喚醒
            if mode == "wsl" and not is_tcp_open(pi_ip, planner_port, timeout=0.6):
                cmd_planner = ["wsl", "-e", "bash", "-lc", f"cd {planner_dir} && python3 planner_agent.py"]
                self.proc_planner = subprocess.Popen(cmd_planner, creationflags=creation_flags)

            self.is_connected = True
            self.btn_connect.config(text="⏹ 斷開連線")
            self.lbl_conn_led.config(text="🟢 已連線", foreground="#27ae60")
            self._update_takeoff_state()
            self._set_status(f"✅ 系統已連線 ({mode.upper()})｜機載 {pi_ip} <-> 地面 {gcs_ip}")
        except Exception as e:
            self._disconnect_all()
            messagebox.showerror("連線失敗", str(e))

    def _disconnect_all(self):
        for p in (self.proc_gc, self.proc_bridge, self.proc_planner):
            if p and p.poll() is None:
                p.terminate()
        self.proc_gc = None
        self.proc_bridge = None
        self.proc_planner = None
        self.is_connected = False
        self.btn_connect.config(text="🔌 連線無人機系統")
        self.lbl_conn_led.config(text="🔴 未連線", foreground="#c0392b")
        self._update_takeoff_state()
        self._set_status("⏹ 已斷開連線，所有底層服務已停止。")

    def _on_closing(self):
        self._disconnect_all()
        self.destroy()

    # --- 影像來源與參考點 ---
    def _switch_mode(self):
        if self.var_source_mode.get() == "map":
            self.f_img_opts.pack_forget()
            self.f_map_opts.pack(fill=tk.X)
            self.notebook.select(self.tab_map)
        else:
            self.f_map_opts.pack_forget()
            self.f_img_opts.pack(fill=tk.X)
            self.notebook.select(self.tab_preview)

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
        self.notebook.select(self.tab_preview)

    def _start_pick(self, which):
        if not self.current_img_path:
            messagebox.showwarning("提示", "請先載入本機空拍圖。")
            return
        self.pick_mode = which
        self._set_status(f"請在右側圖片上點擊【參考點 {which}】位置...")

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
        pil_img = Image.open(img_path).convert("RGB")
        self.orig_img_size = pil_img.size
        self.canvas.update_idletasks()
        cw = max(600, self.canvas.winfo_width())
        ch = max(450, self.canvas.winfo_height())
        self.display_scale = min(cw / pil_img.width, ch / pil_img.height, 1.0)
        new_size = (int(pil_img.width * self.display_scale), int(pil_img.height * self.display_scale))
        self.tk_img = ImageTk.PhotoImage(pil_img.resize(new_size, Image.Resampling.LANCZOS))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_img)

    # --- 語音輸入 ---
    def _start_voice_input(self):
        self._set_status("🎤 請說話（監聽中，請說出中文巡檢指令）...")
        threading.Thread(target=self._voice_worker, daemon=True).start()

    def _voice_worker(self):
        recognizer = sr.Recognizer()
        try:
            fs = 16000
            duration = 5  # 錄音秒數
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
        self._set_status("⏳ 正在擷取影像並觸發機載端 VLA 航點規劃...")
        threading.Thread(target=self._vla_worker, daemon=True).start()

    def _vla_worker(self):
        try:
            mode = self.var_source_mode.get()
            alt_m = float(self.var_alt.get())
            instruction = self.txt_inst.get("1.0", tk.END).strip()

            if mode == "map":
                img_path, uv_a, scale_m_per_px = fetch_satellite_crop(
                    self.var_lat.get(), self.var_lon.get(), zoom=self.var_zoom.get()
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

            # 若機載端 Port 5008 尚未就緒且為 WSL 模式，自動喚醒並等待最多 10 秒
            pi_ip = self.var_pi_ip.get().strip()
            planner_port = int(self.var_planner_port.get())
            if self.var_bridge_mode.get() == "wsl" and not is_tcp_open(pi_ip, planner_port, timeout=0.6):
                bridge_path = self.var_bridge_path.get().strip()
                planner_dir = posixpath.dirname(bridge_path) or "~/python"
                creation_flags = subprocess.CREATE_NEW_CONSOLE if sys.platform == "win32" else 0
                if self.proc_planner is None or self.proc_planner.poll() is not None:
                    self.proc_planner = subprocess.Popen(
                        ["wsl", "-e", "bash", "-lc", f"cd {planner_dir} && python3 planner_agent.py"],
                        creationflags=creation_flags
                    )
                for _ in range(20):
                    if is_tcp_open(pi_ip, planner_port, timeout=0.5):
                        break
                    time.sleep(0.5)

            # 透過 TCP Port 5008 遠端觸發機載端 planner_agent.py 執行 VLA 規劃
            resp = request_onboard_planner(pi_ip, planner_port, img_path, instruction, alt_m)
            if resp.get("status") != "ok":
                raise RuntimeError(resp.get("message", "機載端規劃失敗"))

            waypoints_uv = [np.array(pt, dtype=int) for pt in resp["waypoints_uv"]]

            # 地面端依衛星圖比例尺或兩點校正，換算真實相對 Home 之 ENU 公尺航點
            enu_wps = pixels_to_enu(waypoints_uv, uv_a, enu_a, scale_m_per_px, delta_theta, alt_m)
            self.ready_enu_waypoints = enu_wps
            np.savetxt("pv_boustrophedon_waypoints.csv", np.array(enu_wps), delimiter=",", header="X_m,Y_m,Z_m", comments="")

            # 儲存機載端回傳的預覽軌跡圖供地面端人工審核
            out_img = "vla_waypoint_result.png"
            with open(out_img, "wb") as f:
                f.write(base64.b64decode(resp["vis_png_b64"]))

            self.after(0, lambda: self._on_plan_success(out_img, len(enu_wps), scale_m_per_px))
        except Exception as e:
            err_msg = str(e)
            self.after(0, lambda m=err_msg: self._on_plan_error(m))

    def _on_plan_success(self, out_img, wp_count, m_per_px):
        self._show_image_on_canvas(out_img)
        self.notebook.select(self.tab_preview)
        self.btn_plan.config(state=tk.NORMAL)
        self._update_takeoff_state()
        if self.is_connected:
            self._set_status(f"✅ 規劃完成！共 {wp_count} 個真實 ENU 航點（{m_per_px:.4f} m/px）。請審核圖片後按「🚀 起飛」。")
        else:
            self._set_status(f"✅ 規劃完成（{wp_count} 點），請點擊「🔌 連線無人機系統」後即可起飛。")

    def _on_plan_error(self, err_msg):
        self.btn_plan.config(state=tk.NORMAL)
        self._update_takeoff_state()
        self._set_status(f"❌ 規劃失敗：{err_msg}")
        messagebox.showerror("規劃錯誤", err_msg)

    # --- 確認並一鍵起飛（派發 UDP Port 5007 至 vla_gc_261213_2.py） ---
    def _confirm_and_takeoff(self):
        if not self.is_connected or not self.ready_enu_waypoints:
            return
        gcs_ip = self.var_gcs_ip.get().strip()
        gcs_port = int(self.var_gcs_port.get())
        first_wp, last_wp = self.ready_enu_waypoints[0], self.ready_enu_waypoints[-1]

        msg = (
            f"即將派發 {len(self.ready_enu_waypoints)} 個真實 ENU 航點至 {gcs_ip}:{gcs_port}：\n\n"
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
        self._set_status(f"🚀 已派發 {len(self.ready_enu_waypoints)} 個真實航點至 {gcs_ip}:{gcs_port}，無人機啟動起飛！")

    def _set_status(self, text):
        self.lbl_status.config(text=text)


if __name__ == "__main__":
    app = VLAMissionUI()
    app.mainloop()