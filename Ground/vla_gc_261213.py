#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import socket
import struct
import time
import math
import csv
import json
import numpy as np
import tkinter as tk
from tkinter import messagebox
import argparse


# ==========================================
# 1. 區間二型控制參數設定
# ==========================================
OMEGA_ALT = np.array([[11.2683, 16.5707], [16.5707, 25.0074]], dtype=float)
F1_ALT = np.array([-8.1979, -12.7244], dtype=float)
SIGMA_ALT = 0.00
AR_ALT = np.array([[0.0, 1.0], [-4.0, -4.0]], dtype=float)
HOVER_THRUST = 0.62
THRUST_SCALE = 0.045
THR_MIN, THR_MAX = 0.10, 0.90

OMEGA_POS = np.array([[282.0784, 501.9677], [501.9677, 893.5577]], dtype=float)
F1_POS = np.array([-2.4604, -4.4041], dtype=float)
F2_POS = np.array([-2.9273, -5.2102], dtype=float)

SIGMA_POS = 0.00
POS_ERR_MAX = 1.0
RATE_LIMIT_XY = 3.0
GAIN_SCALE_XY = 0.03
MIN_TRIGGER_INTERVAL = 0.04
TAU_FILTER_XY = 0.15
POS_DEADZONE_XY = 0.001
VEL_DEADZONE_XY = 0.01
SOFT_ERR_XY = 0.01
ALPHA_MIN = 0.15
ROLL_PITCH_LIMIT = 0.35
DT_MIN, DT_MAX = 0.01, 0.03

# ==========================================
# 2. Waypoints 巡檢任務與 UDP 參數設定
# ==========================================
UDP_WP_LISTEN_PORT = 5007      # 接收機載端 VLA 傳來的航點
UDP_LISTEN_PORT = 5006         # 接收飛控物理狀態
UDP_SEND_PORT = 5005           # 發送控制指令給飛控

HOME_X_IN_IMG = 0.0            # 無人機起飛點在空拍圖中的 X 公尺座標
HOME_Y_IN_IMG = 0.0            # 無人機起飛點在空拍圖中的 Y 公尺座標
TAKEOFF_ALT_M = 7.0            # 起飛目標高度 (m)

CRUISE_SPEED = 0.8             # 太陽能板巡檢速度 (m/s)
VERTICAL_SPEED = 1.0           # 升降參考速度 (m/s)
WP_ACCEPT_RADIUS = 0.5         # 航點到達判定半徑 (m)
HOVER_BEFORE_TRAJ = 3.0        # 起飛到達高度後穩定懸停時間 (s)
LANDING_SPEED = 0.5            # 降落速度 (m/s)
MAX_ALT_LIMIT = 20.0           # 安全高度上限 (m)
REQUIRE_HUMAN_CONFIRM = True   # True: 收到航點後彈出人工審核對話框；False: 直接自動起飛


def receive_vla_waypoints_udp(listen_port=5007, home_x_in_img=0.0, home_y_in_img=0.0, takeoff_alt=7.0):
    """監聽 UDP Port 5007，等待機載端 VLA 傳送本地 ENU 公尺航點"""
    sock_wp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock_wp.bind(("0.0.0.0", listen_port))
    print(f"\n[Ground Controller] 正在監聽 Port {listen_port}，等待機載端 VLA 傳送巡檢航點...")

    try:
        while True:
            data, addr = sock_wp.recvfrom(65535)
            payload = json.loads(data.decode("utf-8"))
            raw_wps = payload.get("waypoints", [])
            if not raw_wps:
                continue

            waypoints = []
            for seq, pt in enumerate(raw_wps, start=1):
                x_m, y_m, z_m = float(pt[0]), float(pt[1]), float(pt[2])
                if z_m > MAX_ALT_LIMIT:
                    z_m = 7.0
                dx = x_m - home_x_in_img
                dy = y_m - home_y_in_img
                waypoints.append((seq, dx, dy, z_m))

            print(f"✅ 已從機載端 {addr[0]} 接收 {len(waypoints)} 個 VLA 巡檢航點！")
            break
    finally:
        sock_wp.close()

    takeoff_alt = min(takeoff_alt, MAX_ALT_LIMIT)
    mission_yaw = None
    return takeoff_alt, mission_yaw, waypoints


def confirm_vla_mission_dialog(takeoff_alt, waypoints):
    """彈出置頂視窗對話框，供操作員審核 VLA 航點並確認是否起飛"""
    # 計算總航程（含 Home -> WP1 -> ... -> WPn -> Home）
    total_dist = 0.0
    prev_x, prev_y = 0.0, 0.0
    for _, dx, dy, _ in waypoints:
        total_dist += math.hypot(dx - prev_x, dy - prev_y)
        prev_x, prev_y = dx, dy
    total_dist += math.hypot(prev_x, prev_y)
    est_time_min = (total_dist / CRUISE_SPEED) / 60.0

    first_wp = waypoints[0]
    last_wp = waypoints[-1]

    msg = (
        f"已接收到機載端 VLA 自主規劃之太陽能板巡檢航點：\n\n"
        f"• 航點總數：{len(waypoints)} 點\n"
        f"• 起飛高度：{takeoff_alt:.1f} m\n"
        f"• 起點 (WP #{first_wp[0]})：X={first_wp[1]:.2f} m, Y={first_wp[2]:.2f} m, Z={first_wp[3]:.1f} m\n"
        f"• 終點 (WP #{last_wp[0]})：X={last_wp[1]:.2f} m, Y={last_wp[2]:.2f} m, Z={last_wp[3]:.1f} m\n"
        f"• 預估總航程：{total_dist:.1f} m（約 {est_time_min:.1f} 分鐘）\n\n"
        f"請確認航點圖無誤，是否核准無人機解鎖起飛執行任務？"
    )

    root = tk.Tk()
    root.withdraw()                  # 隱藏空白主視窗
    root.attributes("-topmost", True) # 強制對話框置頂於終端機與 QGC 之前
    approved = messagebox.askyesno("VLA 航點人工審核確認 (HITL)", msg, parent=root)
    root.destroy()
    return approved


# ==========================================
# 3. 新區間二型分段多項式模糊網路控制器 (ETM)
# ==========================================
class Altitude_ETM_Controller:
    def __init__(self):
        self.last_sent_state = np.zeros(2, dtype=float)
        self.last_control_u = 0.0
        self.ref_state = np.zeros(2, dtype=float)
        self.first_run = True

    def update(self, current_state, target_height, dt):
        r_input = np.array([0.0, 4.0 * target_height], dtype=float)
        self.ref_state += (AR_ALT @ self.ref_state + r_input) * dt
        e_trk = current_state - self.ref_state
        e_net = self.last_sent_state - current_state
        term_net = float(e_net.T @ OMEGA_ALT @ e_net)
        term_trk = float(e_trk.T @ OMEGA_ALT @ e_trk)
        triggered = False
        if self.first_run or (term_net > SIGMA_ALT * term_trk):
            triggered = True
            self.first_run = False
            self.last_sent_state = current_state.copy()
            u = float(np.clip(float(F1_ALT @ e_trk), -8.0, 8.0))
            self.last_control_u = u
        return self.last_control_u, triggered


class Fuzzy_ETM_Core:
    def __init__(self, omega, f1, f2):
        self.Omega, self.F1, self.F2 = omega, f1, f2
        self.last_sent_error, self.filtered_error = np.zeros(2), np.zeros(2)
        self.last_control_u, self.prev_final_u = 0.0, 0.0
        self.first_run, self.last_trigger_time = True, 0.0

    def update(self, error_body_frame, error_vel_body, dt, current_time):
        e_trk = np.array([error_body_frame, error_vel_body], dtype=float)
        e_net = self.last_sent_error - e_trk

        term_net = float(e_net.T @ self.Omega @ e_net)
        term_trk = float(e_trk.T @ self.Omega @ e_trk)

        triggered = False
        if self.first_run or ((term_net > SIGMA_POS * term_trk) and ((current_time - self.last_trigger_time) >= MIN_TRIGGER_INTERVAL)):
            triggered = True
            self.first_run = False
            self.last_trigger_time = current_time
            self.last_sent_error = e_trk.copy()

        self.filtered_error += (dt / TAU_FILTER_XY) * (self.last_sent_error - self.filtered_error)
        e_ctrl = self.filtered_error.copy()

        if abs(e_ctrl[0]) < POS_DEADZONE_XY: e_ctrl[0] = 0.0
        if abs(e_ctrl[1]) < VEL_DEADZONE_XY: e_ctrl[1] = 0.0

        # 依據追蹤誤差計算區間二型模糊歸屬函數權重 w2
        w2 = float(np.clip(abs(float(e_trk[0])) / POS_ERR_MAX, 0.0, 1.0))
        F_fuzzy = (1.0 - w2) * self.F1 + w2 * self.F2

        alpha = max(min(1.0, float(np.linalg.norm(e_ctrl)) / SOFT_ERR_XY), ALPHA_MIN)
        u_raw = float(alpha * (F_fuzzy @ e_ctrl) * GAIN_SCALE_XY)
        du = (u_raw - self.prev_final_u) / dt
        u_final = self.prev_final_u + np.sign(du) * RATE_LIMIT_XY * dt if abs(du) > RATE_LIMIT_XY else u_raw

        self.last_control_u = self.prev_final_u = float(u_final)
        return self.last_control_u, triggered


# ==========================================
# 4. 主程式 (VLA UDP Waypoints 巡檢模式)
# ==========================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pi-ip", type=str, default=None, help="樹莓派/Jetson/WSL IP")
    parser.add_argument("--no-confirm", action="store_true", help="由 UI 審核時略過重複對話框")
    args = parser.parse_args()

    if args.pi_ip:
        PI_IP = args.pi_ip.strip()
    else:
        PI_IP = input("請輸入樹莓派/Jetson IP (本地模擬請輸入 127.0.0.1): ").strip()
        if not PI_IP:
            PI_IP = "127.0.0.1"

    global REQUIRE_HUMAN_CONFIRM
    if args.no_confirm:
        REQUIRE_HUMAN_CONFIRM = False

    takeoff_alt, mission_yaw, waypoints = receive_vla_waypoints_udp(
        listen_port=UDP_WP_LISTEN_PORT,
        home_x_in_img=HOME_X_IN_IMG,
        home_y_in_img=HOME_Y_IN_IMG,
        takeoff_alt=TAKEOFF_ALT_M
    )
    
    if REQUIRE_HUMAN_CONFIRM:
        print("[Ground Controller] 等待操作員於對話框進行人工審核確認...")
        if not confirm_vla_mission_dialog(takeoff_alt, waypoints):
            print("⛔ 操作員已取消本次任務，未發送任何起飛與控制指令。")
            return
        print("✅ 人工審核通過，準備啟動飛控迴圈並起飛！")
    print(f"[Ground Controller] 起飛高度: {takeoff_alt:.1f}m | 監聽狀態: Port {UDP_LISTEN_PORT} | 發送指令: Port {UDP_SEND_PORT}")

    sock_recv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock_recv.bind(("0.0.0.0", UDP_LISTEN_PORT))
    sock_recv.settimeout(0.5)

    sock_send = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    alt_ctrl = Altitude_ETM_Controller()
    etm_pos_x = Fuzzy_ETM_Core(OMEGA_POS, F1_POS, F2_POS)
    etm_pos_y = Fuzzy_ETM_Core(OMEGA_POS, F1_POS, F2_POS)

    log_data = []
    home_initialized = False
    home_x = home_y = 0.0
    ref_x = ref_y = ref_z = 0.0
    last_cmd_roll = last_cmd_pitch = target_yaw = 0.0

    flight_state = "HOVER_HOME"
    wp_idx = 0
    hover_start_time = None
    land_start_time = 0.0
    land_start_z = 0.0

    start_time = prev_time = None
    last_print_time = last_send_time = 0.0

    try:
        while True:
            try:
                data, _ = sock_recv.recvfrom(1024)
            except socket.timeout:
                continue

            if len(data) == 36:
                x, y, z, vx, vy, vz, yaw, pi_ts = struct.unpack("<7fd", data)
                curr_time = time.time()

                if not home_initialized:
                    home_x, home_y = x, y
                    ref_x, ref_y, ref_z = home_x, home_y, takeoff_alt
                    target_yaw = mission_yaw if mission_yaw is not None else yaw
                    start_time = prev_time = curr_time
                    home_initialized = True
                    print(f"✅ Home 鎖定: X={home_x:.2f}, Y={home_y:.2f}。開始爬升至 {takeoff_alt:.1f}m...")

                dt = min(max(curr_time - prev_time, DT_MIN), DT_MAX)
                prev_time = curr_time
                elapsed = curr_time - start_time

                err_b_vx = vx * math.cos(yaw) + vy * math.sin(yaw)
                err_b_vy = -vx * math.sin(yaw) + vy * math.cos(yaw)

                # --------------------------------------------------
                # Waypoints 任務狀態機
                # --------------------------------------------------
                if flight_state == "HOVER_HOME":
                    mode = "Takeoff"
                    ref_x, ref_y, ref_z = home_x, home_y, takeoff_alt
                    if abs(z - takeoff_alt) < 0.5:
                        if hover_start_time is None:
                            hover_start_time = curr_time
                        elif (curr_time - hover_start_time) >= HOVER_BEFORE_TRAJ:
                            flight_state = "WAYPOINT_MISSION"
                            print(f"\n🚀 爬升完成，開始執行全區太陽能板 Waypoints 巡檢 (共 {len(waypoints)} 點)...")

                elif flight_state == "WAYPOINT_MISSION":
                    seq, dx, dy, wp_z = waypoints[wp_idx]
                    mode = f"WP_{seq:02d}"
                    tgt_x = home_x + dx
                    tgt_y = home_y + dy
                    tgt_z = wp_z

                    rem_x, rem_y = tgt_x - ref_x, tgt_y - ref_y
                    dist_ref_xy = math.hypot(rem_x, rem_y)
                    step_xy = CRUISE_SPEED * dt
                    if dist_ref_xy > step_xy:
                        ref_x += (rem_x / dist_ref_xy) * step_xy
                        ref_y += (rem_y / dist_ref_xy) * step_xy
                    else:
                        ref_x, ref_y = tgt_x, tgt_y

                    rem_z = tgt_z - ref_z
                    step_z = VERTICAL_SPEED * dt
                    if abs(rem_z) > step_z:
                        ref_z += math.copysign(step_z, rem_z)
                    else:
                        ref_z = tgt_z

                    dist_uav_xy = math.hypot(x - tgt_x, y - tgt_y)
                    dist_uav_z = abs(z - tgt_z)
                    if dist_ref_xy <= step_xy and dist_uav_xy < WP_ACCEPT_RADIUS and dist_uav_z < 0.5:
                        wp_idx += 1
                        if wp_idx >= len(waypoints):
                            flight_state = "RETURN_HOME"
                            print("\n🏁 全區太陽能板航點巡檢完成，啟動返航 (RTL)...")
                        else:
                            next_seq = waypoints[wp_idx][0]
                            print(f"📍 抵達 WP #{seq}，前往下一航點 WP #{next_seq}...")

                elif flight_state == "RETURN_HOME":
                    mode = "Return_Home"
                    rem_x, rem_y = home_x - ref_x, home_y - ref_y
                    dist_ref_xy = math.hypot(rem_x, rem_y)
                    step_xy = CRUISE_SPEED * dt
                    if dist_ref_xy > step_xy:
                        ref_x += (rem_x / dist_ref_xy) * step_xy
                        ref_y += (rem_y / dist_ref_xy) * step_xy
                    else:
                        ref_x, ref_y = home_x, home_y

                    if math.hypot(x - home_x, y - home_y) < 0.45:
                        flight_state = "LAND"
                        land_start_time = curr_time
                        land_start_z = z
                        print("\n🛬 抵達起飛點正上方，啟動降落...")

                elif flight_state == "LAND":
                    mode = "Land"
                    ref_x, ref_y = home_x, home_y
                    t_land = curr_time - land_start_time
                    ref_z = max(0.0, land_start_z - LANDING_SPEED * t_land)

                # ==========================================
                # 世界座標誤差轉換至機身座標系 (Body Frame)
                # ==========================================
                err_w_x = x - ref_x
                err_w_y = y - ref_y
                err_b_x = err_w_x * math.cos(yaw) + err_w_y * math.sin(yaw)
                err_b_y = -err_w_x * math.sin(yaw) + err_w_y * math.cos(yaw)

                # ==========================================
                # 區間二型模糊事件觸發控制量計算
                # ==========================================
                u_accel, trig_z = alt_ctrl.update(np.array([z, vz], dtype=float), ref_z, dt)
                thrust_cmd = float(np.clip(
                    (HOVER_THRUST + u_accel * THRUST_SCALE) / max(math.cos(last_cmd_roll) * math.cos(last_cmd_pitch), 0.5),
                    THR_MIN, THR_MAX
                ))

                u_pitch, trig_x = etm_pos_x.update(err_b_x, err_b_vx, dt, curr_time)
                u_roll, trig_y = etm_pos_y.update(err_b_y, err_b_vy, dt, curr_time)

                target_roll = float(np.clip(-u_roll, -ROLL_PITCH_LIMIT, ROLL_PITCH_LIMIT))
                target_pitch = float(np.clip(-u_pitch, -ROLL_PITCH_LIMIT, ROLL_PITCH_LIMIT))
                last_cmd_roll, last_cmd_pitch = target_roll, target_pitch

                is_triggered = int(trig_x or trig_y or trig_z)
                if is_triggered or (curr_time - last_send_time > 0.1):
                    sock_send.sendto(
                        struct.pack("<4fd", target_roll, target_pitch, target_yaw, thrust_cmd, curr_time),
                        (PI_IP, UDP_SEND_PORT)
                    )
                    last_send_time = curr_time

                curr_wp_seq = waypoints[wp_idx][0] if wp_idx < len(waypoints) else -1
                log_data.append([
                    elapsed, x, y, z, ref_x, ref_y, ref_z,
                    err_b_x, err_b_y, is_triggered, flight_state, curr_wp_seq
                ])

                if curr_time - last_print_time >= 0.2:
                    last_print_time = curr_time
                    trig_str = "TX" if is_triggered else "--"
                    print(f"[{mode:11}] T:{elapsed:5.1f}s | XYZ({x:+5.1f},{y:+5.1f},{z:+4.1f}) -> "
                          f"Ref({ref_x:+5.1f},{ref_y:+5.1f},{ref_z:+4.1f}) | "
                          f"R/P/Y({math.degrees(target_roll):+3.0f}°,{math.degrees(target_pitch):+3.0f}°,{math.degrees(target_yaw):+3.0f}°) | {trig_str}")

                if flight_state == "LAND" and ref_z <= 0.0 and z < 0.25:
                    print("\n[Ground Controller] 已降落，馬達全數鎖定！")
                    stop_msg = struct.pack("<4fd", 0.0, 0.0, 0.0, 0.0, time.time())
                    for _ in range(10):
                        sock_send.sendto(stop_msg, (PI_IP, UDP_SEND_PORT))
                        time.sleep(0.05)
                    break

    except KeyboardInterrupt:
        print("\n[Ground Controller] 使用者中斷任務")
    finally:
        sock_recv.close()
        sock_send.close()
        if log_data:
            fname = f"waypoints_etm_log_{time.strftime('%Y%m%d_%H%M%S')}.csv"
            with open(fname, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'Time', 'X', 'Y', 'Z', 'Ref_X', 'Ref_Y', 'Ref_Z',
                    'Err_B_X', 'Err_B_Y', 'Triggered', 'State', 'WP_Seq'
                ])
                writer.writerows(log_data)
            print(f"[Ground Controller] 紀錄已存至 {fname}")


if __name__ == "__main__":
    main()