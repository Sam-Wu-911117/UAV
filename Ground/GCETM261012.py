#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import socket
import struct
import time
import math
import csv
import numpy as np

# ==========================================
# 1. 區間二型控制參數設定
# ==========================================
UAV_MASS = 3.5
HOVER_FORCE = UAV_MASS * 9.81

OMEGA_ALT = np.array([[11.2683, 16.5707], [16.5707, 25.0074]], dtype=float)
F1_ALT = np.array([-8.1979, -12.7244], dtype=float)
SIGMA_ALT = 0.00
AR_ALT = np.array([[0.0, 1.0], [-4.0, -4.0]], dtype=float)
HOVER_THRUST = 0.65
THRUST_SCALE = 0.045
THR_MIN, THR_MAX = 0.10, 0.90

OMEGA_POS = np.array([[282.0784, 501.9677], [501.9677, 893.5577]], dtype=float)
F1_POS = np.array([-2.4604, -4.4041], dtype=float)
F2_POS = np.array([-2.9273, -5.2102], dtype=float)
AR_POS = np.array([[0.0, 1.0], [-4.0, -4.0]], dtype=float)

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
FF_ACCEL_GAIN = 0.1
ROLL_PITCH_LIMIT = 0.6
DT_MIN, DT_MAX = 0.01, 0.03

# ==========================================
# 2. Waypoints 巡檢任務參數設定
# ==========================================
CRUISE_SPEED = 0.8             # 太陽能板巡檢速度 (m/s)
VERTICAL_SPEED = 1.0           # 升降參考速度 (m/s)
WP_ACCEPT_RADIUS = 0.5         # 航點到達判定半徑 (m)
HOVER_BEFORE_TRAJ = 3.0        # 起飛到達高度後穩定懸停時間 (s)
LANDING_SPEED = 0.5            # 降落速度 (m/s)
MAX_ALT_LIMIT = 20.0           # 安全高度上限 (m)

# 內建 QGC WPL 110 航點資料 (第 8 號航點已修正為 7.000000)
RAW_WAYPOINTS_STR = """QGC WPL 110
0	1	0	16	0	0	0	0	23.5629123	120.4686750	54.050000	1
1	0	3	22	0.00000000	0.00000000	0.00000000	0.00000000	0.00000000	0.00000000	15.000000	1
2	0	3	115	277.00000000	0.00000000	0.00000000	0.00000000	0.00000000	0.00000000	0.000000	1
3	0	3	16	0.00000000	0.00000000	0.00000000	0.00000000	23.56312890	120.46873850	15.000000	1
4	0	3	178	1.00000000	5.00000000	0.00000000	0.00000000	0.00000000	0.00000000	0.000000	1
5	0	3	16	0.00000000	0.00000000	0.00000000	0.00000000	23.56312890	120.46873850	7.000000	1
6	0	3	16	0.00000000	0.00000000	0.00000000	0.00000000	23.56311550	120.46887730	7.000000	1
7	0	3	16	0.00000000	0.00000000	0.00000000	0.00000000	23.56309030	120.46891270	7.000000	1
8	0	3	16	0.00000000	0.00000000	0.00000000	0.00000000	23.56310900	120.46871930	7.000000	1
9	0	3	16	0.00000000	0.00000000	0.00000000	0.00000000	23.56308900	120.46870030	7.000000	1
10	0	3	16	0.00000000	0.00000000	0.00000000	0.00000000	23.56308810	120.46870960	7.000000	1
11	0	3	16	0.00000000	0.00000000	0.00000000	0.00000000	23.56306510	120.46894820	7.000000	1
12	0	3	16	0.00000000	0.00000000	0.00000000	0.00000000	23.56303990	120.46898360	7.000000	1
13	0	3	16	0.00000000	0.00000000	0.00000000	0.00000000	23.56306400	120.46873410	7.000000	1
14	0	3	16	0.00000000	0.00000000	0.00000000	0.00000000	23.56303900	120.46876780	7.000000	1
15	0	3	16	0.00000000	0.00000000	0.00000000	0.00000000	23.56301470	120.46901900	7.000000	1
16	0	3	16	0.00000000	0.00000000	0.00000000	0.00000000	23.56298950	120.46905440	7.000000	1
17	0	3	16	0.00000000	0.00000000	0.00000000	0.00000000	23.56301390	120.46880160	7.000000	1
18	0	3	16	0.00000000	0.00000000	0.00000000	0.00000000	23.56298890	120.46883540	7.000000	1
19	0	3	16	0.00000000	0.00000000	0.00000000	0.00000000	23.56296430	120.46908980	7.000000	1
20	0	3	16	0.00000000	0.00000000	0.00000000	0.00000000	23.56293980	120.46911740	7.000000	1
21	0	3	16	0.00000000	0.00000000	0.00000000	0.00000000	23.56296380	120.46886910	7.000000	1
22	0	3	16	0.00000000	0.00000000	0.00000000	0.00000000	23.56293880	120.46890290	7.000000	1
23	0	3	16	0.00000000	0.00000000	0.00000000	0.00000000	23.56291970	120.46910050	7.000000	1
24	0	3	16	0.00000000	0.00000000	0.00000000	0.00000000	23.56289950	120.46908360	7.000000	1
25	0	3	16	0.00000000	0.00000000	0.00000000	0.00000000	23.56291370	120.46893670	7.000000	1
26	0	3	16	0.00000000	0.00000000	0.00000000	0.00000000	23.56288870	120.46897040	7.000000	1
27	0	3	16	0.00000000	0.00000000	0.00000000	0.00000000	23.56287940	120.46906670	7.000000	1
28	0	3	20	0.00000000	0.00000000	0.00000000	0.00000000	0.00000000	0.00000000	0.000000	1
"""

def parse_qgc_waypoints(wpl_str):
    """解析 QGC WPL 110 並將 GPS 轉換為相對 Home 點的本地 ENU 座標 (dx, dy, z)"""
    lines = [line.strip() for line in wpl_str.strip().splitlines() if line.strip()]
    home_lat, home_lon = None, None
    takeoff_alt = 15.0
    mission_yaw = None
    waypoints = []
    R_EARTH = 6378137.0

    for line in lines[1:]:
        parts = line.split()
        if len(parts) < 12:
            continue
        seq = int(parts[0])
        cmd = int(parts[3])
        p1 = float(parts[4])
        lat = float(parts[8])
        lon = float(parts[9])
        alt = float(parts[10])

        if seq == 0:
            home_lat, home_lon = lat, lon
            continue

        if cmd == 22:  # MAV_CMD_NAV_TAKEOFF
            takeoff_alt = min(alt, MAX_ALT_LIMIT)
        elif cmd == 115:  # MAV_CMD_CONDITION_YAW (北為0順時針 -> ENU 東為0逆時針)
            mission_yaw = math.radians(90.0 - p1)
            mission_yaw = math.atan2(math.sin(mission_yaw), math.cos(mission_yaw))
        elif cmd == 16 and home_lat is not None:  # MAV_CMD_NAV_WAYPOINT
            if alt > MAX_ALT_LIMIT:
                print(f"⚠️ [航點警告] WP #{seq} 高度 {alt:.1f}m 超過安全上限，已自動限制為 7.0m")
                alt = 7.0
            dx = math.radians(lon - home_lon) * R_EARTH * math.cos(math.radians(home_lat))
            dy = math.radians(lat - home_lat) * R_EARTH
            waypoints.append((seq, dx, dy, alt))

    return takeoff_alt, mission_yaw, waypoints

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
    def __init__(self, omega, f1, f2, ar):
        self.Omega, self.F1, self.F2, self.Ar = omega, f1, f2, ar
        self.last_sent_error, self.filtered_error = np.zeros(2), np.zeros(2)
        self.ref_state = np.zeros(2, dtype=float)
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
# 4. 主程式 (純 Waypoints 巡檢模式)
# ==========================================
def main():
    PI_IP = input("請輸入樹莓派/Jetson IP (本地模擬請輸入 127.0.0.1): ").strip()
    if not PI_IP:
        PI_IP = "127.0.0.1"

    takeoff_alt, mission_yaw, waypoints = parse_qgc_waypoints(RAW_WAYPOINTS_STR)
    print(f"\n[Ground Controller] 已載入 {len(waypoints)} 個太陽能板巡檢航點 | 起飛高度: {takeoff_alt:.1f}m")

    UDP_LISTEN_PORT = 5006  # 接收飛控物理狀態
    UDP_SEND_PORT = 5005    # 發送控制指令給飛控

    sock_recv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock_recv.bind(("0.0.0.0", UDP_LISTEN_PORT))
    sock_recv.settimeout(0.5)

    sock_send = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    alt_ctrl = Altitude_ETM_Controller()
    etm_pos_x = Fuzzy_ETM_Core(OMEGA_POS, F1_POS, F2_POS, AR_POS)
    etm_pos_y = Fuzzy_ETM_Core(OMEGA_POS, F1_POS, F2_POS, AR_POS)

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

    print(f"[Ground Controller] 監聽物理狀態: Port {UDP_LISTEN_PORT} | 發送控制指令: Port {UDP_SEND_PORT}")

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

                    # 水平方向線性插值推進虛擬參考點
                    rem_x, rem_y = tgt_x - ref_x, tgt_y - ref_y
                    dist_ref_xy = math.hypot(rem_x, rem_y)
                    step_xy = CRUISE_SPEED * dt
                    if dist_ref_xy > step_xy:
                        ref_x += (rem_x / dist_ref_xy) * step_xy
                        ref_y += (rem_y / dist_ref_xy) * step_xy
                    else:
                        ref_x, ref_y = tgt_x, tgt_y

                    # 垂直方向線性插值推進高度參考點
                    rem_z = tgt_z - ref_z
                    step_z = VERTICAL_SPEED * dt
                    if abs(rem_z) > step_z:
                        ref_z += math.copysign(step_z, rem_z)
                    else:
                        ref_z = tgt_z

                    # 判定無人機是否抵達當前航點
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
                if is_triggered or (curr_time - last_send_time > 0.4):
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