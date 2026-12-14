#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import base64
import json
import os
import socket
import struct
import cv2
import numpy as np
import vla_solar_planner as planner

HOST = "0.0.0.0"
PORT = 5008


def recv_exact(conn, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("連線中斷")
        buf.extend(chunk)
    return bytes(buf)


def handle_client(conn):
    try:
        raw_len = recv_exact(conn, 4)
        msg_len = struct.unpack("!I", raw_len)[0]
        req = json.loads(recv_exact(conn, msg_len).decode("utf-8"))

        instruction = req["instruction"]
        alt_m = float(req.get("altitude_m", 7.0))
        img_bytes = base64.b64decode(req["image_b64"])

        in_path = "/tmp/remote_input.png"
        with open(in_path, "wb") as f:
            f.write(img_bytes)

        planner.INSPECTION_ALTITUDE_M = alt_m
        cfg = planner.run_stage1_vlm(in_path, instruction)
        img, _, rows_info = planner.run_stage2_geometry(in_path)
        waypoints_uv, _, seg_types = planner.run_stage3_boustrophedon(rows_info, cfg, auto_send=False)

        # 繪製機載端預覽軌跡圖並編碼回傳
        vis = img.copy()
        for k in range(len(waypoints_uv) - 1):
            if seg_types[k] == "scan":
                cv2.arrowedLine(vis, tuple(waypoints_uv[k]), tuple(waypoints_uv[k + 1]), (0, 255, 255), 2, tipLength=0.04)
            else:
                cv2.line(vis, tuple(waypoints_uv[k]), tuple(waypoints_uv[k + 1]), (0, 60, 255), 2, cv2.LINE_AA)
        for idx, pt in enumerate(waypoints_uv, start=1):
            cv2.circle(vis, tuple(pt), 5, (0, 255, 0), -1)
            cv2.putText(vis, str(idx), tuple(pt + np.array([6, -6])), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        _, enc_png = cv2.imencode(".png", vis)
        resp = {
            "status": "ok",
            "waypoints_uv": [pt.tolist() for pt in waypoints_uv],
            "vis_png_b64": base64.b64encode(enc_png.tobytes()).decode("utf-8"),
        }
        payload = json.dumps(resp).encode("utf-8")
        conn.sendall(struct.pack("!I", len(payload)) + payload)
    except Exception as e:
        err_payload = json.dumps({"status": "error", "message": str(e)}).encode("utf-8")
        conn.sendall(struct.pack("!I", len(err_payload)) + err_payload)
    finally:
        conn.close()


def main():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen(5)
    print(f"[Onboard Planner] 監聽中 {HOST}:{PORT}，等待地面端 UI 觸發規劃...")
    while True:
        conn, _ = srv.accept()
        handle_client(conn)


if __name__ == "__main__":
    main()