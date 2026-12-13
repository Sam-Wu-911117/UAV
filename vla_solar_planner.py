import json
import re
import time
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText,
    CLIPSegProcessor,
    CLIPSegForImageSegmentation
)
import ast

import socket

GCS_IP = "127.0.0.1"    # 本機 WSL 模擬用 127.0.0.1；實機測試改為 Windows 地面站 IP
GCS_WP_PORT = 5007      # 機載端 VLA -> Windows 地面站（航點傳輸專用埠）

# 解決 Matplotlib 中文標題顯示問題
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 0. 全域參數與任務指令設定
# ==========================================
MODEL_ID = "HuggingFaceTB/SmolVLM2-256M-Video-Instruct"
IMAGE_PATH = "PV_panel.png"
IMG_WIDTH_M = 45.0
IMG_HEIGHT_M = 19.0
INSPECTION_ALTITUDE_M = 7.0
SWATH_WIDTH_M = 2.5  # 掃描行距（公尺），控制類牛耕法相鄰兩條黃線的間距
TURN_MARGIN_M = 0.0   # 巡檢端點向外延伸的轉彎緩衝距離（公尺）

# 測試時直接修改這句自然語言指令（例如將 upper_left 改為 lower_right）
# 第 25 行：改為繁體中文指令
USER_INSTRUCTION = "請以類牛耕法從右下角開始、左上角結束，巡檢所有太陽能板，並避開樹木。"

def pixel_to_metric(pt_uv, w, h):
    u, v = pt_uv
    x_m = (u / w) * IMG_WIDTH_M
    y_m = ((h - v) / h) * IMG_HEIGHT_M
    return np.array([x_m, y_m])

# ==========================================
# Stage 1: SmolVLM2 語意與任務約束解析
# ==========================================
def run_stage1_vlm(image_path, instruction):
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(f"[Stage 1] 載入 {MODEL_ID} 至 {device}...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None
    ).to(device)

    # run_stage1_vlm() 內的 prompt_text 改為中英對照雙樣本
    prompt_text = f"""Extract the mission parameters from the aerial image and Chinese instruction into a JSON object.

Example 1:
Instruction: 請以類牛耕法從左上角開始、右下角結束，巡檢所有太陽能板，並避開樹木。
JSON: {{"target": "solar_panel_array", "pattern": "boustrophedon", "inspection_start": "upper_left", "inspection_end": "lower_right", "avoid_zones": ["trees"], "row_orientation": "diagonal"}}

Example 2:
Instruction: 請以類牛耕法從右下角開始、左上角結束，巡檢所有太陽能板，並避開建築物。
JSON: {{"target": "solar_panel_array", "pattern": "boustrophedon", "inspection_start": "lower_right", "inspection_end": "upper_left", "avoid_zones": ["buildings"], "row_orientation": "diagonal"}}

Now process the following:
Instruction: {instruction}
JSON:"""

    image = Image.open(image_path).convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt_text}
            ]
        }
    ]

    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    ).to(device, dtype=dtype)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False,
            repetition_penalty=1.15  # 消除重複鍵值生成
        )

    generated_text = processor.batch_decode(
        generated_ids[:, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )[0].strip()

    print("=== SmolVLM2 原始輸出 ===")
    print(generated_text)
    print("=========================")

    cleaned_text = re.sub(r"```json|```", "", generated_text).strip()
    candidates = re.findall(r"\{[^{}]*\}", cleaned_text, re.DOTALL)

    config = None
    for cand in candidates:
        try:
            parsed = json.loads(cand)
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(cand)
            except Exception:
                continue
        if isinstance(parsed, dict) and "inspection_start" in parsed:
            config = parsed
            break

    if config is None:
        print("[Stage 1 警告] VLM 未輸出標準 JSON，自動啟用指令關鍵字保底解析。")
        inst_lower = instruction.lower()

        # 精準擷取「從...」或「from ...」後方的起點方位，避免誤抓終點詞
        if re.search(r"(從右下|右下角開始|from\s+lower_right)", inst_lower):
            start_pos, end_pos = "lower_right", "upper_left"
        elif re.search(r"(從右上|右上角開始|from\s+upper_right)", inst_lower):
            start_pos, end_pos = "upper_right", "lower_left"
        elif re.search(r"(從左下|左下角開始|from\s+lower_left)", inst_lower):
            start_pos, end_pos = "lower_left", "upper_right"
        else:
            start_pos, end_pos = "upper_left", "lower_right"

        config = {
            "target": "solar_panel_array",
            "pattern": "boustrophedon",
            "inspection_start": start_pos,
            "inspection_end": end_pos,
            "avoid_zones": ["obstacles"],
            "row_orientation": "auto"
        }

    with open("mission_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"[Stage 1] 完成（耗時 {time.time() - t0:.2f} 秒）| 解析起點: {config.get('inspection_start')}")
    
    # 無論 VLM 是否成功輸出 JSON，皆依明確指令校準起終點（防止輕量模型誤抄範例）
    inst_lower = instruction.lower()
    if re.search(r"(從右下|右下角開始|from\s+lower_right)", inst_lower):
        config["inspection_start"] = "lower_right"
        config["inspection_end"] = "upper_left"
    elif re.search(r"(從右上|右上角開始|from\s+upper_right)", inst_lower):
        config["inspection_start"] = "upper_right"
        config["inspection_end"] = "lower_left"
    elif re.search(r"(從左下|左下角開始|from\s+lower_left)", inst_lower):
        config["inspection_start"] = "lower_left"
        config["inspection_end"] = "upper_right"
    elif re.search(r"(從左上|左上角開始|from\s+upper_left)", inst_lower):
        config["inspection_start"] = "upper_left"
        config["inspection_end"] = "lower_right"

    return config

# ==========================================
# Stage 2: CLIPSeg 正負語意分割 ＋ 霍夫主軸解算 ＋ 掃描線切分
# ==========================================
def run_stage2_geometry(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"找不到檔案: {image_path}")

    img_h, img_w, _ = img.shape
    img_area = img_h * img_w
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. CLIPSeg 正負文字提示競爭分割（自動排除樹林、空白屋頂與建築雜物）
    print(f"[Stage 2] 執行 CLIPSeg 零樣本語意分割（原圖尺寸: {img_w}x{img_h}）...")
    clipseg_id = "CIDAS/clipseg-rd64-refined"
    seg_processor = CLIPSegProcessor.from_pretrained(clipseg_id)
    seg_model = CLIPSegForImageSegmentation.from_pretrained(clipseg_id).to(device)
    seg_model.eval()

    pil_img = Image.open(image_path).convert("RGB")
    prompts = [
        "solar panels",
        "trees and green foliage",
        "empty blank concrete roof",
        "building and road"
    ]

    inputs = seg_processor(
        text=prompts,
        images=[pil_img] * len(prompts),
        padding=True,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = seg_model(**inputs)

    logits = outputs.logits
    if logits.ndim == 2:
        logits = logits.unsqueeze(0)
    probs = torch.sigmoid(logits).cpu().numpy()

    # 將 352x352 語意熱力圖還原至原圖解析度
    pos_map = cv2.resize(probs[0], (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    neg_map = cv2.resize(np.max(probs[1:], axis=0), (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    print(f"[Stage 2] 太陽能板最高語意分數: {pos_map.max():.3f} | 負向最高分數: {neg_map.max():.3f}")

    # 僅保留「太陽能板分數高於所有負向類別」且達基本門檻的像素
    combined_mask = ((pos_map > neg_map) & (pos_map > 0.25)).astype(np.uint8) * 255

    # 保底：若極低解析度圖導致絕對分數偏低，改採相對高分區間
    if np.sum(combined_mask > 0) < img_area * 0.01:
        rel_thresh = max(0.10, float(np.percentile(pos_map, 75)))
        combined_mask = ((pos_map > neg_map) & (pos_map >= rel_thresh)).astype(np.uint8) * 255

    scale = max(img_w, img_h) / 1000.0
    k_open = max(3, int(5 * scale) | 1)
    k_close = max(5, int(9 * scale) | 1)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)))
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)))

    all_pts_vu = np.argwhere(combined_mask > 0)
    if len(all_pts_vu) == 0:
        raise ValueError("[Stage 2 錯誤] CLIPSeg 未擷取到任何太陽能板像素。")
    all_pts_uv = np.fliplr(all_pts_vu).astype(np.float32)

# 2. 遮罩內 Sobel 梯度方向加權直方圖：精準解算太陽能板真實排列主軸
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)

    # 向內侵蝕遮罩，避免外圍屋頂或樹林邊界干擾角度計算
    k_erode = max(5, int(15 * scale) | 1)
    inner_mask = cv2.erode(combined_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_erode, k_erode)))
    valid = inner_mask > 0
    if np.sum(valid) < 100:
        valid = combined_mask > 0

    mag_v = mag[valid]
    # 僅取前 25% 強邊緣（主要為太陽能板長邊與排間縫隙）參與投票
    strong = mag_v >= np.percentile(mag_v, 75)
    gx_s = gx[valid][strong]
    gy_s = gy[valid][strong]
    w_s = (mag_v[strong] ** 2)

    # 邊緣切線向量垂直於梯度向量：(tx, ty) = (gy, -gx)
    tx, ty = gy_s.copy(), -gx_s.copy()
    flip = tx < 0
    tx[flip] = -tx[flip]
    ty[flip] = -ty[flip]

    angles = np.degrees(np.arctan2(-ty, tx))  # 範圍 [-90, 90]
    bins = np.linspace(-90, 90, 91)           # 每 2 度一個區間
    hist, bin_edges = np.histogram(angles, bins=bins, weights=w_s)
    peak_idx = int(np.argmax(hist))
    peak_center = (bin_edges[peak_idx] + bin_edges[peak_idx + 1]) / 2.0

    # 取峰值附近 ±6° 內的加權平均作為精確主軸角
    near = np.abs(angles - peak_center) <= 6.0
    best_angle = float(np.average(angles[near], weights=w_s[near])) if np.any(near) else peak_center

    rad = np.radians(best_angle)
    dir_para = np.array([np.cos(rad), -np.sin(rad)], dtype=np.float32)
    dir_para = dir_para / np.linalg.norm(dir_para)

    dir_perp = np.array([-dir_para[1], dir_para[0]])
    if dir_perp[0] + dir_perp[1] < 0:
        dir_perp = -dir_perp

    # 3. 沿垂直主軸方向執行平行掃描線切分（含空白間隙切斷）
    px_per_m = ((img_w / IMG_WIDTH_M) + (img_h / IMG_HEIGHT_M)) / 2.0
    step_px = max(12.0, SWATH_WIDTH_M * px_per_m)
    max_gap_px = img_w * 0.10

    proj_perp = all_pts_uv @ dir_perp
    min_perp, max_perp = float(np.min(proj_perp)), float(np.max(proj_perp))

    rows_info = []
    for p_val in np.arange(min_perp + step_px * 0.5, max_perp, step_px):
        slice_pts = all_pts_uv[np.abs(proj_perp - p_val) <= (step_px * 0.45)]
        if len(slice_pts) < 30:
            continue

        proj_para = slice_pts @ dir_para
        order = np.argsort(proj_para)
        sorted_proj = proj_para[order]
        sorted_pts = slice_pts[order]

        gap_indices = np.where(np.diff(sorted_proj) > max_gap_px)[0] + 1
        segments = np.split(sorted_pts, gap_indices)
        best_seg = max(segments, key=len)

        center_uv = np.mean(best_seg, axis=0)
        rel_proj = (best_seg - center_uv) @ dir_para
        r_min, r_max = np.percentile(rel_proj, [1, 99])

        if (r_max - r_min) < (img_w * 0.08):
            continue

        start_uv = center_uv + r_min * dir_para
        end_uv = center_uv + r_max * dir_para

        rows_info.append({
            "perp_order": float(p_val),
            "start_uv": start_uv.astype(int),
            "end_uv": end_uv.astype(int),
            "start_m": pixel_to_metric(start_uv, img_w, img_h),
            "end_m": pixel_to_metric(end_uv, img_w, img_h)
        })

    theta_deg = np.degrees(np.arctan2(-dir_para[1], dir_para[0]))
    print(f"[Stage 2] CLIPSeg＋掃描線完成：{len(rows_info)} 條巡檢線 | 主軸角: {theta_deg:.1f}°")
    return img, combined_mask, rows_info

# ==========================================
# Stage 3: 類牛耕法動態排序 ＋ 貼邊直線切角轉彎（地面站風格）
# ==========================================
def run_stage3_boustrophedon(rows_info, config):
    start_corner = config.get("inspection_start", "upper_left").lower()

    reverse_rows = start_corner in ["lower_right", "lower_left"]
    rows_info.sort(key=lambda r: r["perp_order"], reverse=reverse_rows)
    start_from_right = start_corner in ["upper_right", "lower_right"]

    waypoints_m = []
    waypoints_uv = []
    segment_types = []  # 'scan': 巡檢直線段, 'turn': 排間直線切換段

    for idx, r in enumerate(rows_info):
        go_right_to_left = (idx % 2 == 1) if not start_from_right else (idx % 2 == 0)
        if not go_right_to_left:
            p1_m, p2_m = r["start_m"].copy(), r["end_m"].copy()
            p1_uv, p2_uv = r["start_uv"].astype(int), r["end_uv"].astype(int)
        else:
            p1_m, p2_m = r["end_m"].copy(), r["start_m"].copy()
            p1_uv, p2_uv = r["end_uv"].astype(int), r["start_uv"].astype(int)

        # 加入該排起點與終點（巡檢段）
        waypoints_m.append(np.append(p1_m, INSPECTION_ALTITUDE_M))
        waypoints_uv.append(p1_uv)
        segment_types.append("scan")

        waypoints_m.append(np.append(p2_m, INSPECTION_ALTITUDE_M))
        waypoints_uv.append(p2_uv)

        # 若後方還有下一排，直接以單一直線段連接至下一排起點（不插入弧線）
        if idx < len(rows_info) - 1:
            segment_types.append("turn")

    wp_array = np.array(waypoints_m)
    np.savetxt("pv_boustrophedon_waypoints.csv", wp_array, delimiter=",", header="X_m,Y_m,Z_m", comments="")
    
    print(f"[Stage 3] 依起點 '{start_corner}' 生成 {len(wp_array)} 個貼邊航點，已儲存至 pv_boustrophedon_waypoints.csv")
    # 透過 UDP Port 5007 將航點清單傳送至 Windows 地面控制器
    wp_payload = json.dumps({"waypoints": wp_array.tolist()}).encode("utf-8")
    sock_wp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for _ in range(3):  # 連續發送 3 次確保 UDP 接收無誤
        sock_wp.sendto(wp_payload, (GCS_IP, GCS_WP_PORT))
        time.sleep(0.05)
    sock_wp.close()
    print(f"[Stage 3] 已將 {len(wp_array)} 個航點透過 UDP 傳送至地面站 {GCS_IP}:{GCS_WP_PORT}")
    
    return waypoints_uv, wp_array, segment_types

# ==========================================
# 主程式執行與視覺化（已加入跨解析度自適應縮放）
# ==========================================
if __name__ == "__main__":
    mission_config = run_stage1_vlm(IMAGE_PATH, USER_INSTRUCTION)
    img, mask, rows_info = run_stage2_geometry(IMAGE_PATH)
    waypoints_uv, wp_array, segment_types = run_stage3_boustrophedon(rows_info, mission_config)

    # --- 繪圖區塊開始 ---
    img_h, img_w, _ = img.shape
    scale = max(img_w, img_h) / 1000.0
    line_w = max(2, int(2 * scale))
    dot_r = max(5, int(10 * scale))
    font_s = max(0.5, 0.7 * scale)
    text_w = max(1, int(2 * scale))
    offset = int(12 * scale)

    vis = img.copy()
    for k in range(len(waypoints_uv) - 1):
        if segment_types[k] == "scan":
            cv2.arrowedLine(vis, tuple(waypoints_uv[k]), tuple(waypoints_uv[k+1]), (0, 255, 255), line_w, tipLength=0.04)
        else:
            cv2.line(vis, tuple(waypoints_uv[k]), tuple(waypoints_uv[k+1]), (0, 60, 255), line_w, cv2.LINE_AA)
            
    for wp_idx, pt in enumerate(waypoints_uv, start=1):
        # 1. 畫出帶黑色外框的綠色航點圓點
        cv2.circle(vis, tuple(pt), max(5, dot_r // 2), (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(vis, tuple(pt), max(3, dot_r // 2 - 2), (0, 255, 0), -1, cv2.LINE_AA)

        # 2. 畫出「白字黑邊」的航點編號，確保在樹林與亮面背景皆清晰可讀
        text_pos = tuple(pt + np.array([6, -6]))
        cv2.putText(vis, str(wp_idx), text_pos, cv2.FONT_HERSHEY_SIMPLEX, font_s * 0.85, (0, 0, 0), text_w + 3, cv2.LINE_AA)
        cv2.putText(vis, str(wp_idx), text_pos, cv2.FONT_HERSHEY_SIMPLEX, font_s * 0.85, (255, 255, 255), text_w, cv2.LINE_AA)
            
    # 標示巡檢起點（綠圓 START）與終點（紅圓 END）
    cv2.circle(vis, tuple(waypoints_uv[0]), dot_r, (0, 255, 0), -1)
    cv2.putText(vis, "START", tuple(waypoints_uv[0] + np.array([offset, 5])), cv2.FONT_HERSHEY_SIMPLEX, font_s, (0, 255, 0), text_w)
    cv2.circle(vis, tuple(waypoints_uv[-1]), dot_r, (0, 0, 255), -1)
    cv2.putText(vis, "END", tuple(waypoints_uv[-1] + np.array([offset, 5])), cv2.FONT_HERSHEY_SIMPLEX, font_s, (0, 0, 255), text_w)

    for idx, r in enumerate(rows_info):
        mid_uv = ((r["start_uv"] + r["end_uv"]) / 2).astype(int)
        cv2.putText(vis, f"R{idx+1}", tuple(mid_uv), cv2.FONT_HERSHEY_SIMPLEX, font_s, (255, 255, 255), text_w)

    # 僅輸出純淨航點圖供後續 UI 介面展示（無外圍白邊、無中文字型警告、無視窗阻塞）
    UI_WAYPOINT_IMG = "vla_waypoint_result.png"
    cv2.imwrite(UI_WAYPOINT_IMG, vis)
    print(f"[Stage 3] 已輸出純淨航點圖至 {UI_WAYPOINT_IMG}")

    # --- 以下為舊版並排繪圖（含 Stage 2 黑白遮罩圖），已註解停用 ---
    # fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    # ax1.imshow(mask, cmap="gray")
    # ax1.set_title("Stage 2: Solar Panel Mask")
    # ax1.axis("off")
    #
    # ax2.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    # ax2.set_title(f"Stage 3: VLA Boustrophedon Path (Start: {mission_config.get('inspection_start', 'upper_left')})")
    # ax2.axis("off")
    #
    # plt.tight_layout()
    # plt.savefig("vla_e2e_result.png", dpi=200)
    # plt.show()