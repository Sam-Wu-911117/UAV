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
IMAGE_PATH = "sat_PV_panel.png"  # 測試衛星圖時改為 "sat_PV_panel.jpg"
IMG_WIDTH_M = 45.0           # 保底尺度參數（僅在 FFT 無法偵測週期時作為備援）
IMG_HEIGHT_M = 19.0
INSPECTION_ALTITUDE_M = 7.0
SWATH_WIDTH_M = 2.5          # 保底掃描行距（公尺）
TURN_MARGIN_M = 0.0          # 巡檢端點向外延伸的轉彎緩衝距離（公尺）

USER_INSTRUCTION = "規劃巡檢路線高度為7m，類牛耕法，從左上角開始。"


def pixel_to_metric(pt_uv, w, h):
    u, v = pt_uv
    x_m = (u / w) * IMG_WIDTH_M
    y_m = ((h - v) / h) * IMG_HEIGHT_M
    return np.array([x_m, y_m])


def extract_altitude_from_instruction(instruction, default_alt=INSPECTION_ALTITUDE_M):
    """從提示詞中解析巡檢高度（公尺），例如 '高度為7m' 或 '高度 10.5 公尺'"""
    m = re.search(r"高度(?:為|設定為|設為)?\s*(\d+(?:\.\d+)?)\s*(?:m|公尺|米)?", instruction, re.IGNORECASE)
    if m:
        return float(m.group(1))
    return float(default_alt)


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

    prompt_text = f"""Extract the mission parameters from the aerial image and Chinese instruction into a JSON object.

Example 1:
Instruction: 規劃巡檢路線高度為7m，類牛耕法，起點由地圖取得。
JSON: {{"target": "solar_panel_array", "pattern": "boustrophedon", "inspection_start": "from_map", "altitude_m": 7.0, "avoid_zones": ["trees"], "row_orientation": "auto"}}

Example 2:
Instruction: 請以類牛耕法從右下角開始、左上角結束，巡檢所有太陽能板，並避開建築物。
JSON: {{"target": "solar_panel_array", "pattern": "boustrophedon", "inspection_start": "lower_right", "inspection_end": "upper_left", "altitude_m": 7.0, "avoid_zones": ["buildings"], "row_orientation": "diagonal"}}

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
            repetition_penalty=1.15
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
        if isinstance(parsed, dict) and ("inspection_start" in parsed or "target" in parsed):
            config = parsed
            break

    if config is None:
        print("[Stage 1 警告] VLM 未輸出標準 JSON，自動啟用規則保底解析。")
        config = {
            "target": "solar_panel_array",
            "pattern": "boustrophedon",
            "inspection_start": "from_map",
            "avoid_zones": ["obstacles"],
            "row_orientation": "auto"
        }

    # 強制鎖定類牛耕法與動態解析高度
    config["pattern"] = "boustrophedon"
    config["altitude_m"] = extract_altitude_from_instruction(instruction, INSPECTION_ALTITUDE_M)

    # 強制鎖定類牛耕法、左上角起點與動態解析高度
    config["pattern"] = "boustrophedon"
    config["inspection_start"] = "upper_left"
    config["inspection_end"] = "lower_right"
    config["altitude_m"] = extract_altitude_from_instruction(instruction, INSPECTION_ALTITUDE_M)

    with open("mission_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(
        f"[Stage 1] 完成（耗時 {time.time() - t0:.2f} 秒）| "
        f"起點模式: {config.get('inspection_start')} | 高度: {config.get('altitude_m')} m"
    )
    return config


# ==========================================
# Stage 2: CLIPSeg 正負語意分割 ＋ Sobel 主軸解算 ＋ 正交校驗 ＋ 1D FFT 自適應掃描線切分
# ==========================================
def run_stage2_geometry(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"找不到檔案: {image_path}")

    img_h, img_w, _ = img.shape
    img_area = img_h * img_w
    device = "cuda" if torch.cuda.is_available() else "cpu"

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

    pos_map = cv2.resize(probs[0], (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    neg_map = cv2.resize(np.max(probs[1:], axis=0), (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    print(f"[Stage 2] 太陽能板最高語意分數: {pos_map.max():.3f} | 負向最高分數: {neg_map.max():.3f}")

    # 1. CLIPSeg 粗遮罩 ＋ Otsu 亮度分離（排除深色混凝土屋頂）＋ 大核開運算（濾除細白邊線）
    rough_mask = (pos_map > neg_map) & (pos_map > 0.30)
    if np.sum(rough_mask) < img_area * 0.01:
        rel_thresh = max(0.12, float(np.percentile(pos_map, 78)))
        rough_mask = (pos_map > neg_map) & (pos_map >= rel_thresh)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if np.sum(rough_mask) > 100:
        otsu_thresh, _ = cv2.threshold(gray[rough_mask], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        combined_mask = (rough_mask & (gray >= otsu_thresh)).astype(np.uint8) * 255
    else:
        combined_mask = rough_mask.astype(np.uint8) * 255

    if np.sum(combined_mask > 0) < img_area * 0.008:
        combined_mask = rough_mask.astype(np.uint8) * 255

    scale = max(img_w, img_h) / 1000.0
    k_open = max(7, int(11 * scale) | 1)
    k_close = max(5, int(7 * scale) | 1)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)))
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)))

    all_pts_vu = np.argwhere(combined_mask > 0)
    if len(all_pts_vu) == 0:
        raise ValueError("[Stage 2 錯誤] CLIPSeg 未擷取到任何太陽能板像素。")
    all_pts_uv = np.fliplr(all_pts_vu).astype(np.float32)

    # 2. 遮罩內 Sobel 梯度方向加權直方圖：解算候選主軸角
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)

    k_erode = max(5, int(13 * scale) | 1)
    inner_mask = cv2.erode(combined_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_erode, k_erode)))
    valid = inner_mask > 0
    if np.sum(valid) < 100:
        valid = combined_mask > 0

    mag_v = mag[valid]
    strong = mag_v >= np.percentile(mag_v, 75)
    gx_s = gx[valid][strong]
    gy_s = gy[valid][strong]
    w_s = (mag_v[strong] ** 2)

    tx, ty = gy_s.copy(), -gx_s.copy()
    flip = tx < 0
    tx[flip] = -tx[flip]
    ty[flip] = -ty[flip]

    angles = np.degrees(np.arctan2(-ty, tx))
    bins = np.linspace(-90, 90, 91)
    hist, bin_edges = np.histogram(angles, bins=bins, weights=w_s)
    peak_idx = int(np.argmax(hist))
    peak_center = (bin_edges[peak_idx] + bin_edges[peak_idx + 1]) / 2.0

    near = np.abs(angles - peak_center) <= 6.0
    cand_angle = float(np.average(angles[near], weights=w_s[near])) if np.any(near) else peak_center

    # 2.5 正交排向校驗 ＋ 擷取 1D 亮度剖面
    perp_angle = cand_angle - 90.0 if cand_angle > 0 else cand_angle + 90.0
    gray_f = gray.astype(np.float32)
    center = (img_w / 2.0, img_h / 2.0)

    best_angle = cand_angle
    best_var = -1.0
    best_row_means = None

    for test_ang in (cand_angle, perp_angle):
        M = cv2.getRotationMatrix2D(center, -test_ang, 1.0)
        rot_gray = cv2.warpAffine(gray_f, M, (img_w, img_h), flags=cv2.INTER_LINEAR)
        rot_mask = cv2.warpAffine(combined_mask, M, (img_w, img_h), flags=cv2.INTER_NEAREST) > 0

        row_counts = rot_mask.sum(axis=1)
        valid_rows = row_counts > max(10, int(np.max(row_counts) * 0.15))
        if valid_rows.sum() < 5:
            continue

        row_means = (rot_gray * rot_mask).sum(axis=1)[valid_rows] / row_counts[valid_rows]
        score = float(np.var(row_means))
        if score > best_var:
            best_var = score
            best_angle = test_ang
            best_row_means = row_means

    rad = np.radians(best_angle)
    dir_para = np.array([np.cos(rad), -np.sin(rad)], dtype=np.float32)
    dir_para = dir_para / np.linalg.norm(dir_para)

    dir_perp = np.array([-dir_para[1], dir_para[0]])
    if dir_perp[0] + dir_perp[1] < 0:
        dir_perp = -dir_perp

    # 3. 1D FFT 自適應排距 ＋ 高門檻 1D 亮度峰值鎖定
    proj_perp = all_pts_uv @ dir_perp
    proj_para_all = all_pts_uv @ dir_para
    min_perp, max_perp = float(np.min(proj_perp)), float(np.max(proj_perp))
    perp_span = max_perp - min_perp
    para_span = float(np.max(proj_para_all) - np.min(proj_para_all))

    px_per_m = ((img_w / IMG_WIDTH_M) + (img_h / IMG_HEIGHT_M)) / 2.0
    step_px = max(10.0, SWATH_WIDTH_M * px_per_m)

    if best_row_means is not None and len(best_row_means) >= 16:
        sig = best_row_means - np.mean(best_row_means)
        sig = sig * np.hanning(len(sig))
        n_fft = max(4096, len(sig) * 8)
        fft_mag = np.abs(np.fft.rfft(sig, n=n_fft))
        freqs = np.fft.rfftfreq(n_fft, d=1.0)

        min_period = max(12.0, perp_span / 14.0)
        max_period = max(min_period + 1.0, perp_span / 3.0)
        periods = 1.0 / np.where(freqs > 0, freqs, 1e-9)
        valid_f = (freqs > 0) & (periods >= min_period) & (periods <= max_period)

        if np.any(valid_f):
            valid_indices = np.where(valid_f)[0]
            best_idx = valid_indices[int(np.argmax(fft_mag[valid_indices]))]
            peak_f = freqs[best_idx]
            peak_mag = fft_mag[best_idx]

            half_f = peak_f / 2.0
            half_idx = int(np.argmin(np.abs(freqs - half_f)))
            if valid_f[half_idx] and fft_mag[half_idx] >= peak_mag * 0.50:
                peak_f = freqs[half_idx]

            step_px = float(1.0 / peak_f)
            print(f"[Stage 2] 1D FFT 自動量測太陽能板排距: {step_px:.1f} px (預估約 {perp_span / step_px:.1f} 排)")

    n_bins = max(16, int(np.ceil(perp_span)) + 1)
    bin_idx = np.clip((proj_perp - min_perp).astype(int), 0, n_bins - 1)
    gray_vals = gray_f[all_pts_vu[:, 0], all_pts_vu[:, 1]]
    bin_counts = np.bincount(bin_idx, minlength=n_bins)
    bin_sums = np.bincount(bin_idx, weights=gray_vals, minlength=n_bins)
    profile = np.divide(bin_sums, bin_counts, out=np.zeros(n_bins, dtype=np.float32), where=bin_counts > 0)

    k_smooth = max(3, int(step_px * 0.35) | 1)
    kernel = np.ones(k_smooth, dtype=np.float32) / k_smooth
    smooth_prof = np.convolve(profile, kernel, mode="same")

    # 提高像素量門檻（須達最大排像素量的 30% 以上），徹底剔除邊緣殘留雜訊
    min_bin_count = max(30, int(np.max(bin_counts) * 0.30))
    is_peak = np.zeros(n_bins, dtype=bool)
    is_peak[1:-1] = (
        (smooth_prof[1:-1] >= smooth_prof[:-2])
        & (smooth_prof[1:-1] > smooth_prof[2:])
        & (bin_counts[1:-1] >= min_bin_count)
    )
    cand_peaks = np.where(is_peak)[0]
    cand_peaks = cand_peaks[np.argsort(smooth_prof[cand_peaks])[::-1]]

    min_dist = step_px * 0.72
    selected_peaks = []
    for p in cand_peaks:
        if all(abs(p - sp) >= min_dist for sp in selected_peaks):
            selected_peaks.append(p)
    selected_peaks.sort()

    if len(selected_peaks) >= 2:
        p_vals = [min_perp + float(p) for p in selected_peaks]
    else:
        p_vals = list(np.arange(min_perp + step_px * 0.5, max_perp, step_px))

    max_gap_px = max(15.0, para_span * 0.18)
    min_row_len_px = max(20.0, para_span * 0.12)

    rows_info = []
    for p_val in p_vals:
        slice_pts = all_pts_uv[np.abs(proj_perp - p_val) <= (step_px * 0.35)]
        if len(slice_pts) < min_bin_count:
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

        if (r_max - r_min) < min_row_len_px:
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

    # 計算太陽能板陣列緊密裁切框 (x1, y1, x2, y2)，供上下兩張預覽圖放大顯示
    if rows_info:
        all_end_pts = np.vstack([r["start_uv"] for r in rows_info] + [r["end_uv"] for r in rows_info])
        pad = int(max(35, step_px * 0.95))
        x1 = max(0, int(np.min(all_end_pts[:, 0])) - pad)
        y1 = max(0, int(np.min(all_end_pts[:, 1])) - pad)
        x2 = min(img_w, int(np.max(all_end_pts[:, 0])) + pad)
        y2 = min(img_h, int(np.max(all_end_pts[:, 1])) + pad)
        crop_box = (x1, y1, x2, y2)
    else:
        crop_box = (0, 0, img_w, img_h)

    theta_deg = np.degrees(np.arctan2(-dir_para[1], dir_para[0]))
    print(f"[Stage 2] 完成：{len(rows_info)} 條巡檢線 | 主軸角: {theta_deg:.1f}° | 裁切框: {crop_box}")
    return img, combined_mask, rows_info, crop_box

# ==========================================
# Stage 3: 類牛耕法（固定左上角起點＋動態高度）
# ==========================================
def run_stage3_boustrophedon(rows_info, config, auto_send=False, home_uv=None, altitude_m=None):
    if not rows_info:
        raise ValueError("[Stage 3 錯誤] 無可用巡檢排線。")

    alt_m = float(altitude_m if altitude_m is not None else config.get("altitude_m", INSPECTION_ALTITUDE_M))

    # 依 perp_order 由小到大排序（0 為頂排），固定從左上角開始掃描
    rows_info.sort(key=lambda r: r["perp_order"])
    start_desc = "upper_left"

    waypoints_m = []
    waypoints_uv = []
    segment_types = []

    for idx, r in enumerate(rows_info):
        # 第 0 排（偶數排）由左到右，第 1 排（奇數排）由右到左
        go_right_to_left = (idx % 2 == 1)
        if not go_right_to_left:
            p1_m, p2_m = r["start_m"].copy(), r["end_m"].copy()
            p1_uv, p2_uv = r["start_uv"].astype(int), r["end_uv"].astype(int)
        else:
            p1_m, p2_m = r["end_m"].copy(), r["start_m"].copy()
            p1_uv, p2_uv = r["end_uv"].astype(int), r["start_uv"].astype(int)

        waypoints_m.append(np.append(p1_m, alt_m))
        waypoints_uv.append(p1_uv)
        segment_types.append("scan")

        waypoints_m.append(np.append(p2_m, alt_m))
        waypoints_uv.append(p2_uv)

        if idx < len(rows_info) - 1:
            segment_types.append("turn")

    wp_array = np.array(waypoints_m)
    np.savetxt("pv_boustrophedon_waypoints.csv", wp_array, delimiter=",", header="X_m,Y_m,Z_m", comments="")
    print(f"[Stage 3] 依起點 '{start_desc}'、高度 {alt_m:.1f}m 生成 {len(wp_array)} 個貼邊航點，已儲存至 pv_boustrophedon_waypoints.csv")

    if auto_send:
        wp_payload = json.dumps({"waypoints": wp_array.tolist()}).encode("utf-8")
        sock_wp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        for _ in range(3):
            sock_wp.sendto(wp_payload, (GCS_IP, GCS_WP_PORT))
            time.sleep(0.05)
        sock_wp.close()
        print(f"[Stage 3] 已將 {len(wp_array)} 個航點透過 UDP 傳送至地面站 {GCS_IP}:{GCS_WP_PORT}")

    return waypoints_uv, wp_array, segment_types
def draw_waypoint_visualization(img, waypoints_uv, segment_types, rows_info=None):
    """繪製高對比度巡檢航線與航點標記（供本機與地面站 UI 共用）"""
    img_h, img_w, _ = img.shape
    scale = max(img_w, img_h) / 1000.0
    line_w = max(4, int(5 * scale))
    turn_w = max(3, int(3.5 * scale))
    dot_r = max(7, int(9 * scale))
    font_s = max(0.65, 0.75 * scale)
    text_w = max(2, int(2.2 * scale))
    offset = int(14 * scale)

    vis = img.copy()

    # 先畫黑色外框描邊，再畫高飽和前景線，避免在亮白太陽能板上被吃色
    for k in range(len(waypoints_uv) - 1):
        p1 = tuple(waypoints_uv[k])
        p2 = tuple(waypoints_uv[k + 1])
        if segment_types[k] == "scan":
            cv2.arrowedLine(vis, p1, p2, (0, 0, 0), line_w + 4, cv2.LINE_AA, tipLength=0.035)
            cv2.arrowedLine(vis, p1, p2, (0, 90, 255), line_w, cv2.LINE_AA, tipLength=0.035)
        else:
            cv2.line(vis, p1, p2, (0, 0, 0), turn_w + 3, cv2.LINE_AA)
            cv2.line(vis, p1, p2, (255, 220, 0), turn_w, cv2.LINE_AA)

    for wp_idx, pt in enumerate(waypoints_uv, start=1):
        center_pt = tuple(pt)
        cv2.circle(vis, center_pt, dot_r + 2, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(vis, center_pt, dot_r, (0, 230, 80), -1, cv2.LINE_AA)

        text_pos = tuple(pt + np.array([offset // 2, -offset // 2]))
        cv2.putText(vis, str(wp_idx), text_pos, cv2.FONT_HERSHEY_SIMPLEX, font_s * 0.85, (0, 0, 0), text_w + 3, cv2.LINE_AA)
        cv2.putText(vis, str(wp_idx), text_pos, cv2.FONT_HERSHEY_SIMPLEX, font_s * 0.85, (255, 255, 255), text_w, cv2.LINE_AA)

    # 起點與終點高亮標示
    cv2.circle(vis, tuple(waypoints_uv[0]), dot_r + 4, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(vis, tuple(waypoints_uv[0]), dot_r + 2, (0, 255, 0), -1, cv2.LINE_AA)
    cv2.putText(vis, "START", tuple(waypoints_uv[0] + np.array([offset, 6])), cv2.FONT_HERSHEY_SIMPLEX, font_s, (0, 0, 0), text_w + 3, cv2.LINE_AA)
    cv2.putText(vis, "START", tuple(waypoints_uv[0] + np.array([offset, 6])), cv2.FONT_HERSHEY_SIMPLEX, font_s, (0, 255, 0), text_w, cv2.LINE_AA)

    cv2.circle(vis, tuple(waypoints_uv[-1]), dot_r + 4, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(vis, tuple(waypoints_uv[-1]), dot_r + 2, (0, 0, 255), -1, cv2.LINE_AA)
    cv2.putText(vis, "END", tuple(waypoints_uv[-1] + np.array([offset, 6])), cv2.FONT_HERSHEY_SIMPLEX, font_s, (0, 0, 0), text_w + 3, cv2.LINE_AA)
    cv2.putText(vis, "END", tuple(waypoints_uv[-1] + np.array([offset, 6])), cv2.FONT_HERSHEY_SIMPLEX, font_s, (0, 60, 255), text_w, cv2.LINE_AA)

    if rows_info:
        for idx, r in enumerate(rows_info):
            mid_uv = ((r["start_uv"] + r["end_uv"]) / 2).astype(int)
            cv2.putText(vis, f"R{idx+1}", tuple(mid_uv), cv2.FONT_HERSHEY_SIMPLEX, font_s, (0, 0, 0), text_w + 3, cv2.LINE_AA)
            cv2.putText(vis, f"R{idx+1}", tuple(mid_uv), cv2.FONT_HERSHEY_SIMPLEX, font_s, (255, 255, 255), text_w, cv2.LINE_AA)

    return vis
# ==========================================
# 主程式執行與視覺化（跨解析度自適應縮放）
# ==========================================
if __name__ == "__main__":
    mission_config = run_stage1_vlm(IMAGE_PATH, USER_INSTRUCTION)
    img, mask, rows_info = run_stage2_geometry(IMAGE_PATH)
    waypoints_uv, wp_array, segment_types = run_stage3_boustrophedon(rows_info, mission_config)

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
        cv2.circle(vis, tuple(pt), max(5, dot_r // 2), (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(vis, tuple(pt), max(3, dot_r // 2 - 2), (0, 255, 0), -1, cv2.LINE_AA)

        text_pos = tuple(pt + np.array([6, -6]))
        cv2.putText(vis, str(wp_idx), text_pos, cv2.FONT_HERSHEY_SIMPLEX, font_s * 0.85, (0, 0, 0), text_w + 3, cv2.LINE_AA)
        cv2.putText(vis, str(wp_idx), text_pos, cv2.FONT_HERSHEY_SIMPLEX, font_s * 0.85, (255, 255, 255), text_w, cv2.LINE_AA)

    cv2.circle(vis, tuple(waypoints_uv[0]), dot_r, (0, 255, 0), -1)
    cv2.putText(vis, "START", tuple(waypoints_uv[0] + np.array([offset, 5])), cv2.FONT_HERSHEY_SIMPLEX, font_s, (0, 255, 0), text_w)
    cv2.circle(vis, tuple(waypoints_uv[-1]), dot_r, (0, 0, 255), -1)
    cv2.putText(vis, "END", tuple(waypoints_uv[-1] + np.array([offset, 5])), cv2.FONT_HERSHEY_SIMPLEX, font_s, (0, 0, 255), text_w)

    for idx, r in enumerate(rows_info):
        mid_uv = ((r["start_uv"] + r["end_uv"]) / 2).astype(int)
        cv2.putText(vis, f"R{idx+1}", tuple(mid_uv), cv2.FONT_HERSHEY_SIMPLEX, font_s, (255, 255, 255), text_w)

    UI_WAYPOINT_IMG = "vla_waypoint_result.png"
    cv2.imwrite(UI_WAYPOINT_IMG, vis)
    print(f"[Stage 3] 已輸出純淨航點圖至 {UI_WAYPOINT_IMG}")