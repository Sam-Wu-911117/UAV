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

GCS_IP = "127.0.0.1"
GCS_WP_PORT = 5007

plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 0. 全域參數與任務指令設定
# ==========================================
MODEL_ID = "HuggingFaceTB/SmolVLM2-256M-Video-Instruct"
IMAGE_PATH = "PV_panel.jpg"
IMG_WIDTH_M = 45.0
IMG_HEIGHT_M = 19.0
INSPECTION_ALTITUDE_M = 7.0
SWATH_WIDTH_M = 2.5
TURN_MARGIN_M = 0.0

USER_INSTRUCTION = "規劃巡檢路線高度為7m，類牛耕法，從左上角開始。"


def pixel_to_metric(pt_uv, w, h):
    u, v = pt_uv
    x_m = (u / w) * IMG_WIDTH_M
    y_m = ((h - v) / h) * IMG_HEIGHT_M
    return np.array([x_m, y_m])


def extract_altitude_from_instruction(instruction, default_alt=INSPECTION_ALTITUDE_M):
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
Instruction: 規劃巡檢路線高度為7m，類牛耕法，從左上角開始。
JSON: {{"target": "solar_panel_array", "pattern": "boustrophedon", "inspection_start": "upper_left", "altitude_m": 7.0, "avoid_zones": ["trees"], "row_orientation": "auto"}}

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
        config = {
            "target": "solar_panel_array",
            "pattern": "boustrophedon",
            "inspection_start": "upper_left",
            "avoid_zones": ["obstacles"],
            "row_orientation": "auto"
        }

    config["pattern"] = "boustrophedon"
    config["inspection_start"] = "upper_left"
    config["inspection_end"] = "lower_right"
    config["altitude_m"] = extract_altitude_from_instruction(instruction, INSPECTION_ALTITUDE_M)

    with open("mission_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(
        f"[Stage 1] 完成（耗時 {time.time() - t0:.2f} 秒）| "
        f"起點: {config.get('inspection_start')} | 高度: {config.get('altitude_m')} m"
    )
    return config


# ==========================================
# Stage 2: CLIPSeg 語意分割 ＋ 幾何主軸解算 ＋ 屋頂邊緣雜訊剔除 ＋ 緊密裁切框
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

    # 1. CLIPSeg 粗遮罩 ＋ Otsu 亮度分離 ＋ 形態學濾除細線
    rough_mask = (pos_map > neg_map) & (pos_map > 0.35)
    if np.sum(rough_mask) < img_area * 0.01:
        rel_thresh = max(0.15, float(np.percentile(pos_map, 80)))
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

    # 2. Sobel 梯度主軸角解算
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

    # 2.5 正交排向校驗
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

    # 3. 1D FFT 自適應排距 ＋ 亮度峰值鎖定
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
            print(f"[Stage 2] 1D FFT 量測太陽能板排距: {step_px:.1f} px")

    n_bins = max(16, int(np.ceil(perp_span)) + 1)
    bin_idx = np.clip((proj_perp - min_perp).astype(int), 0, n_bins - 1)
    gray_vals = gray_f[all_pts_vu[:, 0], all_pts_vu[:, 1]]
    bin_counts = np.bincount(bin_idx, minlength=n_bins)
    bin_sums = np.bincount(bin_idx, weights=gray_vals, minlength=n_bins)
    profile = np.divide(bin_sums, bin_counts, out=np.zeros(n_bins, dtype=np.float32), where=bin_counts > 0)

    k_smooth = max(3, int(step_px * 0.35) | 1)
    kernel = np.ones(k_smooth, dtype=np.float32) / k_smooth
    smooth_prof = np.convolve(profile, kernel, mode="same")

    # 放寬邊緣短排門檻（保留左上角第 1 排與右下角第 7 排，屋頂雜訊已由 Otsu＋開運算濾除）
    min_bin_count = max(18, int(np.max(bin_counts) * 0.12))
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
    raw_rows = []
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
        row_len = float(r_max - r_min)

        seg_uv_int = best_seg.astype(int)
        pos_score = float(np.mean(pos_map[seg_uv_int[:, 1], seg_uv_int[:, 0]]))

        raw_rows.append({
            "perp_order": float(p_val),
            "start_uv": (center_uv + r_min * dir_para).astype(int),
            "end_uv": (center_uv + r_max * dir_para).astype(int),
            "row_len": row_len,
            "pos_score": pos_score,
        })

    # 僅過濾極短雜訊（<16% 最大排長），完整保留頭尾較短的太陽能板排
    rows_info = []
    if raw_rows:
        max_len = max(r["row_len"] for r in raw_rows)
        max_pos = max(r["pos_score"] for r in raw_rows)
        for r in raw_rows:
            if r["row_len"] < max_len * 0.16:
                continue
            if r["pos_score"] < max_pos * 0.55:
                continue
            rows_info.append({
                "perp_order": r["perp_order"],
                "start_uv": r["start_uv"],
                "end_uv": r["end_uv"],
                "start_m": pixel_to_metric(r["start_uv"], img_w, img_h),
                "end_m": pixel_to_metric(r["end_uv"], img_w, img_h),
            })

    # 改以「整個太陽能板遮罩 all_pts_uv」計算裁切框，確保右側與邊角完全不被切掉
    if rows_info:
        all_end_pts = np.vstack([r["start_uv"] for r in rows_info] + [r["end_uv"] for r in rows_info])
        bound_pts = np.vstack([all_pts_uv, all_end_pts])
        pad_x = int(max(30, step_px * 0.55))
        pad_y = int(max(24, step_px * 0.45))
        x1 = max(0, int(np.min(bound_pts[:, 0])) - pad_x)
        y1 = max(0, int(np.min(bound_pts[:, 1])) - pad_y)
        x2 = min(img_w, int(np.max(bound_pts[:, 0])) + pad_x)
        y2 = min(img_h, int(np.max(bound_pts[:, 1])) + pad_y)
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
    rows_info.sort(key=lambda r: r["perp_order"])
    start_desc = "upper_left"

    waypoints_m = []
    waypoints_uv = []
    segment_types = []

    for idx, r in enumerate(rows_info):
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
    print(f"[Stage 3] 依起點 '{start_desc}'、高度 {alt_m:.1f}m 生成 {len(wp_array)} 個航點")

    if auto_send:
        wp_payload = json.dumps({"waypoints": wp_array.tolist()}).encode("utf-8")
        sock_wp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        for _ in range(3):
            sock_wp.sendto(wp_payload, (GCS_IP, GCS_WP_PORT))
            time.sleep(0.05)
        sock_wp.close()

    return waypoints_uv, wp_array, segment_types


# ==========================================
# 超粗高對比繪圖（無任何數字與文字，並自動裁切放大）
# ==========================================
def draw_waypoint_visualization(img, waypoints_uv, segment_types, crop_box=None):
    img_h, img_w, _ = img.shape
    scale = max(img_w, img_h) / 1000.0
    line_w = max(10, int(12 * scale))
    turn_w = max(6, int(7 * scale))
    dot_r = max(10, int(12 * scale))

    vis = img.copy()

    for k in range(len(waypoints_uv) - 1):
        p1 = tuple(waypoints_uv[k])
        p2 = tuple(waypoints_uv[k + 1])
        if segment_types[k] == "scan":
            cv2.arrowedLine(vis, p1, p2, (0, 0, 0), line_w + 8, cv2.LINE_AA, tipLength=0.045)
            cv2.arrowedLine(vis, p1, p2, (0, 50, 255), line_w, cv2.LINE_AA, tipLength=0.045)
        else:
            cv2.line(vis, p1, p2, (0, 0, 0), turn_w + 6, cv2.LINE_AA)
            cv2.line(vis, p1, p2, (255, 220, 0), turn_w, cv2.LINE_AA)

    for pt in waypoints_uv:
        center_pt = tuple(pt)
        cv2.circle(vis, center_pt, dot_r + 3, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(vis, center_pt, dot_r, (0, 230, 80), -1, cv2.LINE_AA)

    # 起點（亮綠）與終點（亮紅）圓點
    cv2.circle(vis, tuple(waypoints_uv[0]), dot_r + 6, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(vis, tuple(waypoints_uv[0]), dot_r + 3, (0, 255, 0), -1, cv2.LINE_AA)

    cv2.circle(vis, tuple(waypoints_uv[-1]), dot_r + 6, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(vis, tuple(waypoints_uv[-1]), dot_r + 3, (0, 0, 255), -1, cv2.LINE_AA)

    if crop_box is not None:
        x1, y1, x2, y2 = crop_box
        vis = vis[y1:y2, x1:x2]

    return vis


if __name__ == "__main__":
    mission_config = run_stage1_vlm(IMAGE_PATH, USER_INSTRUCTION)
    img, mask, rows_info, crop_box = run_stage2_geometry(IMAGE_PATH)
    waypoints_uv, wp_array, segment_types = run_stage3_boustrophedon(rows_info, mission_config)
    vis = draw_waypoint_visualization(img, waypoints_uv, segment_types, crop_box=crop_box)
    cv2.imwrite("vla_waypoint_result.png", vis)
    print("[Stage 3] 已輸出裁切加粗無數字航點圖至 vla_waypoint_result.png")