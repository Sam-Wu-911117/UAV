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
GCS_WP_PORT = 8080

plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

MODEL_ID = "HuggingFaceTB/SmolVLM2-256M-Video-Instruct"
IMAGE_PATH = "PV_panel_lowlight_resized.jpg"
IMG_WIDTH_M = 45.0
IMG_HEIGHT_M = 19.0
INSPECTION_ALTITUDE_M = 7.0
USER_INSTRUCTION = "規劃巡檢路線高度為7m，類牛耕法，從左上角開始。"

# 整排避讓靈敏度（單排飛行廊道內樹木覆蓋率 >= 此值即整排跳過）
TREE_COVER_THRESH = 0.06
# 換排端點避樹靈敏度（端點周圍樹木比例 >= 此值即往內縮）
END_TREE_THRESH = 0.02
# 端點離開樹木後額外往內縮的安全倍率（以平均太陽能板寬度為基準）
END_PULL_MARGIN_RATIO = 0.45
# 每一排兩端固定內縮比例（佔該排總長度，例如 0.08 代表兩端各少飛 8%，不飛到最底）
ROW_END_INSET_RATIO = 0.08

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
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt_text}]}]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    ).to(device, dtype=dtype)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=200, do_sample=False, repetition_penalty=1.15)

    generated_text = processor.batch_decode(generated_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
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
        config = {"target": "solar_panel_array", "pattern": "boustrophedon", "inspection_start": "upper_left", "avoid_zones": ["obstacles"], "row_orientation": "auto"}

    config["pattern"] = "boustrophedon"
    config["inspection_start"] = "upper_left"
    config["inspection_end"] = "lower_right"
    config["altitude_m"] = extract_altitude_from_instruction(instruction, INSPECTION_ALTITUDE_M)

    with open("mission_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"[Stage 1] 完成（耗時 {time.time() - t0:.2f} 秒）| 高度: {config.get('altitude_m')} m")
    return config


def _has_tree_near_point(tree_mask, pt_uv, radius_px, thresh=END_TREE_THRESH):
    img_h, img_w = tree_mask.shape
    x, y = int(round(pt_uv[0])), int(round(pt_uv[1]))
    x1, x2 = max(0, x - radius_px), min(img_w, x + radius_px + 1)
    y1, y2 = max(0, y - radius_px), min(img_h, y + radius_px + 1)
    if x2 <= x1 or y2 <= y1:
        return False
    return float(np.mean(tree_mask[y1:y2, x1:x2])) >= thresh
# ==========================================
# Stage 2: CLIPSeg ＋ Otsu 去屋頂 ＋ 輪廓長軸擷取 ＋ 智慧避樹濾除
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
    prompts = ["solar panels", "trees and green foliage", "empty blank concrete roof", "building and road"]
    inputs = seg_processor(text=prompts, images=[pil_img] * len(prompts), padding=True, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = seg_model(**inputs)

    logits = outputs.logits
    if logits.ndim == 2:
        logits = logits.unsqueeze(0)
    probs = torch.sigmoid(logits).cpu().numpy()

    pos_map = cv2.resize(probs[0], (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    tree_map = cv2.resize(probs[1], (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    neg_map = cv2.resize(np.max(probs[1:], axis=0), (img_w, img_h), interpolation=cv2.INTER_LINEAR)

    # 建立樹木遮罩（結合 CLIPSeg 樹木機率圖與 HSV 綠色植栽特徵）
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    green_hsv = (hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 40) & (hsv[:, :, 2] >= 30)
    tree_mask = (tree_map > 0.30) | ((tree_map > 0.18) & green_hsv)

    # 1. CLIPSeg 粗遮罩 ＋ Otsu 去除深色屋頂 ＋ 開運算去除細白屋頂邊線
    rough_mask = (pos_map > neg_map) & (pos_map > 0.28)
    if np.sum(rough_mask) < img_area * 0.01:
        rel_thresh = max(0.12, float(np.percentile(pos_map, 75)))
        rough_mask = (pos_map > neg_map) & (pos_map >= rel_thresh)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if np.sum(rough_mask) > 100:
        otsu_thresh, _ = cv2.threshold(gray[rough_mask], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        combined_mask = (rough_mask & (gray >= otsu_thresh)).astype(np.uint8) * 255
    else:
        combined_mask = rough_mask.astype(np.uint8) * 255

    scale = max(img_w, img_h) / 1000.0
    k_open = max(7, int(9 * scale) | 1)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)))

    # 2. 直接找所有太陽能板輪廓，以最小外接矩形長軸決定唯一正確排向（絕不 90° 翻轉）
    contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    min_blob_area = max(150.0, img_area * 0.0004)

    valid_blobs = []
    angle_vectors = []
    blob_widths = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_blob_area:
            continue
        rect = cv2.minAreaRect(cnt)
        (cx, cy), (rw, rh), ang = rect
        long_side = max(rw, rh)
        short_side = min(rw, rh)
        if short_side < 5:
            continue

        box = cv2.boxPoints(rect)
        e1 = box[1] - box[0]
        e2 = box[2] - box[1]
        long_vec = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
        long_vec = long_vec / (np.linalg.norm(long_vec) + 1e-9)
        if long_vec[0] < 0:
            long_vec = -long_vec

        valid_blobs.append({
            "pts": cnt.reshape(-1, 2).astype(np.float32),
            "area": area,
            "long_side": long_side,
            "short_side": short_side,
        })
        blob_widths.append(short_side)

        if long_side / short_side >= 1.6:
            angle_vectors.append((long_vec, area))

    if not valid_blobs:
        raise ValueError("[Stage 2 錯誤] 未偵測到太陽能板輪廓。")

    if angle_vectors:
        sin2 = sum(w * np.sin(2.0 * np.arctan2(v[1], v[0])) for v, w in angle_vectors)
        cos2 = sum(w * np.cos(2.0 * np.arctan2(v[1], v[0])) for v, w in angle_vectors)
        mean_rad = 0.5 * np.arctan2(sin2, cos2)
        dir_para = np.array([np.cos(mean_rad), np.sin(mean_rad)], dtype=np.float32)
    else:
        dir_para = np.array([1.0, 0.0], dtype=np.float32)

    if dir_para[0] < 0:
        dir_para = -dir_para

    dir_perp = np.array([-dir_para[1], dir_para[0]], dtype=np.float32)
    if dir_perp[0] + dir_perp[1] < 0:
        dir_perp = -dir_perp

    # 3. 依每塊輪廓在垂直軸上的投影中心進行同排合併
    median_w = float(np.median(blob_widths))
    merge_tol = max(12.0, median_w * 0.65)

    for b in valid_blobs:
        b["perp_c"] = float(np.mean(b["pts"] @ dir_perp))

    valid_blobs.sort(key=lambda b: b["perp_c"])
    groups = []
    for b in valid_blobs:
        if b["short_side"] < median_w * 0.35:
            continue
        if not groups or abs(b["perp_c"] - groups[-1]["perp_c"]) > merge_tol:
            groups.append({"perp_c": b["perp_c"], "pts_list": [b["pts"]]})
        else:
            groups[-1]["pts_list"].append(b["pts"])
            all_g_pts = np.vstack(groups[-1]["pts_list"])
            groups[-1]["perp_c"] = float(np.mean(all_g_pts @ dir_perp))

    # 4. 為每一排產生中心線起終點：換排處有樹先往內縮，整排被遮擋則跳過
    rows_info = []
    skipped_tree_rows = 0
    corridor_w = max(10, int(median_w * 1.3))
    end_check_radius = max(14, int(median_w * 0.9))
    step_px = max(4.0, median_w * 0.2)
    extra_margin = median_w * END_PULL_MARGIN_RATIO

    for g in groups:
        pts = np.vstack(g["pts_list"])
        center_uv = np.mean(pts, axis=0)
        rel_para = (pts - center_uv) @ dir_para
        r_min, r_max = np.percentile(rel_para, [1, 99])
        row_len = r_max - r_min
        if row_len < median_w * 1.2:
            continue

        # 每一排兩端固定往內縮，不飛到底
        inset = row_len * ROW_END_INSET_RATIO
        r_min += inset
        r_max -= inset

        # 左端（換排處）有樹則往內縮
        pulled_start = False
        while (r_max - r_min) >= median_w * 1.2:
            pt = center_uv + r_min * dir_para
            if _has_tree_near_point(tree_mask, pt, end_check_radius, END_TREE_THRESH):
                r_min += step_px
                pulled_start = True
            else:
                break
        if pulled_start:
            r_min += extra_margin

        # 右端（換排處）有樹則往內縮
        pulled_end = False
        while (r_max - r_min) >= median_w * 1.2:
            pt = center_uv + r_max * dir_para
            if _has_tree_near_point(tree_mask, pt, end_check_radius, END_TREE_THRESH):
                r_max -= step_px
                pulled_end = True
            else:
                break
        if pulled_end:
            r_max -= extra_margin

        # 內縮後若剩餘長度過短，直接跳過此排
        if (r_max - r_min) < median_w * 1.2:
            skipped_tree_rows += 1
            continue

        start_uv = (center_uv + r_min * dir_para).astype(int)
        end_uv = (center_uv + r_max * dir_para).astype(int)

        # 檢查內縮後整排飛行廊道內的樹木覆蓋比例
        row_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        cv2.line(row_mask, tuple(start_uv), tuple(end_uv), 255, corridor_w)
        row_pixels = row_mask > 0
        tree_ratio = float(np.sum(tree_mask & row_pixels)) / max(1, int(np.sum(row_pixels)))

        if tree_ratio >= TREE_COVER_THRESH:
            skipped_tree_rows += 1
            print(f"[Stage 2] 偵測到樹木遮擋（覆蓋率 {tree_ratio * 100:.1f}%），智慧跳過此排不畫路線")
            continue

        rows_info.append({
            "perp_order": g["perp_c"],
            "start_uv": start_uv,
            "end_uv": end_uv,
            "start_m": pixel_to_metric(start_uv, img_w, img_h),
            "end_m": pixel_to_metric(end_uv, img_w, img_h),
        })

    theta_deg = np.degrees(np.arctan2(-dir_para[1], dir_para[0]))
    print(f"[Stage 2] 完成：保留 {len(rows_info)} 排（已避開 {skipped_tree_rows} 排有樹區域）| 主軸角: {theta_deg:.1f}°")
    return img, combined_mask, rows_info


# ==========================================
# Stage 3: 類牛耕法（固定左上角起點＋動態高度）
# ==========================================
def run_stage3_boustrophedon(rows_info, config, auto_send=False, home_uv=None, altitude_m=None):
    if not rows_info:
        raise ValueError("[Stage 3 錯誤] 無可用巡檢排線。")

    alt_m = float(altitude_m if altitude_m is not None else config.get("altitude_m", INSPECTION_ALTITUDE_M))
    rows_info.sort(key=lambda r: r["perp_order"])

    waypoints_m, waypoints_uv, segment_types = [], [], []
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
    print(f"[Stage 3] 生成 {len(wp_array)} 個航點（高度 {alt_m:.1f}m）")

    if auto_send:
        wp_payload = json.dumps({"waypoints": wp_array.tolist()}).encode("utf-8")
        sock_wp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        for _ in range(3):
            sock_wp.sendto(wp_payload, (GCS_IP, GCS_WP_PORT))
            time.sleep(0.05)
        sock_wp.close()

    return waypoints_uv, wp_array, segment_types


# ==========================================
# 高對比粗線條繪圖（純路線箭頭，無任何點、數字與文字）
# ==========================================
def draw_waypoint_visualization(img, waypoints_uv, segment_types):
    img_h, img_w, _ = img.shape
    scale = max(img_w, img_h) / 1000.0
    line_w = max(7, int(8 * scale))
    turn_w = max(4, int(5 * scale))

    vis = img.copy()

    for k in range(len(waypoints_uv) - 1):
        p1 = tuple(waypoints_uv[k])
        p2 = tuple(waypoints_uv[k + 1])
        if segment_types[k] == "scan":
            cv2.arrowedLine(vis, p1, p2, (0, 0, 0), line_w + 6, cv2.LINE_AA, tipLength=0.04)
            cv2.arrowedLine(vis, p1, p2, (0, 50, 255), line_w, cv2.LINE_AA, tipLength=0.04)
        else:
            cv2.line(vis, p1, p2, (0, 0, 0), turn_w + 5, cv2.LINE_AA)
            cv2.line(vis, p1, p2, (255, 220, 0), turn_w, cv2.LINE_AA)

    return vis


if __name__ == "__main__":
    mission_config = run_stage1_vlm(IMAGE_PATH, USER_INSTRUCTION)
    img, mask, rows_info = run_stage2_geometry(IMAGE_PATH)
    waypoints_uv, wp_array, segment_types = run_stage3_boustrophedon(rows_info, mission_config)
    vis = draw_waypoint_visualization(img, waypoints_uv, segment_types)
    cv2.imwrite("vla_waypoint_result.png", vis)
    print("[Stage 3] 已輸出完整原圖航點圖至 vla_waypoint_result.png")