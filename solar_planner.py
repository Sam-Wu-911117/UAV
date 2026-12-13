import cv2
import numpy as np
import matplotlib.pyplot as plt

# 解決 Matplotlib 中文標題變方框問題
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 1. 參數設定
# ==========================================
IMAGE_PATH = "PV_panel.png"  # 若為 jpg 請改為 PV_panel.jpg
IMG_WIDTH_M = 45.0           # 此張影像實際涵蓋之水平寬度 (m)
IMG_HEIGHT_M = 19.0          # 此張影像實際涵蓋之垂直高度 (m)
INSPECTION_ALTITUDE_M = 5.0  # 巡檢高度 (m)

def pixel_to_metric(pt_uv, w, h):
    u, v = pt_uv
    x_m = (u / w) * IMG_WIDTH_M
    y_m = ((h - v) / h) * IMG_HEIGHT_M
    return np.array([x_m, y_m])

# ==========================================
# 2. 讀取影像與太陽能板遮罩提取 (Stage 2)
# ==========================================
img = cv2.imread(IMAGE_PATH)
if img is None:
    raise FileNotFoundError(f"找不到檔案: {IMAGE_PATH}")

img_h, img_w, _ = img.shape
b, g, r = cv2.split(img.astype(np.float32))
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

is_cool_panel = (b - r > 8) & (b > 110) & (hsv[:, :, 1] < 110)
is_not_tree = ~((hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 80) & (hsv[:, :, 1] > 45))
mask = (is_cool_panel & is_not_tree).astype(np.uint8) * 255

mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

# ==========================================
# 3. 連通區域分析 ＋ 「逐排」PCA 估算共同斜向角度（修正處）
# ==========================================
num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

min_area = (img_w * img_h) * 0.0025
valid_rows_pts = []
row_dirs = []

for label_id in range(1, num_labels):
    if stats[label_id, cv2.CC_STAT_AREA] >= min_area:
        pts_vu = np.argwhere(labels == label_id)
        pts_uv = np.fliplr(pts_vu).astype(np.float32)
        valid_rows_pts.append(pts_uv)
        
        # 針對「單一排」做 PCA，確保抓到該排的斜向長軸
        _, eigvecs, _ = cv2.PCACompute2(pts_uv, mean=None)
        v = eigvecs[0]
        if v[0] < 0:  # 統一指向右上方 (u > 0)
            v = -v
        row_dirs.append(v)

# 取所有排的平均斜向單位向量作為共同排列方向
dir_para = np.mean(row_dirs, axis=0)
dir_para = dir_para / np.linalg.norm(dir_para)

# 垂直法向量指向「由左上指向右下」
dir_perp = np.array([-dir_para[1], dir_para[0]])
if dir_perp[0] + dir_perp[1] < 0:
    dir_perp = -dir_perp

theta_deg = np.degrees(np.arctan2(-dir_para[1], dir_para[0]))
print(f"偵測到太陽能板排數: {len(valid_rows_pts)} 排 | 共同傾斜角: {theta_deg:.1f}°")

# ==========================================
# 4. 提取每排獨立端點與類牛耕法排序 (Stage 3)
# ==========================================
rows_info = []
for pts_uv in valid_rows_pts:
    center_uv = np.mean(pts_uv, axis=0)
    proj_para = (pts_uv - center_uv) @ dir_para
    
    p_min, p_max = np.percentile(proj_para, [1, 99])
    start_uv = center_uv + p_min * dir_para  # 該排左下端點
    end_uv = center_uv + p_max * dir_para    # 該排右上端點
    
    start_m = pixel_to_metric(start_uv, img_w, img_h)
    end_m = pixel_to_metric(end_uv, img_w, img_h)
    
    rows_info.append({
        "perp_order": float(center_uv @ dir_perp),
        "start_uv": start_uv.astype(int),
        "end_uv": end_uv.astype(int),
        "start_m": start_m,
        "end_m": end_m,
        "length_m": float(np.linalg.norm(end_m - start_m))
    })

# 依「左上至右下」順序排列
rows_info.sort(key=lambda r: r["perp_order"])

# 生成類牛耕法往復航點（奇數排：左下->右上；偶數排：右上->左下）
waypoints_m = []
waypoints_uv = []
for idx, r in enumerate(rows_info):
    if idx % 2 == 0:
        p1_m, p2_m = r["start_m"], r["end_m"]
        p1_uv, p2_uv = r["start_uv"], r["end_uv"]
    else:
        p1_m, p2_m = r["end_m"], r["start_m"]
        p1_uv, p2_uv = r["end_uv"], r["start_uv"]
    
    waypoints_m.append(np.append(p1_m, INSPECTION_ALTITUDE_M))
    waypoints_m.append(np.append(p2_m, INSPECTION_ALTITUDE_M))
    waypoints_uv.extend([p1_uv, p2_uv])

wp_array = np.array(waypoints_m)
np.savetxt("pv_boustrophedon_waypoints.csv", wp_array, delimiter=",", header="X_m,Y_m,Z_m", comments="")
print(f"已輸出 {len(wp_array)} 個類牛耕法航點至 pv_boustrophedon_waypoints.csv")

# ==========================================
# 5. 視覺化驗證
# ==========================================
vis = img.copy()
for k in range(len(waypoints_uv) - 1):
    color = (0, 255, 255) if k % 2 == 0 else (0, 60, 255)
    cv2.arrowedLine(vis, tuple(waypoints_uv[k]), tuple(waypoints_uv[k+1]), color, 2, tipLength=0.04)

for idx, r in enumerate(rows_info):
    mid_uv = ((r["start_uv"] + r["end_uv"]) / 2).astype(int)
    cv2.putText(vis, f"R{idx+1}", tuple(mid_uv), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
ax1.imshow(mask, cmap="gray")
ax1.set_title("Stage 2: 太陽能板二值化遮罩")
ax1.axis("off")

ax2.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
ax2.set_title("Stage 3: 類牛耕法巡檢軌跡（黃：排內巡檢 / 紅：排間折返）")
ax2.axis("off")

plt.tight_layout()
plt.savefig("pv_trajectory_result.png", dpi=200)
plt.show()