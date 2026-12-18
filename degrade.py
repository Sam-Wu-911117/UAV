import cv2

def resize_keep_ratio(input_path, output_path, target_width=1280):
    # 1. 讀取裁切後的原始圖片
    img = cv2.imread(input_path)
    if img is None:
        raise FileNotFoundError(f"無法讀取圖片：{input_path}")

    # 2. 取得原始高與寬，並計算等比例縮放後的新高度
    orig_h, orig_w = img.shape[:2]
    scale = target_width / orig_w
    target_height = int(orig_h * scale)

    # 3. 僅執行等比例降解析度 (不加模糊、不額外壓縮)
    resized = cv2.resize(img, (target_width, target_height), interpolation=cv2.INTER_AREA)

    # 4. 儲存圖片
    cv2.imwrite(output_path, resized)
    print(f"原始尺寸: {orig_w}x{orig_h} -> 輸出尺寸: {target_width}x{target_height}")

# 執行範例 (請代入你「未變形」的裁切原圖)
resize_keep_ratio(
    input_path="PV_panel_lowlight.png",
    output_path="PV_panel_lowlight_resized.jpg",
    target_width=1280  # 若想解析度更低，可改為 800 或 640
)