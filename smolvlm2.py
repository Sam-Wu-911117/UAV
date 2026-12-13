import json
import re
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

# ==========================================
# 1. 模型與輸入設定
# ==========================================
MODEL_ID = "HuggingFaceTB/SmolVLM2-256M-Video-Instruct"  # 若記憶體有限可改為 256M 版本
IMAGE_PATH = "PV_panel.png"
USER_INSTRUCTION = "請以類牛耕法從右下角開始、左上角結束，巡檢所有太陽能板，並避開上方樹林。"

# ==========================================
# 2. 載入 SmolVLM2 模型與處理器
# ==========================================
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32

print(f"正在載入 {MODEL_ID} 至 {device}...")
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    torch_dtype=dtype,
    device_map="auto" if device == "cuda" else None
).to(device)

# ==========================================
# 3. 建構 One-Shot 結構化 Prompt（強制對齊 JSON 格式）
# ==========================================
USER_INSTRUCTION = "Inspect all solar panels using boustrophedon pattern from upper_left to lower_right, avoiding trees."

prompt_text = f"""Analyze the aerial image and the instruction below, then output ONLY a valid JSON object without any extra text.

Example output format:
{{
  "target": "solar_panel_array",
  "pattern": "boustrophedon",
  "inspection_start": "upper_left",
  "inspection_end": "lower_right",
  "avoid_zones": ["trees"],
  "row_orientation": "diagonal"
}}

Instruction: {USER_INSTRUCTION}
JSON Output:"""

image = Image.open(IMAGE_PATH).convert("RGB")

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt_text}
        ]
    }
]

# ==========================================
# 4. 執行推論與強健 JSON 解析
# ==========================================
inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt"
).to(device, dtype=dtype)

with torch.no_grad():
    generated_ids = model.generate(**inputs, max_new_tokens=256, do_sample=False)

generated_texts = processor.batch_decode(
    generated_ids[:, inputs["input_ids"].shape[1]:],
    skip_special_tokens=True
)[0].strip()

print("=== SmolVLM2 原始輸出 ===")
print(generated_texts)
print("=========================")

# 移除常見的 Markdown 標記 (```json ... ```) 後再萃取 JSON
cleaned_text = re.sub(r"```json|```", "", generated_texts).strip()
match = re.search(r"\{.*\}", cleaned_text, re.DOTALL)

if match:
    mission_config = json.loads(match.group(0))
    with open("mission_config.json", "w", encoding="utf-8") as f:
        json.dump(mission_config, f, indent=2, ensure_ascii=False)
    print("\n成功輸出任務設定至 mission_config.json:")
    print(json.dumps(mission_config, indent=2, ensure_ascii=False))
else:
    raise ValueError("模型輸出未包含有效 JSON 格式，請將上方「SmolVLM2 原始輸出」貼上以便調整。")