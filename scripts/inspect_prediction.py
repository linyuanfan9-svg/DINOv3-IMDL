
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(r"D:\DINOv3-IMDL")
RESULTS = ROOT / "results"

# 读取上一次训练保存的结果
image = Image.open(
    RESULTS / "smoke_prediction.png"
).convert("RGB")

# 根据 train_smoke.py 保存时的布局裁剪
gt = image.crop((256, 24, 512, 280)).convert("L")
prediction = image.crop((512, 24, 768, 280)).convert("L")

gt_np = np.array(gt) >= 128
pred_np = np.array(prediction) >= 128

# 计算这张图片的定位指标
tp = np.logical_and(pred_np, gt_np).sum()
fp = np.logical_and(pred_np, ~gt_np).sum()
fn = np.logical_and(~pred_np, gt_np).sum()

f1 = 2 * tp / (2 * tp + fp + fn + 1e-8)
iou = tp / (tp + fp + fn + 1e-8)

print(f"当前图片 Pixel-F1: {f1:.4f}")
print(f"当前图片 IoU: {iou:.4f}")

# 保存二值预测掩码
binary = Image.fromarray(
    (pred_np.astype(np.uint8) * 255)
)

output = RESULTS / "prediction_binary.png"
binary.save(output)

print("二值预测图保存到:", output)