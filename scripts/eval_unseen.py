
from pathlib import Path
import sys
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.dataset import CASIA2Dataset

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

REPO = ROOT / "third_party" / "dinov3"
WEIGHTS = ROOT / "weights" / (
    "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
)

CHECKPOINT = ROOT / "checkpoints" / "smoke_decoder.pth"
VAL_FILE = ROOT / "data" / "splits" / "val.txt"

# 必须和训练时的Decoder结构一致
class SimpleDecoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.project = nn.Sequential(
            nn.Conv2d(384 * 4, 96, 1),
            nn.GELU(),
            nn.Conv2d(96, 64, 3, padding=1),
            nn.GELU()
        )

        self.refine = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.GELU()
        )

        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, features):
        x = torch.cat(features, dim=1)
        x = self.project(x)

        x = F.interpolate(
            x, size=(64, 64),
            mode="bilinear",
            align_corners=False
        )

        x = self.refine(x)

        x = F.interpolate(
            x, size=(256, 256),
            mode="bilinear",
            align_corners=False
        )

        return self.head(x)


# 1. 加载数据
dataset = CASIA2Dataset(
    ROOT / "data" / "CASIA2",
    image_size=256
)

val_names = set(
    VAL_FILE.read_text(
        encoding="utf-8"
    ).splitlines()
)

indices = [
    i for i, (img_path, _) in enumerate(dataset.samples)
    if img_path.name in val_names
]

rng = random.Random(42)
indices = rng.sample(indices, min(16, len(indices)))

print("验证样本数量:", len(indices))

# 2. 加载冻结的DINOv3
backbone = torch.hub.load(
    str(REPO),
    "dinov3_vits16",
    source="local",
    weights=str(WEIGHTS)
).to(device).eval()

backbone.requires_grad_(False)

# 3. 加载训练好的Decoder
decoder = SimpleDecoder().to(device)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=device,
    weights_only=True
)

decoder.load_state_dict(checkpoint["decoder"])
decoder.eval()

# 临时测试：找回原来参与训练的8张图片
trained_names = set(checkpoint["sample_names"])

indices = [
    i for i, (img_path, _) in enumerate(dataset.samples)
    if img_path.name in trained_names
]

assert len(indices) == len(trained_names), \
    "原训练图片没有全部找到，请检查文件名"

print("重新测试原训练图片数量:", len(indices))

print("模型加载完成！")

mean = torch.tensor(
    [0.485, 0.456, 0.406],
    device=device
).view(1, 3, 1, 1)

std = torch.tensor(
    [0.229, 0.224, 0.225],
    device=device
).view(1, 3, 1, 1)

total_tp = 0
total_fp = 0
total_fn = 0

canvas = Image.new("RGB", (768, 280 * 4), "white")
draw = ImageDraw.Draw(canvas)

print("=" * 50)
print("开始验证未参与训练的图片")
print("=" * 50)

# 4. 对新图片进行推理
with torch.inference_mode():
    for j, idx in enumerate(indices):
        sample = dataset[idx]

        image = sample["image"].unsqueeze(0).to(device)
        target = sample["mask"].unsqueeze(0).to(device)

        x = (image - mean) / std

        features = backbone.get_intermediate_layers(
            x,
            n=[2, 5, 8, 11],
            reshape=True,
            norm=True
        )

        logits = decoder(features)
        probs = torch.sigmoid(logits)
        pred = probs >= 0.5
        gt = target >= 0.5

        tp = (pred & gt).sum().item()
        fp = (pred & ~gt).sum().item()
        fn = (~pred & gt).sum().item()

        total_tp += tp
        total_fp += fp
        total_fn += fn

        f1 = 2 * tp / (2 * tp + fp + fn + 1e-8)
        iou = tp / (tp + fp + fn + 1e-8)

        print(
            f"{j+1:02d}. {sample['name']} "
            f"F1={f1:.4f}, IoU={iou:.4f}"
        )

        # 保存前4张的可视化
        if j < 4:
            img_np = (
                sample["image"].permute(1, 2, 0).numpy()
                * 255
            ).clip(0, 255).astype(np.uint8)

            mask_np = (
                gt[0, 0].cpu().numpy().astype(np.uint8)
                * 255
            )

            pred_np = (
                pred[0, 0].cpu().numpy().astype(np.uint8)
                * 255
            )

            y = j * 280

            draw.text(
                (5, y + 5),
                f"Sample {j+1} | F1={f1:.3f}",
                fill="black"
            )

            canvas.paste(
                Image.fromarray(img_np), (0, y + 24)
            )
            canvas.paste(
                Image.fromarray(mask_np).convert("RGB"),
                (256, y + 24)
            )
            canvas.paste(
                Image.fromarray(pred_np).convert("RGB"),
                (512, y + 24)
            )

# 5. 汇总像素级指标
micro_f1 = (
    2 * total_tp /
    (2 * total_tp + total_fp + total_fn + 1e-8)
)

micro_iou = (
    total_tp /
    (total_tp + total_fp + total_fn + 1e-8)
)

print("=" * 50)
print(f"验证集 Micro Pixel-F1: {micro_f1:.4f}")
print(f"验证集 Micro IoU: {micro_iou:.4f}")

output = ROOT / "results" / "unseen_preview.png"
canvas.save(output)

print("可视化保存:", output)
print("验证完成！")