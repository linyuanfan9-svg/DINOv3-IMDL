
from pathlib import Path
import sys
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image, ImageDraw

# 项目路径
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.dataset import CASIA2Dataset

DATA = ROOT / "data" / "CASIA2"
SPLIT = ROOT / "data" / "splits" / "train.txt"
REPO = ROOT / "third_party" / "dinov3"
WEIGHTS = ROOT / "weights" / (
    "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
)

CKPT_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"
CKPT_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

random.seed(42)
torch.manual_seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("使用设备:", device)

# 1. 读取数据集
dataset = CASIA2Dataset(DATA, image_size=256)

train_names = set(
    SPLIT.read_text(encoding="utf-8").splitlines()
)

indices = [
    i for i, (img_path, _) in enumerate(dataset.samples)
    if img_path.name in train_names
]

random.shuffle(indices)

# 选择篡改面积适中的8张图片
selected = []

for idx in indices:
    sample = dataset[idx]
    ratio = sample["mask"].mean().item()

    if 0.02 <= ratio <= 0.60:
        selected.append(sample)

    if len(selected) == 8:
        break

if len(selected) < 8:
    raise RuntimeError("找不到足够的有效训练样本")

print("本次训练样本数:", len(selected))

# 2. 加载冻结的DINOv3
backbone = torch.hub.load(
    str(REPO),
    "dinov3_vits16",
    source="local",
    weights=str(WEIGHTS)
)

backbone = backbone.to(device).eval()
backbone.requires_grad_(False)

mean = torch.tensor(
    [0.485, 0.456, 0.406],
    device=device
).view(1, 3, 1, 1)

std = torch.tensor(
    [0.229, 0.224, 0.225],
    device=device
).view(1, 3, 1, 1)

# 3. 预先提取8张图片的特征
cache = []

print("正在提取DINOv3特征...")

with torch.no_grad():
    for sample in selected:
        image = sample["image"].unsqueeze(0).to(device)
        mask = sample["mask"].unsqueeze(0).to(device)

        normalized = (image - mean) / std

        features = backbone.get_intermediate_layers(
            normalized,
            n=[2, 5, 8, 11],
            reshape=True,
            norm=True
        )

        cache.append({
            "features": [f.detach() for f in features],
            "mask": mask,
            "image": sample["image"],
            "name": sample["name"]
        })

del backbone
torch.cuda.empty_cache()

print("特征提取完成！")


# 4. 简单的分割解码器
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


decoder = SimpleDecoder().to(device)

optimizer = torch.optim.AdamW(
    decoder.parameters(),
    lr=1e-3,
    weight_decay=1e-4
)


# 5. BCE + Dice Loss
def segmentation_loss(logits, target):
    bce = F.binary_cross_entropy_with_logits(
        logits, target
    )

    probs = torch.sigmoid(logits)

    intersection = (probs * target).sum(
        dim=(1, 2, 3)
    )

    union = (probs + target).sum(
        dim=(1, 2, 3)
    )

    dice = 1 - (
        (2 * intersection + 1) / (union + 1)
    ).mean()

    return bce + dice


# 6. 计算训练集Pixel-F1
@torch.no_grad()
def evaluate_training_f1():
    decoder.eval()

    tp = 0
    fp = 0
    fn = 0

    for sample in cache:
        logits = decoder(sample["features"])

        pred = torch.sigmoid(logits) > 0.5
        target = sample["mask"] > 0.5

        tp += (pred & target).sum().item()
        fp += (pred & ~target).sum().item()
        fn += (~pred & target).sum().item()

    return 2 * tp / (2 * tp + fp + fn + 1e-7)


# 7. 开始小样本过拟合训练
EPOCHS = 60

print("=" * 45)
print("开始训练分割解码器")
print("=" * 45)

for epoch in range(1, EPOCHS + 1):
    decoder.train()
    random.shuffle(cache)

    total_loss = 0.0

    for sample in cache:
        logits = decoder(sample["features"])
        target = sample["mask"]

        loss = segmentation_loss(logits, target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    if epoch == 1 or epoch % 10 == 0:
        f1 = evaluate_training_f1()

        print(
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"Loss: {total_loss / len(cache):.4f} | "
            f"Train Pixel-F1: {f1:.4f}"
        )

# 8. 保存解码器
checkpoint = CKPT_DIR / "smoke_decoder.pth"

torch.save({
    "decoder": decoder.state_dict(),
    "sample_names": [s["name"] for s in cache]
}, checkpoint)

print("模型保存至:", checkpoint)

# 9. 保存一张训练样本的预测结果
decoder.eval()
sample = cache[0]

with torch.no_grad():
    logits = decoder(sample["features"])
    prob = torch.sigmoid(logits)[0, 0].cpu().numpy()

image_np = (
    sample["image"].permute(1, 2, 0).numpy() * 255
).clip(0, 255).astype(np.uint8)

mask_np = (
    sample["mask"][0, 0].cpu().numpy() * 255
).astype(np.uint8)

pred_np = (prob * 255).astype(np.uint8)

canvas = Image.new("RGB", (768, 280), "white")
draw = ImageDraw.Draw(canvas)

draw.text((8, 5), "Image", fill="black")
draw.text((264, 5), "Ground Truth", fill="black")
draw.text((520, 5), "Prediction", fill="black")

canvas.paste(Image.fromarray(image_np), (0, 24))
canvas.paste(
    Image.fromarray(mask_np).convert("RGB"), (256, 24)
)
canvas.paste(
    Image.fromarray(pred_np).convert("RGB"), (512, 24)
)

output = RESULT_DIR / "smoke_prediction.png"
canvas.save(output)

print("预测结果保存至:", output)
print("小样本训练结束！")