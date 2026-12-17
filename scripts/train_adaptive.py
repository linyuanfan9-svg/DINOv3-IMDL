from pathlib import Path
import sys
import csv
import json
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.dataset import CASIA2Dataset
from models.adaptive_fusion import AdaptiveFusionModel

DATA = ROOT / "data" / "CASIA2"
SPLITS = ROOT / "data" / "splits"
CACHE_DIR = ROOT / "data" / "feature_cache"
CKPT_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"

SEED = 42
IMAGE_SIZE = 256

# 先用少量样本完成训练流程测试，成功后改为 False。
DEBUG = False
DEBUG_TRAIN = 64
DEBUG_VAL = 32
DEBUG_EPOCHS = 2

TRAIN_BATCH_SIZE = 2
VAL_BATCH_SIZE = 4
ACCUMULATION_STEPS = 4
EPOCHS = 30
PATIENCE = 7
LR = 3e-4
WEIGHT_DECAY = 1e-4
THRESHOLD = 0.5


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CachedFusionDataset(Dataset):
    """Keep DINO features, RGB, and masks aligned by cache metadata filenames."""

    def __init__(self, base_dataset, split, limit=0):
        self.base = base_dataset
        meta_path = CACHE_DIR / f"{split}_meta.json"
        feat_path = CACHE_DIR / f"{split}_features.npy"
        mask_path = CACHE_DIR / f"{split}_masks.npy"
        split_path = SPLITS / f"{split}.txt"

        for path in (meta_path, feat_path, mask_path, split_path):
            if not path.is_file():
                raise FileNotFoundError(f"找不到文件: {path}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        names = meta.get("names")
        if not isinstance(names, list) or not names:
            raise RuntimeError(f"{meta_path} 没有有效的 names 字段")
        if len(names) != len(set(names)):
            raise RuntimeError(f"{meta_path} 存在重复图片名")
        if meta.get("image_size") != IMAGE_SIZE:
            raise RuntimeError("缓存的 image_size 与当前配置不一致")

        split_names = [
            name.strip() for name in
            split_path.read_text(encoding="utf-8-sig").splitlines()
            if name.strip()
        ]
        if len(split_names) != len(set(split_names)):
            raise RuntimeError(f"{split_path} 有重复图片名")
        if set(names) != set(split_names):
            raise RuntimeError(
                f"{split} 缓存文件名与 {split_path} 不匹配，"
                "请先核对缓存，而不是直接继续训练"
            )

        lookup = {}
        for i, (img_path, _) in enumerate(self.base.samples):
            if img_path.name in lookup:
                raise RuntimeError("数据集存在同名图像，无法安全匹配缓存")
            lookup[img_path.name] = i
        missing = set(names) - lookup.keys()
        if missing:
            raise RuntimeError(f"数据集缺少缓存对应图片: {sorted(missing)[:3]}")

        self.features = np.load(feat_path, mmap_mode="r")
        self.masks = np.load(mask_path, mmap_mode="r")
        self.names = names
        self.lookup = lookup

        if self.features.shape != (len(names), 4, 384, 16, 16):
            raise RuntimeError(f"{split} 特征缓存形状异常: {self.features.shape}")
        if self.masks.shape != (len(names), 1, 256, 256):
            raise RuntimeError(f"{split} 掩码缓存形状异常: {self.masks.shape}")

        if limit > 0:
            rng = np.random.default_rng(SEED + (0 if split == "train" else 1))
            self.positions = rng.choice(len(names), size=min(limit, len(names)), replace=False).tolist()
        else:
            self.positions = list(range(len(names)))

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, idx):
        pos = self.positions[idx]
        name = self.names[pos]
        sample = self.base[self.lookup[name]]
        image = sample["image"].float()
        image_name = sample["name"]
        if image_name != name:
            raise RuntimeError(f"图片索引错配: {image_name} != {name}")
        feat = torch.from_numpy(np.array(self.features[pos], copy=True)).float()
        mask = torch.from_numpy(np.array(self.masks[pos], copy=True)).float()

        if image.shape != (3, 256, 256):
            raise RuntimeError(f"图片尺寸异常: {name}: {tuple(image.shape)}")
        if not torch.isfinite(image).all().item() or image.min().item() < 0 or image.max().item() > 1:
            raise RuntimeError(f"图片输入应为[0,1]: {name}")
        if sample["mask"].shape != mask.shape or not torch.equal(sample["mask"] >= 0.5, mask >= 0.5):
            raise RuntimeError(
                f"{name} 的当前掩码与缓存不一致，"
                "检查是否启用随机增强或修改过数据预处理"
            )

        return image, feat, mask


def segmentation_loss(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)
    intersection = (probs * target).sum(dim=dims)
    union = (probs + target).sum(dim=dims)
    dice = 1 - ((2 * intersection + 1) / (union + 1)).mean()
    return bce + dice


def move_batch(batch, device):
    images, packed_features, masks = batch
    images = images.to(device, non_blocking=True)
    packed_features = packed_features.to(device, non_blocking=True)
    masks = masks.to(device, non_blocking=True)
    features = [packed_features[:, j] for j in range(4)]
    return images, features, masks


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_count = 0
    tp = fp = fn = 0
    macro_sum = 0.0
    pred_count = gt_count = 0

    for batch in loader:
        image, features, gt_float = move_batch(batch, device)
        logits = model(image, features)
        loss = segmentation_loss(logits, gt_float)
        b = image.shape[0]
        total_loss += loss.item() * b
        total_count += b
        pred = torch.sigmoid(logits) >= THRESHOLD
        gt = gt_float >= 0.5
        dims = (1, 2, 3)
        t = (pred & gt).sum(dim=dims).cpu().numpy().astype(np.float64)
        f = (pred & ~gt).sum(dim=dims).cpu().numpy().astype(np.float64)
        n = (~pred & gt).sum(dim=dims).cpu().numpy().astype(np.float64)
        tp += int(t.sum())
        fp += int(f.sum())
        fn += int(n.sum())
        d = 2 * t + f + n
        image_f1 = np.divide(2 * t, d, out=np.ones_like(d), where=d > 0)
        macro_sum += float(image_f1.sum())
        pred_count += int(pred.sum().item())
        gt_count += int(gt.sum().item())

    pixels = total_count * IMAGE_SIZE * IMAGE_SIZE
    return {
        "loss": total_loss / total_count,
        "micro_f1": 2 * tp / (2 * tp + fp + fn + 1e-8),
        "micro_iou": tp / (tp + fp + fn + 1e-8),
        "macro_f1": macro_sum / total_count,
        "pred_ratio": pred_count / pixels,
        "gt_ratio": gt_count / pixels,
    }


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    n = len(loader.dataset)
    total_loss = 0.0

    for batch_idx, batch in enumerate(loader):
        image, features, gt = move_batch(batch, device)
        logits = model(image, features)
        loss = segmentation_loss(logits, gt)
        batch_n = image.size(0)
        total_loss += loss.item() * batch_n

        # Count actual images in each gradient accumulation window. This
        # also correctly handles the final partial micro-batch/window.
        window_start = (batch_idx // ACCUMULATION_STEPS) * ACCUMULATION_STEPS * TRAIN_BATCH_SIZE
        window_images = min(ACCUMULATION_STEPS * TRAIN_BATCH_SIZE, n - window_start)
        (loss * (batch_n / window_images)).backward()

        if ((batch_idx + 1) % ACCUMULATION_STEPS == 0) or (batch_idx + 1 == len(loader)):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    return total_loss / n


@torch.no_grad()
def save_preview(model, dataset, device, output):
    model.eval()
    count = min(4, len(dataset))
    canvas = Image.new("RGB", (768, 280 * count), "white")
    draw = ImageDraw.Draw(canvas)

    for j in range(count):
        image, packed_feat, mask = dataset[j]
        image_gpu = image.unsqueeze(0).to(device)
        features = [packed_feat[k].unsqueeze(0).to(device) for k in range(4)]
        logits = model(image_gpu, features)
        pred = torch.sigmoid(logits)[0, 0] >= THRESHOLD
        gt = mask[0] >= 0.5
        tp = int((pred.cpu() & gt).sum().item())
        fp = int((pred.cpu() & ~gt).sum().item())
        fn = int((~pred.cpu() & gt).sum().item())
        f1 = 2 * tp / (2 * tp + fp + fn + 1e-8)
        y = 280 * j
        draw.text((8, y + 5), f"Val {j+1} | F1={f1:.3f}", fill="black")
        img_np = (image.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
        gt_np = gt.numpy().astype(np.uint8) * 255
        pred_np = pred.cpu().numpy().astype(np.uint8) * 255
        canvas.paste(Image.fromarray(img_np), (0, y + 24))
        canvas.paste(Image.fromarray(gt_np).convert("RGB"), (256, y + 24))
        canvas.paste(Image.fromarray(pred_np).convert("RGB"), (512, y + 24))

    canvas.save(output)


def main():
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("设备:", device)
    print("模式:", "DEBUG（仅用于检查流程）" if DEBUG else "FULL（正式融合训练）")
    base = CASIA2Dataset(DATA, image_size=IMAGE_SIZE)
    train_ds = CachedFusionDataset(base, "train", DEBUG_TRAIN if DEBUG else 0)
    val_ds = CachedFusionDataset(base, "val", DEBUG_VAL if DEBUG else 0)
    print(f"训练: {len(train_ds)} 张 | 验证: {len(val_ds)} 张")

    # Windows下先用单进程读取，避免mmap对象在工作进程间复制。
    train_loader = DataLoader(
        train_ds, batch_size=TRAIN_BATCH_SIZE, shuffle=True,
        num_workers=0, pin_memory=(device.type == "cuda"), drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=VAL_BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=(device.type == "cuda"), drop_last=False,
    )

    model = AdaptiveFusionModel().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    n_epochs = DEBUG_EPOCHS if DEBUG else EPOCHS
    prefix = "adaptive_debug" if DEBUG else "adaptive"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"{prefix}_best.pth"
    log_path = RESULT_DIR / f"{prefix}_log.csv"
    preview_path = RESULT_DIR / f"{prefix}_val_preview.png"
    best_f1, best_epoch, no_improve = -1.0, 0, 0

    with log_path.open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.writer(fp)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_micro_f1", "val_micro_iou", "val_macro_f1", "pred_ratio", "gt_ratio"])
        for epoch in range(1, n_epochs + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, device)
            stats = evaluate(model, val_loader, device)
            writer.writerow([epoch, train_loss, stats["loss"], stats["micro_f1"], stats["micro_iou"], stats["macro_f1"], stats["pred_ratio"], stats["gt_ratio"]])
            fp.flush()
            print(
                f"Epoch {epoch:03d} | TrainLoss={train_loss:.4f} | "
                f"ValLoss={stats['loss']:.4f} | ValF1={stats['micro_f1']:.4f} | "
                f"ValIoU={stats['micro_iou']:.4f} | MacroF1={stats['macro_f1']:.4f} | "
                f"PredPos={stats['pred_ratio']:.2%}"
            )
            if stats["micro_f1"] > best_f1 + 1e-5:
                best_f1 = stats["micro_f1"]
                best_epoch = epoch
                no_improve = 0
                torch.save({
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "val_micro_f1": best_f1,
                    "train_count": len(train_ds),
                    "val_count": len(val_ds),
                    "train_batch_size": TRAIN_BATCH_SIZE,
                    "accumulation_steps": ACCUMULATION_STEPS,
                    "debug": DEBUG,
                    "threshold": THRESHOLD,
                }, ckpt_path)
            else:
                no_improve += 1
                if no_improve >= PATIENCE:
                    print(f"连续 {PATIENCE} 轮验证 F1 无改善，提前停止")
                    break

    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"])
    save_preview(model, val_ds, device, preview_path)
    print("最佳 Epoch:", best_epoch)
    print(f"最佳验证 Micro-F1: {best_f1:.4f}")
    print("模型:", ckpt_path)
    print("日志:", log_path)
    print("预测预览:", preview_path)
    print("训练完成")


if __name__ == "__main__":
    main()
