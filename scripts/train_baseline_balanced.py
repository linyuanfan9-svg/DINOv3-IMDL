# Baseline + 小面积篡改样本均衡采样实验。无需重新提取 DINOv3 特征。
from pathlib import Path
import sys
import csv
import json
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# 直接复用已跑通的基线网络、损失、评价和磁盘批次加载函数。
# 注意：与此脚本同放在 scripts 文件夹中。
import train_baseline as base
from datasets.dataset import CASIA2Dataset

SEED = 42
BATCH_SIZE = 8
EPOCHS = 30
PATIENCE = 7
LR = 3e-4
THRESHOLD = 0.5
WEIGHT_TINY = 2.0      # 篡改比例 < 1%
WEIGHT_SMALL = 1.5     # 1% <= 比例 < 5%
WEIGHT_OTHER = 1.0     # 比例 >= 5%

CKPT_PATH = ROOT / "checkpoints" / "baseline_balanced_best.pth"
LOG_PATH = ROOT / "results" / "baseline_balanced_log.csv"
PREVIEW_PATH = ROOT / "results" / "baseline_balanced_val_preview.png"


def load_verified_cache(split):
    cache_dir = ROOT / "data" / "feature_cache"
    split_path = ROOT / "data" / "splits" / f"{split}.txt"
    meta_path = cache_dir / f"{split}_meta.json"
    feat_path = cache_dir / f"{split}_features.npy"
    mask_path = cache_dir / f"{split}_masks.npy"
    for path in (split_path, meta_path, feat_path, mask_path):
        if not path.is_file():
            raise FileNotFoundError(f"文件不存在：{path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    names = meta.get("names")
    expected = [
        x.strip()
        for x in split_path.read_text(encoding="utf-8-sig").splitlines()
        if x.strip()
    ]
    if not isinstance(names, list) or len(names) != len(set(names)):
        raise RuntimeError(f"{split} 缓存的 names 不正确")
    if len(expected) != len(set(expected)) or set(names) != set(expected):
        raise RuntimeError(f"{split} 缓存名单与划分文件不一致")
    if meta.get("image_size") != 256:
        raise RuntimeError(f"{split} 图片尺寸配置不是 256")
    feat = np.load(feat_path, mmap_mode="r")
    mask = np.load(mask_path, mmap_mode="r")
    if feat.shape != (len(names), 4, 384, 16, 16):
        raise RuntimeError(f"{split} 特征尺寸异常: {feat.shape}")
    if mask.shape != (len(names), 1, 256, 256):
        raise RuntimeError(f"{split} 掩码尺寸异常: {mask.shape}")
    return feat, mask, names


def sampling_probs(masks):
    ratios = np.empty(len(masks), dtype=np.float64)
    for start in range(0, len(masks), 64):
        end = min(start + 64, len(masks))
        chunk = np.asarray(masks[start:end])
        ratios[start:end] = (
            np.count_nonzero(chunk >= 0.5, axis=(1, 2, 3)) / (256 * 256)
        )
    weights = np.where(
        ratios < 0.01, WEIGHT_TINY,
        np.where(ratios < 0.05, WEIGHT_SMALL, WEIGHT_OTHER)
    )
    p = weights / weights.sum()
    print(
        "训练集原始面积比例：",
        f"<1% {(ratios < 0.01).mean():.1%}; ",
        f"1%-5% {((ratios >= 0.01) & (ratios < 0.05)).mean():.1%}; ",
        f">=5% {(ratios >= 0.05).mean():.1%}"
    )
    print(
        "新采样概率：",
        f"<1% {p[ratios < 0.01].sum():.1%}; ",
        f"1%-5% {p[(ratios >= 0.01) & (ratios < 0.05)].sum():.1%}; ",
        f">=5% {p[ratios >= 0.05].sum():.1%}"
    )
    return p


@torch.no_grad()
def preview(model, feat_np, mask_np, names, device):
    dataset = CASIA2Dataset(base.DATA, image_size=256)
    lookup = {p.name: i for i, (p, _) in enumerate(dataset.samples)}
    if len(lookup) != len(dataset.samples):
        raise RuntimeError("数据集中有重复文件名")
    model.eval()
    canvas = Image.new("RGB", (768, 280 * min(4, len(names))), "white")
    draw = ImageDraw.Draw(canvas)
    for i in range(min(4, len(names))):
        if names[i] not in lookup:
            raise RuntimeError(f"预览图片缺失：{names[i]}")
        image = dataset[lookup[names[i]]]["image"]
        features, gt_float = base.load_batch(
            feat_np, mask_np, np.array([i])
        )
        logits = model(features)
        pred = (torch.sigmoid(logits)[0, 0] >= THRESHOLD).cpu()
        gt = (gt_float[0, 0] >= 0.5).cpu()
        tp = (pred & gt).sum().item()
        fp = (pred & ~gt).sum().item()
        fn = (~pred & gt).sum().item()
        f1 = 2 * tp / (2 * tp + fp + fn + 1e-8)
        y = 280 * i
        draw.text((5, y + 5), f"Val {i+1} | F1={f1:.3f}", fill="black")
        img = (image.permute(1, 2, 0).numpy() * 255).clip(0,255).astype(np.uint8)
        gt_img = (gt.numpy().astype(np.uint8) * 255)
        pred_img = (pred.numpy().astype(np.uint8) * 255)
        canvas.paste(Image.fromarray(img), (0, y + 24))
        canvas.paste(Image.fromarray(gt_img).convert("RGB"), (256, y + 24))
        canvas.paste(Image.fromarray(pred_img).convert("RGB"), (512, y + 24))
    PREVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(PREVIEW_PATH)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)
    device = base.device
    print("设备:", device)
    train_feat, train_mask, train_names = load_verified_cache("train")
    val_feat, val_mask, val_names = load_verified_cache("val")
    if len(train_feat) != 4363 or len(val_feat) != 382:
        raise RuntimeError("请先准备完整的 4363 张训练缓存和 382 张验证缓存")
    if set(train_names) & set(val_names):
        raise RuntimeError("训练/验证图片文件名重叠")
    print(f"训练: {len(train_feat)} 张 | 验证: {len(val_feat)} 张")
    print("复用已有特征缓存，不重新运行 DINOv3")
    probabilities = sampling_probs(train_mask)

    model = base.SimpleDecoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    best_f1, best_epoch, stale = -1.0, 0, 0
    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    with LOG_PATH.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch","train_loss","val_loss","val_micro_f1",
                         "val_micro_iou","val_macro_f1","pred_ratio","gt_ratio"])
        for epoch in range(1, EPOCHS + 1):
            model.train()
            # 关键改动：按面积权重、有放回地抽取与原始训练集等量的样本
            order = rng.choice(
                len(train_feat), size=len(train_feat),
                replace=True, p=probabilities
            )
            train_loss_sum = 0.0
            for start in range(0, len(order), BATCH_SIZE):
                ids = order[start:start+BATCH_SIZE]
                features, target = base.load_batch(train_feat, train_mask, ids)
                optimizer.zero_grad(set_to_none=True)
                logits = model(features)
                loss = base.segmentation_loss(logits, target)
                loss.backward()
                optimizer.step()
                train_loss_sum += loss.item() * len(ids)

            train_loss = train_loss_sum / len(order)
            stats = base.evaluate(model, val_feat, val_mask)
            writer.writerow([
                epoch, train_loss, stats["loss"], stats["micro_f1"],
                stats["micro_iou"], stats["macro_f1"],
                stats["pred_ratio"], stats["gt_ratio"]
            ])
            f.flush()
            print(
                f"Epoch {epoch:03d} | TrainLoss={train_loss:.4f} | "
                f"ValLoss={stats['loss']:.4f} | ValF1={stats['micro_f1']:.4f} | "
                f"ValIoU={stats['micro_iou']:.4f} | "
                f"MacroF1={stats['macro_f1']:.4f} | "
                f"PredPos={stats['pred_ratio']:.2%}", flush=True
            )

            if stats["micro_f1"] > best_f1 + 1e-5:
                best_f1, best_epoch, stale = stats["micro_f1"], epoch, 0
                torch.save({
                    "decoder": model.state_dict(),
                    "epoch": epoch,
                    "val_micro_f1": best_f1,
                    "val_micro_iou": stats["micro_iou"],
                    "train_count": len(train_feat),
                    "val_count": len(val_feat),
                    "image_size": 256,
                    "sampling": "weighted_replacement",
                    "sampling_weights": [WEIGHT_TINY, WEIGHT_SMALL, WEIGHT_OTHER],
                }, CKPT_PATH)
            else:
                stale += 1
                if stale >= PATIENCE:
                    print(f"连续 {PATIENCE} 轮 F1 未改善，提前停止")
                    break

    saved = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["decoder"])
    preview(model, val_feat, val_mask, val_names, device)
    print("训练完成 | 最佳 Epoch:", best_epoch)
    print(f"最佳验证 Micro-F1: {best_f1:.4f}")
    print("模型:", CKPT_PATH)
    print("日志:", LOG_PATH)
    print("预测图:", PREVIEW_PATH)


if __name__ == "__main__":
    main()
