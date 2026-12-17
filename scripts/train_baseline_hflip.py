"""
Baseline + 水平翻转增强实验（DINOv3 已冻结，使用两套离线特征缓存）

每个 Epoch 对 4363 张原始训练图片各抽取一次；每张图片以 50% 的概率
使用水平翻转版本，否则使用原图版本。这样保持与原 Baseline 相同的
每轮样本数、Batch Size、Decoder、损失函数和训练超参数。

不修改原始/增强特征缓存，不增强验证集，不读取测试集。
"""

from pathlib import Path
import csv
import json
import random
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import train_baseline as base
from datasets.dataset import CASIA2Dataset

SEED = 42
IMAGE_SIZE = 256
BATCH_SIZE = 8
EPOCHS = 30
PATIENCE = 7
LR = 3e-4
WEIGHT_DECAY = 1e-4
THRESHOLD = 0.5
HFLIP_PROBABILITY = 0.5

ORIGINAL_CACHE = ROOT / "data" / "feature_cache"
HFLIP_CACHE = ROOT / "data" / "feature_cache_hflip"
SPLITS_DIR = ROOT / "data" / "splits"
CKPT_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"

CKPT_PATH = CKPT_DIR / "baseline_hflip_best.pth"
LOG_PATH = RESULT_DIR / "baseline_hflip_log.csv"
PREVIEW_PATH = RESULT_DIR / "baseline_hflip_val_preview.png"


def load_cache(directory, split):
    meta_file = directory / f"{split}_meta.json"
    feat_file = directory / f"{split}_features.npy"
    mask_file = directory / f"{split}_masks.npy"
    for path in (meta_file, feat_file, mask_file):
        if not path.is_file():
            raise FileNotFoundError(f"缺少缓存文件: {path}")

    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    names = meta.get("names")
    if not isinstance(names, list) or not names:
        raise RuntimeError(f"元数据缺少 names: {meta_file}")
    if len(names) != len(set(names)):
        raise RuntimeError(f"缓存存在重复图片名: {meta_file}")
    if meta.get("image_size") != IMAGE_SIZE:
        raise RuntimeError(f"缓存分辨率异常: {meta_file}")

    feature = np.load(feat_file, mmap_mode="r")
    mask = np.load(mask_file, mmap_mode="r")
    if feature.shape != (len(names), 4, 384, 16, 16):
        raise RuntimeError(f"特征形状不正确: {feat_file}, {feature.shape}")
    if feature.dtype != np.float16:
        raise RuntimeError(f"特征应为 float16: {feat_file}")
    if mask.shape != (len(names), 1, IMAGE_SIZE, IMAGE_SIZE):
        raise RuntimeError(f"掩码形状不正确: {mask_file}, {mask.shape}")
    if mask.dtype != np.uint8:
        raise RuntimeError(f"掩码应为 uint8: {mask_file}")
    return feature, mask, names, meta


def verify_split_names(names, split):
    path = SPLITS_DIR / f"{split}.txt"
    if not path.is_file():
        raise FileNotFoundError(path)
    expected = [
        s.strip()
        for s in path.read_text(encoding="utf-8-sig").splitlines()
        if s.strip()
    ]
    if len(expected) != len(set(expected)):
        raise RuntimeError(f"划分文件包含重复文件名: {path}")
    if set(names) != set(expected):
        raise RuntimeError(f"缓存与 {path.name} 的文件名集合不一致")


def verify_flip_cache(original_masks, flipped_masks):
    # 分批核对每张图像的掩码，确保横向翻转版本和原图完全对应。
    n = len(original_masks)
    for start in range(0, n, 64):
        end = min(start + 64, n)
        original = np.asarray(original_masks[start:end])
        flipped = np.asarray(flipped_masks[start:end])
        if not np.array_equal(np.flip(original, axis=-1), flipped):
            raise RuntimeError(
                f"水平翻转掩码与原始掩码不一致，出错范围: {start}..{end-1}"
            )
    print(f"掩码对应关系检查通过: {n} 张，全部水平翻转一致")


def mixed_batch(orig_features, orig_masks, aug_features, aug_masks,
                ids, use_flip):
    """按相同缓存索引取出一个 Batch，逐张选择原图或水平翻转版本。"""
    feat = np.array(orig_features[ids], copy=True)
    mask = np.array(orig_masks[ids], copy=True)

    if np.any(use_flip):
        flip_ids = ids[use_flip]
        feat[use_flip] = np.asarray(aug_features[flip_ids])
        mask[use_flip] = np.asarray(aug_masks[flip_ids])

    # 和原始 train_baseline.py 一样，缓存是 FP16，训练时转成 FP32。
    x = torch.from_numpy(feat).to(
        device=base.device, dtype=torch.float32
    )
    y = torch.from_numpy(mask).to(
        device=base.device, dtype=torch.float32
    )
    return [x[:, j] for j in range(4)], y


@torch.no_grad()
def save_preview(model, val_features, val_masks, val_names):
    model.eval()
    ds = CASIA2Dataset(base.DATA, image_size=IMAGE_SIZE)
    lookup = {}
    for idx, (img_path, _mask_path) in enumerate(ds.samples):
        if img_path.name in lookup:
            raise RuntimeError(f"数据集中存在同名图片: {img_path.name}")
        lookup[img_path.name] = idx

    count = min(4, len(val_names))
    canvas = Image.new("RGB", (768, 280 * count), "white")
    draw = ImageDraw.Draw(canvas)
    for j in range(count):
        name = val_names[j]
        if name not in lookup:
            raise RuntimeError(f"找不到预览图片: {name}")
        image = ds[lookup[name]]["image"]
        features, target = base.load_batch(
            val_features, val_masks, np.array([j])
        )
        pred = (
            torch.sigmoid(model(features))[0, 0] >= THRESHOLD
        ).cpu()
        gt = (target[0, 0] >= 0.5).cpu()

        tp = int((pred & gt).sum().item())
        fp = int((pred & ~gt).sum().item())
        fn = int((~pred & gt).sum().item())
        f1 = 2 * tp / (2 * tp + fp + fn + 1e-8)

        y0 = j * 280
        draw.text((5, y0 + 5), f"Val {j + 1} | F1={f1:.3f}", fill="black")
        img = (
            image.permute(1, 2, 0).numpy() * 255
        ).clip(0, 255).astype(np.uint8)
        truth = gt.numpy().astype(np.uint8) * 255
        predicted = pred.numpy().astype(np.uint8) * 255
        canvas.paste(Image.fromarray(img), (0, y0 + 24))
        canvas.paste(Image.fromarray(truth).convert("RGB"), (256, y0 + 24))
        canvas.paste(Image.fromarray(predicted).convert("RGB"), (512, y0 + 24))

    canvas.save(PREVIEW_PATH)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    rng = np.random.default_rng(SEED)

    print("设备:", base.device)
    print("实验: Baseline + Horizontal Flip（仅训练集增强）")
    orig_feat, orig_mask, train_names, orig_meta = load_cache(
        ORIGINAL_CACHE, "train"
    )
    flip_feat, flip_mask, flip_names, flip_meta = load_cache(
        HFLIP_CACHE, "train"
    )
    val_feat, val_mask, val_names, _ = load_cache(
        ORIGINAL_CACHE, "val"
    )

    if len(train_names) != 4363 or len(val_names) != 382:
        raise RuntimeError(
            f"缓存不是完整数据: train={len(train_names)}, val={len(val_names)}"
        )
    verify_split_names(train_names, "train")
    verify_split_names(val_names, "val")
    if set(train_names) & set(val_names):
        raise RuntimeError("训练集和验证集文件名重合")
    if train_names != flip_names:
        raise RuntimeError(
            "翻转缓存 names 顺序不同，必须重新核对，不能直接按索引训练"
        )
    if flip_meta.get("transform") != "horizontal_flip_rgb_mask":
        raise RuntimeError("增强缓存的 transform 不是预期的水平翻转")

    # 同一 DINOv3 权重和同一数据集预处理代码，避免缓存来源不一致。
    if (
        "weights_size" in orig_meta
        and "weight_size" in flip_meta
        and orig_meta["weights_size"] != flip_meta["weight_size"]
    ):
        raise RuntimeError("原图缓存与翻转缓存使用的 DINOv3 权重不一致")
    if (
        "weights_mtime" in orig_meta
        and "weight_mtime_ns" in flip_meta
        and orig_meta["weights_mtime"] != flip_meta["weight_mtime_ns"]
    ):
        raise RuntimeError("DINOv3 权重修改过，请重新确认两套缓存")
    if (
        "dataset_code_mtime" in orig_meta
        and "dataset_code_mtime_ns" in flip_meta
        and orig_meta["dataset_code_mtime"] != flip_meta["dataset_code_mtime_ns"]
    ):
        raise RuntimeError("两套缓存的数据预处理代码版本不同")

    verify_flip_cache(orig_mask, flip_mask)
    print(
        f"训练图片: {len(train_names)} 张（原图/翻转二选一） | "
        f"验证: {len(val_names)} 张"
    )

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    model = base.SimpleDecoder().to(base.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    best_f1, best_epoch, stale = -1.0, 0, 0

    with LOG_PATH.open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.writer(fp)
        writer.writerow([
            "epoch", "train_loss", "val_loss",
            "val_micro_f1", "val_micro_iou", "val_macro_f1",
            "pred_ratio", "gt_ratio", "flipped_count"
        ])
        for epoch in range(1, EPOCHS + 1):
            model.train()
            order = rng.permutation(len(train_names))
            # 每张原始训练图片在每轮恰好出现一次，只选择视图。
            use_flip = rng.random(len(order)) < HFLIP_PROBABILITY
            total_loss = 0.0

            for start in range(0, len(order), BATCH_SIZE):
                ids = order[start:start + BATCH_SIZE]
                flags = use_flip[start:start + BATCH_SIZE]
                features, target = mixed_batch(
                    orig_feat, orig_mask, flip_feat, flip_mask, ids, flags
                )
                optimizer.zero_grad(set_to_none=True)
                logits = model(features)
                loss = base.segmentation_loss(logits, target)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(ids)

            train_loss = total_loss / len(train_names)
            stats = base.evaluate(model, val_feat, val_mask)
            flipped_count = int(use_flip.sum())
            writer.writerow([
                epoch, train_loss, stats["loss"],
                stats["micro_f1"], stats["micro_iou"], stats["macro_f1"],
                stats["pred_ratio"], stats["gt_ratio"], flipped_count
            ])
            fp.flush()
            print(
                f"Epoch {epoch:03d} | TrainLoss={train_loss:.4f} | "
                f"ValLoss={stats['loss']:.4f} | ValF1={stats['micro_f1']:.4f} | "
                f"ValIoU={stats['micro_iou']:.4f} | "
                f"MacroF1={stats['macro_f1']:.4f} | "
                f"PredPos={stats['pred_ratio']:.2%} | "
                f"Flip={flipped_count}/{len(train_names)}",
                flush=True
            )

            if stats["micro_f1"] > best_f1 + 1e-5:
                best_f1, best_epoch, stale = stats["micro_f1"], epoch, 0
                torch.save({
                    "decoder": model.state_dict(),
                    "epoch": epoch,
                    "val_micro_f1": best_f1,
                    "val_micro_iou": stats["micro_iou"],
                    "train_count": len(train_names),
                    "val_count": len(val_names),
                    "image_size": IMAGE_SIZE,
                    "augmentation": "horizontal_flip",
                    "flip_probability": HFLIP_PROBABILITY,
                    "threshold": THRESHOLD,
                }, CKPT_PATH)
            else:
                stale += 1
                if stale >= PATIENCE:
                    print(
                        f"连续 {PATIENCE} 轮验证 F1 没有改善，提前停止",
                        flush=True
                    )
                    break

    saved = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["decoder"])
    save_preview(model, val_feat, val_mask, val_names)

    print("=" * 55)
    print("训练完成！最佳 Epoch:", best_epoch)
    print(f"最佳验证 Micro-F1: {best_f1:.4f}")
    print("模型:", CKPT_PATH)
    print("训练日志:", LOG_PATH)
    print("验证预测图:", PREVIEW_PATH)
    print("=" * 55)


if __name__ == "__main__":
    main()
