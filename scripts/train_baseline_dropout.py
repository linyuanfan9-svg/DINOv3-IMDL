
from pathlib import Path
import sys
import csv
import json
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.dataset import CASIA2Dataset


# ==================================================
# 1. 配置
# ==================================================
DATA = ROOT / "data" / "CASIA2"
TRAIN_SPLIT = ROOT / "data" / "splits" / "train.txt"
VAL_SPLIT = ROOT / "data" / "splits" / "val.txt"

REPO = ROOT / "third_party" / "dinov3"
WEIGHTS = ROOT / "weights" / (
    "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
)

CACHE_DIR = ROOT / "data" / "feature_cache"
CKPT_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"

IMAGE_SIZE = 256
SEED = 42

# 首次测试 512 张，正式全量训练改成 0
MAX_TRAIN = 0

# 0 表示使用全部验证图片
MAX_VAL = 0

BATCH_SIZE = 8
EPOCHS = 30
PATIENCE = 7
LR = 3e-4

for folder in (CACHE_DIR, CKPT_DIR, RESULT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("使用设备:", device)


# ==================================================
# 2. 解码器：保持原来的结构
# ==================================================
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

        # 只在训练阶段随机屏蔽10%的特征通道
        x = F.dropout2d(
            x,
            p=0.1,
            training=self.training
        )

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


# ==================================================
# 3. BCE + Dice Loss
# ==================================================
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


# ==================================================
# 4. 读取训练集与验证集
# ==================================================
def read_names(path):
    if not path.exists():
        raise FileNotFoundError(
            f"找不到数据划分文件: {path}"
        )

    names = [
        line.strip()
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    if len(names) != len(set(names)):
        raise RuntimeError(
            f"划分文件包含重复文件名: {path}"
        )

    return set(names)


def choose_indices(dataset):
    all_names = [
        img_path.name
        for img_path, _ in dataset.samples
    ]

    if len(all_names) != len(set(all_names)):
        raise RuntimeError(
            "数据集中存在同名图片，"
            "需要先修正按文件名匹配的逻辑"
        )

    train_names = read_names(TRAIN_SPLIT)
    val_names = read_names(VAL_SPLIT)

    if train_names & val_names:
        raise RuntimeError(
            "训练集和验证集存在相同文件名"
        )

    missing = (
        train_names | val_names
    ) - set(all_names)

    if missing:
        raise RuntimeError(
            f"找不到这些图片，例如: "
            f"{sorted(missing)[:3]}"
        )

    train_ids = [
        i for i, name in enumerate(all_names)
        if name in train_names
    ]

    val_ids = [
        i for i, name in enumerate(all_names)
        if name in val_names
    ]

    rng = random.Random(SEED)
    rng.shuffle(train_ids)
    rng.shuffle(val_ids)

    if MAX_TRAIN > 0:
        train_ids = train_ids[:MAX_TRAIN]

    if MAX_VAL > 0:
        val_ids = val_ids[:MAX_VAL]

    if not train_ids or not val_ids:
        raise RuntimeError(
            "训练集或验证集为空"
        )

    print(
        f"本次训练: {len(train_ids)} 张 | "
        f"验证: {len(val_ids)} 张"
    )

    return train_ids, val_ids


# ==================================================
# 5. 特征缓存
# ==================================================
def cache_paths(split):
    return (
        CACHE_DIR / f"{split}_features.npy",
        CACHE_DIR / f"{split}_masks.npy",
        CACHE_DIR / f"{split}_meta.json"
    )


def make_signature(dataset, indices):
    weight_stat = WEIGHTS.stat()
    dataset_code = (
        ROOT / "datasets" / "dataset.py"
    )

    return {
        "cache_version": 1,
        "image_size": IMAGE_SIZE,
        "names": [
            dataset.samples[i][0].name
            for i in indices
        ],
        "weights_path": str(WEIGHTS),
        "weights_size": weight_stat.st_size,
        "weights_mtime": weight_stat.st_mtime_ns,
        "dataset_code_mtime":
            dataset_code.stat().st_mtime_ns
    }


def is_cached(split, signature):
    fpath, mpath, jpath = cache_paths(split)

    if not all(
        p.exists()
        for p in (fpath, mpath, jpath)
    ):
        return False

    try:
        saved = json.loads(
            jpath.read_text(encoding="utf-8")
        )
        return saved == signature

    except (ValueError, OSError):
        return False


def extract_cache(
    dataset, indices, split, backbone
):
    signature = make_signature(
        dataset, indices
    )

    if is_cached(split, signature):
        print(f"复用已有 {split} 特征缓存")
        return

    fpath, mpath, jpath = cache_paths(split)

    # 完成所有特征后才写入元数据
    jpath.unlink(missing_ok=True)

    features_np = np.lib.format.open_memmap(
        fpath,
        mode="w+",
        dtype=np.float16,
        shape=(
            len(indices), 4, 384, 16, 16
        )
    )

    masks_np = np.lib.format.open_memmap(
        mpath,
        mode="w+",
        dtype=np.uint8,
        shape=(
            len(indices), 1, 256, 256
        )
    )

    mean = torch.tensor(
        [0.485, 0.456, 0.406],
        device=device
    ).view(1, 3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225],
        device=device
    ).view(1, 3, 1, 1)

    print(f"正在生成 {split} 特征缓存...")

    with torch.inference_mode():
        for position, dataset_id in enumerate(indices):
            sample = dataset[dataset_id]

            image = sample["image"]
            mask = sample["mask"]

            if (
                tuple(image.shape) != (3, 256, 256)
                or tuple(mask.shape) != (1, 256, 256)
            ):
                raise RuntimeError(
                    f"图像或掩码尺寸异常: "
                    f"{sample['name']}"
                )

            x = (
                image.unsqueeze(0).to(device) - mean
            ) / std

            layers = (
                backbone.get_intermediate_layers(
                    x,
                    n=[2, 5, 8, 11],
                    reshape=True,
                    norm=True
                )
            )

            feat = torch.stack(
                [layer[0] for layer in layers],
                dim=0
            )

            if (
                tuple(feat.shape) != (4, 384, 16, 16)
                or not torch.isfinite(feat).all().item()
            ):
                raise RuntimeError(
                    f"特征异常: {sample['name']}"
                )

            features_np[position] = (
                feat.to(dtype=torch.float16)
                .cpu()
                .numpy()
            )

            masks_np[position] = (
                (mask.numpy() >= 0.5)
                .astype(np.uint8)
            )

            if (
                (position + 1) % 100 == 0
                or position + 1 == len(indices)
            ):
                print(
                    f"{split}: "
                    f"{position + 1}/{len(indices)}"
                )

    features_np.flush()
    masks_np.flush()

    del features_np, masks_np

    jpath.write_text(
        json.dumps(
            signature,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print(f"{split} 特征缓存完成")


# ==================================================
# 6. 从硬盘读取一个 Batch
# ==================================================
def load_batch(feat_np, mask_np, ids):
    # 缓存用 FP16，训练时恢复 FP32
    x = torch.from_numpy(
        np.array(feat_np[ids], copy=True)
    ).to(
        device=device,
        dtype=torch.float32
    )

    y = torch.from_numpy(
        np.array(mask_np[ids], copy=True)
    ).to(
        device=device,
        dtype=torch.float32
    )

    features = [
        x[:, k] for k in range(4)
    ]

    return features, y


# ==================================================
# 7. 验证集评价
# ==================================================
@torch.no_grad()
def evaluate(
    decoder, features_np, masks_np
):
    decoder.eval()

    tp = fp = fn = 0
    total_loss = 0.0
    macro_sum = 0.0
    predicted_count = 0
    target_count = 0

    n = len(features_np)

    for start in range(0, n, BATCH_SIZE):
        ids = np.arange(
            start,
            min(start + BATCH_SIZE, n)
        )

        features, target = load_batch(
            features_np, masks_np, ids
        )

        logits = decoder(features)

        loss = segmentation_loss(
            logits, target
        )

        total_loss += loss.item() * len(ids)

        pred = torch.sigmoid(logits) >= 0.5
        gt = target >= 0.5

        tp_i = (
            (pred & gt)
            .sum(dim=(1, 2, 3))
            .cpu().numpy()
        )
        fp_i = (
            (pred & ~gt)
            .sum(dim=(1, 2, 3))
            .cpu().numpy()
        )
        fn_i = (
            (~pred & gt)
            .sum(dim=(1, 2, 3))
            .cpu().numpy()
        )

        tp += int(tp_i.sum())
        fp += int(fp_i.sum())
        fn += int(fn_i.sum())

        denominators = 2 * tp_i + fp_i + fn_i

        image_f1 = np.divide(
            2 * tp_i,
            denominators,
            out=np.ones_like(
                denominators,
                dtype=np.float64
            ),
            where=denominators > 0
        )

        macro_sum += float(image_f1.sum())
        predicted_count += int(pred.sum().item())
        target_count += int(gt.sum().item())

    total_pixels = n * 256 * 256

    return {
        "loss": total_loss / n,
        "micro_f1": (
            2 * tp / (2 * tp + fp + fn + 1e-8)
        ),
        "micro_iou": (
            tp / (tp + fp + fn + 1e-8)
        ),
        "macro_f1": macro_sum / n,
        "pred_ratio": (
            predicted_count / total_pixels
        ),
        "gt_ratio": (
            target_count / total_pixels
        )
    }


# ==================================================
# 8. 保存验证集预测图片
# ==================================================
@torch.no_grad()
def save_preview(
    decoder, dataset,
    val_ids, feat_np, mask_np
):
    decoder.eval()

    canvas = Image.new(
        "RGB", (768, 280 * 4), "white"
    )
    draw = ImageDraw.Draw(canvas)

    for j in range(min(4, len(val_ids))):
        features, target = load_batch(
            feat_np, mask_np, np.array([j])
        )

        logits = decoder(features)

        pred = (
            torch.sigmoid(logits)[0, 0] >= 0.5
        )
        gt = target[0, 0] >= 0.5

        tp = (pred & gt).sum().item()
        fp = (pred & ~gt).sum().item()
        fn = (~pred & gt).sum().item()

        f1 = 2 * tp / (
            2 * tp + fp + fn + 1e-8
        )

        image = dataset[val_ids[j]]["image"]

        image_np = (
            image.permute(1, 2, 0).numpy() * 255
        ).clip(0, 255).astype(np.uint8)

        gt_np = (
            gt.cpu().numpy().astype(np.uint8) * 255
        )
        pred_np = (
            pred.cpu().numpy().astype(np.uint8) * 255
        )

        y = j * 280

        draw.text(
            (5, y + 4),
            f"Val {j+1} | F1={f1:.3f}",
            fill="black"
        )

        canvas.paste(
            Image.fromarray(image_np),
            (0, y + 24)
        )
        canvas.paste(
            Image.fromarray(gt_np).convert("RGB"),
            (256, y + 24)
        )
        canvas.paste(
            Image.fromarray(pred_np).convert("RGB"),
            (512, y + 24)
        )

    output = (
        RESULT_DIR / "baseline_dropout_val_preview.png"
    )

    canvas.save(output)

    print("验证集预测图保存至:", output)


# ==================================================
# 9. 正式训练
# ==================================================
def main():
    if (
        not WEIGHTS.is_file()
        or not (REPO / "hubconf.py").is_file()
    ):
        raise FileNotFoundError(
            "缺少 DINOv3 源码或预训练权重"
        )

    dataset = CASIA2Dataset(
        DATA,
        image_size=IMAGE_SIZE
    )

    train_ids, val_ids = choose_indices(
        dataset
    )

    train_sig = make_signature(
        dataset, train_ids
    )
    val_sig = make_signature(
        dataset, val_ids
    )

    # 只在缓存不完整时加载 DINOv3
    if not (
        is_cached("train", train_sig)
        and is_cached("val", val_sig)
    ):
        print("正在加载冻结的 DINOv3...")

        backbone = torch.hub.load(
            str(REPO),
            "dinov3_vits16",
            source="local",
            weights=str(WEIGHTS)
        ).to(device).eval()

        backbone.requires_grad_(False)

        extract_cache(
            dataset, train_ids,
            "train", backbone
        )
        extract_cache(
            dataset, val_ids,
            "val", backbone
        )

        del backbone

        if device.type == "cuda":
            torch.cuda.empty_cache()

    train_feat = np.load(
        cache_paths("train")[0],
        mmap_mode="r"
    )
    train_mask = np.load(
        cache_paths("train")[1],
        mmap_mode="r"
    )
    val_feat = np.load(
        cache_paths("val")[0],
        mmap_mode="r"
    )
    val_mask = np.load(
        cache_paths("val")[1],
        mmap_mode="r"
    )

    decoder = SimpleDecoder().to(device)

    optimizer = torch.optim.AdamW(
        decoder.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    best_score = -1.0
    best_epoch = 0
    stale = 0

    rng = np.random.default_rng(SEED)

    model_path = (
        CKPT_DIR / "baseline_dropout_best.pth"
    )
    log_path = (
        RESULT_DIR / "baseline_dropout_log.csv"
    )

    print("=" * 55)
    print("开始正式训练 DINOv3 分割基线")
    print("=" * 55)

    with log_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:

        writer = csv.writer(handle)

        writer.writerow([
            "epoch",
            "train_loss",
            "val_loss",
            "val_micro_f1",
            "val_micro_iou",
            "val_macro_f1",
            "pred_ratio",
            "gt_ratio"
        ])

        for epoch in range(1, EPOCHS + 1):
            decoder.train()

            order = rng.permutation(
                len(train_feat)
            )

            total_loss = 0.0

            for start in range(
                0, len(order), BATCH_SIZE
            ):
                ids = order[
                    start:start + BATCH_SIZE
                ]

                features, target = load_batch(
                    train_feat, train_mask, ids
                )

                optimizer.zero_grad(
                    set_to_none=True
                )

                logits = decoder(features)

                loss = segmentation_loss(
                    logits, target
                )

                loss.backward()
                optimizer.step()

                total_loss += (
                    loss.item() * len(ids)
                )

            train_loss = (
                total_loss / len(train_feat)
            )

            metrics = evaluate(
                decoder, val_feat, val_mask
            )

            writer.writerow([
                epoch,
                train_loss,
                metrics["loss"],
                metrics["micro_f1"],
                metrics["micro_iou"],
                metrics["macro_f1"],
                metrics["pred_ratio"],
                metrics["gt_ratio"]
            ])

            handle.flush()

            print(
                f"Epoch {epoch:03d} | "
                f"TrainLoss={train_loss:.4f} | "
                f"ValLoss={metrics['loss']:.4f} | "
                f"ValF1={metrics['micro_f1']:.4f} | "
                f"ValIoU={metrics['micro_iou']:.4f} | "
                f"MacroF1={metrics['macro_f1']:.4f} | "
                f"PredPos={metrics['pred_ratio']:.2%}"
            )

            # 根据验证集 F1 保存最佳模型
            if (
                metrics["micro_f1"]
                > best_score + 1e-5
            ):
                best_score = metrics["micro_f1"]
                best_epoch = epoch
                stale = 0

                torch.save({
                    "decoder": decoder.state_dict(),
                    "epoch": epoch,
                    "val_micro_f1": best_score,
                    "val_micro_iou":
                        metrics["micro_iou"],
                    "train_count": len(train_ids),
                    "val_count": len(val_ids),
                    "image_size": IMAGE_SIZE
                }, model_path)

            else:
                stale += 1

                if stale >= PATIENCE:
                    print(
                        f"连续 {PATIENCE} 轮"
                        "验证 F1 无改善，提前停止"
                    )
                    break

    # 加载验证集上表现最好的模型
    saved = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    decoder.load_state_dict(
        saved["decoder"]
    )

    save_preview(
        decoder,
        dataset,
        val_ids,
        val_feat,
        val_mask
    )

    print("=" * 55)
    print("训练完成！")
    print("最佳 Epoch:", best_epoch)
    print(f"最佳验证 Micro-F1: {best_score:.4f}")
    print("模型保存至:", model_path)
    print("训练日志:", log_path)
    print("=" * 55)


if __name__ == "__main__":
    main()