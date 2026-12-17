# -*- coding: utf-8 -*-
r"""
第十一组：冻结 DINOv3 + 原始 SimpleDecoder + BCE/Focal Tversky。

唯一改动：训练损失从 BCE+Dice 改为 BCE+Focal Tversky。
复用已存在的 train/val 特征缓存，无须再次提取 DINOv3 特征。
只读 data/feature_cache、data/splits；完全不读取 test 数据。
所有新权重与日志均保存在 baseline_focal_tversky_v1 独立目录。

PowerShell:
  & "D:\Anaconda\envs\dinov3_imdl\python.exe" "scripts\train_baseline_focal_tversky.py" --mode smoke
  & "D:\Anaconda\envs\dinov3_imdl\python.exe" "scripts\train_baseline_focal_tversky.py" --mode train
  & "D:\Anaconda\envs\dinov3_imdl\python.exe" "scripts\train_baseline_focal_tversky.py" --mode evaluate

设计：alpha=0.3（FP权重），beta=0.7（FN权重），gamma=1.33。
Beta 较大是为了提高对漏检的惩罚，但可能增加 FP。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import train_baseline as base

SEED = 42
BATCH_SIZE = 8
MAX_EPOCHS = 30
PATIENCE = 7
LR = 3e-4
WEIGHT_DECAY = 1e-4
IMAGE_SIZE = 256
THRESHOLD = 0.5

# Focal Tversky 设置：alpha 控制 FP，beta 控制 FN。
ALPHA = 0.3
BETA = 0.7
GAMMA = 1.33
SMOOTH = 1.0

RUN_NAME = "baseline_focal_tversky_v1"
CACHE = ROOT / "data" / "feature_cache"
SPLITS = ROOT / "data" / "splits"
CKPT_DIR = ROOT / "checkpoints" / RUN_NAME
RESULT_DIR = ROOT / "results" / RUN_NAME
BEST_PATH = CKPT_DIR / "best_focal_tversky.pth"
LOG_PATH = RESULT_DIR / "training_log.csv"
AREA_PATH = RESULT_DIR / "best_by_area.csv"
SUMMARY_PATH = RESULT_DIR / "best_summary.json"
CONFIG_PATH = RESULT_DIR / "run_config.json"


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def open_cache(split):
    """校验缓存和 split.txt，仅访问 train/val，不允许 test。"""
    if split not in ("train", "val"):
        raise ValueError("仅允许访问 train 或 val，不允许读取 test")
    expected_n = 4363 if split == "train" else 382
    meta_path = CACHE / f"{split}_meta.json"
    feature_path = CACHE / f"{split}_features.npy"
    mask_path = CACHE / f"{split}_masks.npy"
    split_path = SPLITS / f"{split}.txt"
    for path in (meta_path, feature_path, mask_path, split_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    names = meta.get("names")
    expected_names = [
        line.strip()
        for line in split_path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if not isinstance(names, list) or len(names) != expected_n:
        raise RuntimeError(f"{split} 缓存样本数异常（应为 {expected_n}）")
    if (len(set(names)) != expected_n
            or len(expected_names) != expected_n
            or len(set(expected_names)) != expected_n
            or set(names) != set(expected_names)):
        raise RuntimeError(f"{split} 缓存图片名与 split.txt 不一致")
    if meta.get("image_size") != IMAGE_SIZE:
        raise RuntimeError(f"{split} 缓存图像尺寸不是 256")

    features = np.load(feature_path, mmap_mode="r")
    masks = np.load(mask_path, mmap_mode="r")
    if features.shape != (expected_n, 4, 384, 16, 16):
        raise RuntimeError(f"{split} 特征形状不正确：{features.shape}")
    if features.dtype != np.float16:
        raise RuntimeError(f"{split} 特征必须为 float16：{features.dtype}")
    if masks.shape != (expected_n, 1, 256, 256):
        raise RuntimeError(f"{split} 掩码形状不正确：{masks.shape}")
    if masks.dtype != np.uint8:
        raise RuntimeError(f"{split} 掩码必须为 uint8：{masks.dtype}")
    return features, masks, names


def focal_tversky_loss(logits, targets):
    """对每张图片单独计算 Tversky，避免大面积样本压倒小面积样本。"""
    if logits.shape != targets.shape:
        raise RuntimeError(
            f"预测尺寸与 GT 不匹配：{tuple(logits.shape)} vs "
            f"{tuple(targets.shape)}"
        )
    targets = targets.float()
    probs = torch.sigmoid(logits.float())
    dims = (1, 2, 3)

    tp = (probs * targets).sum(dim=dims)
    fp = (probs * (1.0 - targets)).sum(dim=dims)
    fn = ((1.0 - probs) * targets).sum(dim=dims)

    tversky = (tp + SMOOTH) / (
        tp + ALPHA * fp + BETA * fn + SMOOTH
    )
    return (1.0 - tversky).clamp(min=0.0).pow(GAMMA).mean()


def segmentation_loss(logits, targets):
    """BCE + Focal Tversky，与原始 BCE+Dice 仅修改第二项。"""
    bce = F.binary_cross_entropy_with_logits(logits, targets.float())
    return bce + focal_tversky_loss(logits, targets)


def smoke_test(train_features, train_masks, val_features, val_masks):
    model = base.SimpleDecoder().to(base.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    ids = np.arange(min(8, len(train_features)))
    features, targets = base.load_batch(train_features, train_masks, ids)
    before = [p.detach().clone() for p in model.parameters()]

    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(features)
    loss = segmentation_loss(logits, targets)
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    ft = focal_tversky_loss(logits, targets)
    if not torch.isfinite(loss):
        raise RuntimeError("SMOKE loss 出现 NaN/Inf")
    loss.backward()
    nonzero_grad = sum(
        p.grad is not None and bool(torch.any(p.grad != 0))
        for p in model.parameters()
    )
    if nonzero_grad == 0:
        raise RuntimeError("SMOKE 失败：Decoder 未收到非零梯度")
    optimizer.step()

    changed = any(
        not torch.equal(p.detach(), old)
        for p, old in zip(model.parameters(), before)
    )
    if not changed:
        raise RuntimeError("SMOKE 失败：Decoder 参数未更新")
    print(
        f"SMOKE 通过 | batch={len(ids)} | "
        f"BCE={bce.item():.5f} | "
        f"FocalTversky={ft.item():.5f} | "
        f"TotalLoss={loss.item():.5f} | "
        f"非零梯度参数张量={nonzero_grad}"
    )
    print("仅运行单次更新，没有保存或覆盖任何文件。")


def get_area_label(ratio):
    if ratio < 0.01:
        return "<1%"
    if ratio < 0.05:
        return "1%-5%"
    if ratio < 0.20:
        return "5%-20%"
    return ">=20%"


@torch.inference_mode()
def evaluate_diagnostics(model, val_features, val_masks, val_names):
    """只对已选出的最佳模型做一次按面积分组诊断。"""
    model.eval()
    stats = {
        label: {
            "count": 0, "tp": 0, "fp": 0, "fn": 0,
            "macro_f1_sum": 0.0, "empty_pred": 0,
            "recall_lt_10pct": 0, "false_positive_pixels": 0,
        }
        for label in ("<1%", "1%-5%", "5%-20%", ">=20%")
    }
    sample_rows = []
    for start in range(0, len(val_names), BATCH_SIZE):
        ids = np.arange(start, min(start + BATCH_SIZE, len(val_names)))
        features, target = base.load_batch(val_features, val_masks, ids)
        probs = torch.sigmoid(model(features))
        pred = probs >= THRESHOLD
        gt = target >= 0.5
        tp_i = (pred & gt).sum(dim=(1, 2, 3)).cpu().numpy()
        fp_i = (pred & ~gt).sum(dim=(1, 2, 3)).cpu().numpy()
        fn_i = (~pred & gt).sum(dim=(1, 2, 3)).cpu().numpy()
        for j, index in enumerate(ids):
            tp, fp, fn = int(tp_i[j]), int(fp_i[j]), int(fn_i[j])
            gt_pixels = tp + fn
            pred_pixels = tp + fp
            group = get_area_label(gt_pixels / float(IMAGE_SIZE**2))
            one = stats[group]
            one["count"] += 1
            one["tp"] += tp
            one["fp"] += fp
            one["fn"] += fn
            one["false_positive_pixels"] += fp
            f1 = 2*tp/(2*tp + fp + fn) if (2*tp + fp + fn) else 1.0
            recall = tp/gt_pixels if gt_pixels else 0.0
            one["macro_f1_sum"] += f1
            if pred_pixels == 0:
                one["empty_pred"] += 1
            # This includes empty predictions, unlike a mutually exclusive
            # error category. Print this as a separate, overlapping metric.
            if recall < 0.10:
                one["recall_lt_10pct"] += 1
            sample_rows.append({
                "image": val_names[index], "area_group": group,
                "gt_pixels": gt_pixels, "pred_pixels": pred_pixels,
                "precision": tp/pred_pixels if pred_pixels else 0.,
                "recall": recall, "f1": f1,
            })
    report = []
    for label, g in stats.items():
        tp, fp, fn = g["tp"], g["fp"], g["fn"]
        report.append({
            "area_group": label,
            "count": g["count"],
            "micro_f1": 2*tp/(2*tp+fp+fn+1e-8),
            "micro_iou": tp/(tp+fp+fn+1e-8),
            "micro_precision": tp/(tp+fp+1e-8),
            "micro_recall": tp/(tp+fn+1e-8),
            "macro_f1": g["macro_f1_sum"]/g["count"] if g["count"] else 0.0,
            "empty_pred_count": g["empty_pred"],
            "recall_lt_10pct_count": g["recall_lt_10pct"],
        })
    total_tp = sum(g["tp"] for g in stats.values())
    total_fp = sum(g["fp"] for g in stats.values())
    total_fn = sum(g["fn"] for g in stats.values())
    overall = {
        "micro_f1": 2*total_tp/(2*total_tp+total_fp+total_fn+1e-8),
        "micro_precision": total_tp/(total_tp+total_fp+1e-8),
        "micro_recall": total_tp/(total_tp+total_fn+1e-8),
        "count": len(val_names),
    }
    return overall, report


def save_best_diagnostics(model, val_features, val_masks, val_names, ckpt):
    overall, areas = evaluate_diagnostics(
        model, val_features, val_masks, val_names
    )
    with AREA_PATH.open("w", newline="", encoding="utf-8-sig") as stream:
        fields = list(areas[0].keys())
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(areas)
    report = {
        "best_epoch": ckpt.get("epoch"),
        "best_val_f1": ckpt.get("val_micro_f1"),
        "eval": overall,
        "by_area": areas,
        "threshold": THRESHOLD,
        "comparisons_at_0.5": {
            "baseline": 0.4455,
            "hflip": 0.4489,
            "lora_frozen_decoder": 0.4492,
        },
    }
    SUMMARY_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("最终最佳权重的验证结果：")
    print(
        f"  Overall F1={overall['micro_f1']:.4f} | "
        f"Precision={overall['micro_precision']:.4f} | "
        f"Recall={overall['micro_recall']:.4f}"
    )
    for row in areas:
        print(
            f"  {row['area_group']:>6} | n={row['count']:3} | "
            f"F1={row['micro_f1']:.4f} | "
            f"Precision={row['micro_precision']:.4f} | "
            f"Recall={row['micro_recall']:.4f} | "
            f"EmptyPred={row['empty_pred_count']:3} | "
            f"Recall<10%={row['recall_lt_10pct_count']:3}"
        )
    print("面积分组结果:", AREA_PATH)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "train", "evaluate"),
                        default="smoke")
    args = parser.parse_args()
    seed_everything()
    print("设备:", base.device)
    if base.device.type != "cuda":
        raise RuntimeError(
            "请使用已验证的 CUDA 环境："
            r"D:\Anaconda\envs\dinov3_imdl\python.exe"
        )
    print("实验：Frozen DINOv3 + SimpleDecoder + BCE/Focal Tversky")
    print("损失函数参数：alpha=0.3, beta=0.7, gamma=1.33")
    train_features, train_masks, train_names = open_cache("train")
    val_features, val_masks, val_names = open_cache("val")
    if set(train_names) & set(val_names):
        raise RuntimeError("Train/Val 图片名发生重叠")
    print(
        f"Train={len(train_names)} | Val={len(val_names)} | "
        "仅使用原始完整图片的现有特征缓存"
    )

    if args.mode == "smoke":
        smoke_test(train_features, train_masks, val_features, val_masks)
        return

    if args.mode == "evaluate":
        if not BEST_PATH.is_file():
            raise FileNotFoundError(
                f"未找到训练完成的最佳权重：{BEST_PATH}"
            )
        model = base.SimpleDecoder().to(base.device)
        checkpoint = torch.load(BEST_PATH, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["decoder"], strict=True)
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        save_best_diagnostics(
            model, val_features, val_masks, val_names, checkpoint
        )
        return

    # 防止历史结果被覆盖（包括之前意外中断的残留文件）。
    existing = [
        p for p in (BEST_PATH, LOG_PATH, CONFIG_PATH, SUMMARY_PATH, AREA_PATH)
        if p.exists()
    ]
    if existing:
        raise FileExistsError(
            "独立实验目录已有结果，不执行覆盖。"
            "请先检查既有日志/权重；如确需新一轮实验，请修改 RUN_NAME。\n"
            + "\n".join(str(p) for p in existing)
        )

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    config = {
        "name": RUN_NAME,
        "seed": SEED,
        "train_count": len(train_names),
        "val_count": len(val_names),
        "train_split_sha256": sha256_file(SPLITS/"train.txt"),
        "val_split_sha256": sha256_file(SPLITS/"val.txt"),
        "train_cache_meta_sha256": sha256_file(CACHE/"train_meta.json"),
        "val_cache_meta_sha256": sha256_file(CACHE/"val_meta.json"),
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "loss": "BCE + Focal Tversky",
        "alpha_fp": ALPHA,
        "beta_fn": BETA,
        "gamma": GAMMA,
        "smooth": SMOOTH,
        "threshold": THRESHOLD,
        "decoder_init": "random, same as original baseline",
        "test_set_used": False,
        "known_limitations": "Cross-split same-source candidates unverified",
    }
    CONFIG_PATH.write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    model = base.SimpleDecoder().to(base.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    rng = np.random.default_rng(SEED)
    best_f1 = -1.0
    best_epoch = 0
    stale = 0

    with LOG_PATH.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "epoch", "train_loss", "val_loss_original_bce_dice",
            "val_micro_f1", "val_micro_iou", "val_macro_f1",
            "val_pred_ratio", "val_gt_ratio"
        ])
        for epoch in range(1, MAX_EPOCHS+1):
            model.train()
            order = rng.permutation(len(train_names))
            train_loss_total = 0.0
            for start in range(0, len(order), BATCH_SIZE):
                ids = order[start:start+BATCH_SIZE]
                features, targets = base.load_batch(
                    train_features, train_masks, ids
                )
                optimizer.zero_grad(set_to_none=True)
                logits = model(features)
                loss = segmentation_loss(logits, targets)
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Epoch={epoch}, batch={start//BATCH_SIZE}: "
                        "train loss 为 NaN/Inf"
                    )
                loss.backward()
                optimizer.step()
                train_loss_total += float(loss.item()) * len(ids)

            train_loss = train_loss_total / len(train_names)
            # 原始 base.evaluate 使用固定阈值 0.5。
            # ValLoss 与旧实验保持 BCE+Dice 以便横向对比。
            score = base.evaluate(model, val_features, val_masks)
            val_f1 = score["micro_f1"]
            writer.writerow([
                epoch, train_loss, score["loss"], val_f1,
                score["micro_iou"], score["macro_f1"],
                score["pred_ratio"], score["gt_ratio"]
            ])
            stream.flush()
            print(
                f"Epoch {epoch:03d} | TrainLoss={train_loss:.4f} | "
                f"ValF1={val_f1:.4f} | ValIoU={score['micro_iou']:.4f} | "
                f"ValLoss(BCE+Dice)={score['loss']:.4f} | "
                f"PredPos={score['pred_ratio']:.2%}",
                flush=True
            )

            if val_f1 > best_f1 + 1e-5:
                best_f1, best_epoch, stale = val_f1, epoch, 0
                torch.save({
                    "decoder": model.state_dict(),
                    "epoch": epoch,
                    "val_micro_f1": best_f1,
                    "val_micro_iou": score["micro_iou"],
                    "loss_name": "BCE+FocalTversky",
                    "config": config,
                }, BEST_PATH)
            else:
                stale += 1
                if stale >= PATIENCE:
                    print(
                        f"验证 Micro-F1 连续 {PATIENCE} 轮未改善，提前停止。"
                    )
                    break

    checkpoint = torch.load(BEST_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["decoder"], strict=True)
    save_best_diagnostics(
        model, val_features, val_masks, val_names, checkpoint
    )
    print(
        f"\n训练完成，最佳 Epoch={best_epoch}，"
        f"最佳验证 Micro-F1@0.5={best_f1:.4f}"
    )
    print("新模型权重:", BEST_PATH)
    print("训练日志:", LOG_PATH)
    print("旧实验结果未被覆盖，测试集未被使用。")


if __name__ == "__main__":
    main()
