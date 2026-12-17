# -*- coding: utf-8 -*-
r"""
第十二组实验：Frozen DINOv3 + 特征通道 Dropout（单变量正则化实验）

仅对 TRAIN 特征做 p=0.10 的 channel dropout；VAL/推理特征完全不变。
SimpleDecoder、BCE+Dice、优化器、划分、验证逻辑与 Baseline 保持一致。
只读取已有 train/val 特征缓存；不读取 test，不重新提取 DINOv3。
独立输出，不覆盖此前的模型或日志。

运行（PowerShell 项目根目录）：
& "D:\Anaconda\envs\dinov3_imdl\python.exe" "scripts\train_feature_dropout_v1.py" --mode smoke
& "D:\Anaconda\envs\dinov3_imdl\python.exe" "scripts\train_feature_dropout_v1.py" --mode train
& "D:\Anaconda\envs\dinov3_imdl\python.exe" "scripts\train_feature_dropout_v1.py" --mode evaluate
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import train_baseline as base
import diagnose_pipeline_domain as diag

SEED = 42
BATCH_SIZE = 8
MAX_EPOCHS = 30
PATIENCE = 7
LR = 3e-4
WEIGHT_DECAY = 1e-4
DROPOUT_P = 0.10
THRESHOLD = 0.5

NAME = "feature_channel_dropout_v1"
CKPT_DIR = ROOT / "checkpoints" / NAME
RESULT_DIR = ROOT / "results" / NAME
BEST = CKPT_DIR / "best.pth"
LOG = RESULT_DIR / "training_log.csv"
CONFIG = RESULT_DIR / "run_config.json"
SUMMARY = RESULT_DIR / "best_summary.json"
BY_AREA = RESULT_DIR / "best_by_area.csv"
BASELINE_CHECKPOINT = ROOT / "checkpoints" / "baseline_best.pth"
SPLITS = ROOT / "data" / "splits"
CACHE = ROOT / "data" / "feature_cache"


def seed_everything():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def regularize_features(features):
    """训练时只随机失活 DINOv3 通道，不改变空间位置或掩码。"""
    return [F.dropout2d(x, p=DROPOUT_P, training=True) for x in features]


@torch.inference_mode()
def group_evaluation(model, features, masks, names):
    """验证集按真实篡改面积评价，同时独立报告 S 文件名类别。"""
    model.eval()
    groups = defaultdict(lambda: {
        "n": 0, "tp": 0, "fp": 0, "fn": 0,
        "empty_pred": 0, "low_recall": 0,
    })
    for start in range(0, len(names), BATCH_SIZE):
        ids = np.arange(start, min(start+BATCH_SIZE, len(names)))
        x, y = base.load_batch(features, masks, ids)
        prediction = torch.sigmoid(model(x)) >= THRESHOLD
        ground_truth = y >= 0.5
        tp_arr = (prediction & ground_truth).sum(dim=(1,2,3)).cpu().numpy()
        fp_arr = (prediction & ~ground_truth).sum(dim=(1,2,3)).cpu().numpy()
        fn_arr = (~prediction & ground_truth).sum(dim=(1,2,3)).cpu().numpy()
        for j, index in enumerate(ids):
            tp = int(tp_arr[j])
            fp = int(fp_arr[j])
            fn = int(fn_arr[j])
            area = (tp + fn) / (256.0*256.0)
            area_label = diag.get_area_label(area)
            _, kind, _ = diag.name_fields(names[index])
            for key in (("all", area_label), (kind, area_label), ("overall", "all")):
                grp = groups[key]
                grp["n"] += 1
                grp["tp"] += tp
                grp["fp"] += fp
                grp["fn"] += fn
                grp["empty_pred"] += int(tp + fp == 0)
                grp["low_recall"] += int(
                    tp / (tp + fn) < .10 if (tp+fn) else False
                )
    rows = []
    order = {"<1%": 0, "1%-5%": 1, "5%-20%": 2, ">=20%": 3}
    for (kind, area), g in sorted(
        groups.items(),
        key=lambda kv: (kv[0][0], order.get(kv[0][1], 10)),
    ):
        tp, fp, fn = g["tp"], g["fp"], g["fn"]
        den = 2*tp + fp + fn
        rows.append({
            "filename_type": kind, "area_group": area, "n": g["n"],
            "micro_f1": 2*tp / den if den else 1.0,
            "micro_precision": tp / (tp+fp) if tp+fp else 0.0,
            "micro_recall": tp / (tp+fn) if tp+fn else 0.0,
            "empty_pred": g["empty_pred"],
            "recall_lt10pct": g["low_recall"],
        })
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_evaluation(model, train_f, train_m, val_f, val_m, val_names, checkpoint):
    model.eval()
    train = base.evaluate(model, train_f, train_m)
    val = base.evaluate(model, val_f, val_m)
    grouped = group_evaluation(model, val_f, val_m, val_names)
    report = {
        "experiment": NAME,
        "best_epoch": checkpoint.get("epoch"),
        "threshold": THRESHOLD,
        "train": train,
        "val": val,
        "train_val_micro_f1_gap": train["micro_f1"] - val["micro_f1"],
        "baseline_val_micro_f1": .4455,
        "hflip_val_micro_f1": .4489,
        "lora_val_micro_f1": .4492,
        "baseline_train_micro_f1": .8541,
        "by_area": grouped,
        "test_set_used": False,
    }
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_csv(BY_AREA, grouped)
    print(
        "\n最佳模型：Train F1={:.4f} | Val F1={:.4f} | gap={:.4f}".format(
            train["micro_f1"], val["micro_f1"],
            train["micro_f1"]-val["micro_f1"]
        )
    )
    overall = next(
        r for r in grouped if r["filename_type"] == "overall"
    )
    print("Val Precision={:.4f} Recall={:.4f}".format(
        overall["micro_precision"], overall["micro_recall"]
    ))
    for g in grouped:
        if g["filename_type"] in ("all","S"):
            print(
                " {:>3s} / {:>6s} | n={:3d} | F1={:.4f} | "
                "Recall={:.4f} | LowRecall={:3d}".format(
                    g["filename_type"], g["area_group"],
                    g["n"], g["micro_f1"], g["micro_recall"],
                    g["recall_lt10pct"],
                )
            )
    print("结果：", RESULT_DIR)


def smoke(train_f, train_m):
    model = base.SimpleDecoder().to(base.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    ids = np.arange(BATCH_SIZE)
    x, y = base.load_batch(train_f, train_m, ids)
    x_aug = regularize_features(x)
    dropped = [
        int(((v == 0).all(dim=(2,3))).sum().item())
        for v in x_aug
    ]
    model.train()
    optimizer.zero_grad(set_to_none=True)
    output = model(x_aug)
    loss = base.segmentation_loss(output, y)
    if output.shape != y.shape or not torch.isfinite(loss):
        raise RuntimeError("Smoke 失败：输出形状不符或损失出现 NaN/Inf")
    loss.backward()
    active = sum(
        p.grad is not None and bool(torch.any(p.grad != 0))
        for p in model.parameters()
    )
    if not active:
        raise RuntimeError("Smoke 失败：Decoder 参数没有非零梯度")
    optimizer.step()
    model.eval()
    with torch.inference_mode():
        logits = model(x)
        if logits.shape != y.shape or not torch.isfinite(logits).all():
            raise RuntimeError("Smoke 失败：验证阶段前向异常")
    print(
        f"SMOKE 通过 | loss={loss.item():.5f} | "
        f"nonzero_grad_tensors={active} | "
        f"zeroed_channels_by_layer={dropped}"
    )
    print("仅单批前向/反向测试；未写入权重或日志。")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",
                        choices=("smoke","train","evaluate"),
                        default="smoke")
    args = parser.parse_args()

    seed_everything()
    print("设备:", base.device, "| 实验:", NAME, "| channel-dropout:", DROPOUT_P)
    if base.device.type != "cuda":
        raise RuntimeError(
            r"请使用 D:\Anaconda\envs\dinov3_imdl\python.exe 的 CUDA 环境"
        )

    train_f, train_m, train_names = diag.read_cache("train")
    val_f, val_m, val_names = diag.read_cache("val")
    if set(train_names) & set(val_names):
        raise RuntimeError("Train/Val 文件名重叠")
    print(f"Train={len(train_names)} / Val={len(val_names)}；不读取 Test")

    if args.mode == "smoke":
        smoke(train_f, train_m)
        return

    if args.mode == "evaluate":
        if not BEST.is_file():
            raise FileNotFoundError(BEST)
        ckpt = torch.load(BEST, map_location="cpu", weights_only=True)
        model = base.SimpleDecoder().to(base.device)
        model.load_state_dict(ckpt["decoder"], strict=True)
        save_evaluation(model, train_f, train_m, val_f, val_m, val_names, ckpt)
        return

    # 完整训练在独立路径写文件；既有实验绝不覆盖。
    occupied = [
        x for x in (BEST, LOG, CONFIG, SUMMARY, BY_AREA) if x.exists()
    ]
    if occupied or CKPT_DIR.exists() or RESULT_DIR.exists():
        raise FileExistsError(
            "当前实验目录或输出已经存在；为避免覆盖历史记录，停止运行。\n"
            + "\n".join(str(x) for x in occupied)
        )
    if not BASELINE_CHECKPOINT.is_file():
        raise FileNotFoundError(BASELINE_CHECKPOINT)

    config = {
        "name": NAME, "seed": SEED, "train_count": len(train_names),
        "val_count": len(val_names),
        "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE, "lr": LR, "weight_decay": WEIGHT_DECAY,
        "change_vs_baseline": "DINOv3 feature-channel dropout, train only",
        "dropout_probability": DROPOUT_P,
        "model": "base.SimpleDecoder (unchanged)",
        "loss": "base.segmentation_loss (BCE+Dice)",
        "checkpoint_init": "random; same seed as existing baseline",
        "validation": "full cached image features, no dropout, threshold=0.5",
        "train_split_sha256": sha256(SPLITS/"train.txt"),
        "val_split_sha256": sha256(SPLITS/"val.txt"),
        "train_meta_sha256": sha256(CACHE/"train_meta.json"),
        "val_meta_sha256": sha256(CACHE/"val_meta.json"),
        "reference_checkpoint_sha256": sha256(BASELINE_CHECKPOINT),
        "test_used": False,
    }
    CKPT_DIR.mkdir(parents=True, exist_ok=False)
    RESULT_DIR.mkdir(parents=True, exist_ok=False)
    CONFIG.write_text(json.dumps(config, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    model = base.SimpleDecoder().to(base.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    rng = np.random.default_rng(SEED)
    best_f1, best_epoch, stale = -1.0, 0, 0

    with LOG.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch", "train_loss", "val_loss", "val_micro_f1",
            "val_micro_iou", "val_macro_f1",
            "val_pred_ratio", "val_gt_ratio",
        ])
        for epoch in range(1, MAX_EPOCHS+1):
            model.train()
            order = rng.permutation(len(train_names))
            loss_sum = 0.0
            for start in range(0, len(order), BATCH_SIZE):
                indices = order[start:start+BATCH_SIZE]
                x, y = base.load_batch(train_f, train_m, indices)
                x_aug = regularize_features(x)
                optimizer.zero_grad(set_to_none=True)
                logits = model(x_aug)
                loss = base.segmentation_loss(logits, y)
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Loss NaN/Inf: epoch {epoch} batch {start//BATCH_SIZE}"
                    )
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.item()) * len(indices)

            train_loss = loss_sum / len(train_names)
            model.eval()
            val = base.evaluate(model, val_f, val_m)
            val_f1 = val["micro_f1"]
            writer.writerow([
                epoch, train_loss, val["loss"], val_f1,
                val["micro_iou"], val["macro_f1"],
                val["pred_ratio"], val["gt_ratio"],
            ])
            f.flush()
            print(
                f"Epoch {epoch:03d} | TrainLoss={train_loss:.4f} | "
                f"ValLoss={val['loss']:.4f} | ValF1={val_f1:.4f} | "
                f"ValIoU={val['micro_iou']:.4f}",
                flush=True,
            )
            if val_f1 > best_f1 + 1e-5:
                best_f1, best_epoch, stale = val_f1, epoch, 0
                torch.save({
                    "decoder": model.state_dict(),
                    "epoch": epoch,
                    "val_micro_f1": val_f1,
                    "val_micro_iou": val["micro_iou"],
                    "experiment": NAME, "config": config,
                }, BEST)
            else:
                stale += 1
                if stale >= PATIENCE:
                    print(f"连续 {PATIENCE} 个 epoch 未改善，提前停止。")
                    break

    checkpoint = torch.load(BEST, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["decoder"], strict=True)
    save_evaluation(model, train_f, train_m, val_f, val_m, val_names, checkpoint)
    print(
        f"训练完成，最佳 Epoch={best_epoch}，"
        f"Val Micro-F1@0.5={best_f1:.4f}"
    )
    print("旧模型、划分、原始缓存和测试集均未修改。")


if __name__ == "__main__":
    main()
