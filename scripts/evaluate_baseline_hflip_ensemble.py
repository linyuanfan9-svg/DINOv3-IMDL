# -*- coding: utf-8 -*-
r"""
第十二组之后的低成本对照：Baseline + HFlip 概率平均融合。

只读取：
    data/feature_cache/val_features.npy
    data/feature_cache/val_masks.npy
    data/feature_cache/val_meta.json
    data/splits/val.txt
    checkpoints/baseline_best.pth
    checkpoints/baseline_hflip_best.pth

不会训练、不重新提取 DINOv3 特征、不读取 train/test 样本，
不修改任何原有权重/划分/缓存/日志。

PowerShell（项目根目录）：
& "D:\Anaconda\envs\dinov3_imdl\python.exe" "scripts\evaluate_baseline_hflip_ensemble.py"

严格采用预先固定的概率平均 (0.5*Baseline + 0.5*HFlip) 与阈值 0.5，
不针对验证集扫描融合权重/阈值。
这些仍然是开发集结果，不是独立最终测试结果。
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import train_baseline as base
import diagnose_pipeline_domain as diag

BATCH_SIZE = 8
THRESHOLD = 0.5
BASELINE_PATH = ROOT / "checkpoints" / "baseline_best.pth"
HFLIP_PATH = ROOT / "checkpoints" / "baseline_hflip_best.pth"
OUT = ROOT / "results" / "baseline_hflip_ensemble_v1"
AREA_ORDER = {"<1%": 0, "1%-5%": 1, "5%-20%": 2, ">=20%": 3}
METHODS = ("Baseline", "HFlip", "Ensemble50_50")


def load_model(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"找不到模型文件：{path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"模型文件格式异常：{path}")

    state = None
    for key in ("decoder", "model_state_dict", "state_dict", "model"):
        candidate = checkpoint.get(key)
        if isinstance(candidate, dict):
            state = candidate
            break
    if state is None and all(torch.is_tensor(v) for v in checkpoint.values()):
        state = checkpoint
    if state is None:
        raise RuntimeError(
            f"无法找到 Decoder 权重：{path.name}；"
            f"checkpoint keys={list(checkpoint)}"
        )
    model = base.SimpleDecoder().to(base.device)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Decoder 权重不兼容：{path.name}。"
            "请核对该权重是否来自原始 SimpleDecoder。"
        ) from exc
    model.eval()
    return model


def one_image_row(split_name, filename, gt, pred):
    """接受 [H,W] 的布尔值 torch.Tensor。"""
    tp = int((pred & gt).sum().item())
    fp = int((pred & ~gt).sum().item())
    fn = int((~pred & gt).sum().item())
    total = 2 * tp + fp + fn
    gt_pixels = tp + fn
    ext, ftype, category = diag.name_fields(filename)
    return {
        "method": split_name,
        "name": filename,
        "filename_type": ftype,
        "filename_category": category,
        "extension": ext,
        "area_group": diag.get_area_label(gt_pixels / float(256 * 256)),
        "gt_pixels": gt_pixels,
        "pred_pixels": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "f1": 2 * tp / total if total else 1.0,
        "empty_pred": int(tp + fp == 0),
    }


def summarize(rows):
    tp = sum(x["tp"] for x in rows)
    fp = sum(x["fp"] for x in rows)
    fn = sum(x["fn"] for x in rows)
    den = 2 * tp + fp + fn
    return {
        "n": len(rows),
        "micro_f1": 2 * tp / den if den else 1.0,
        "micro_iou": tp / (tp + fp + fn) if (tp + fp + fn) else 1.0,
        "micro_precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "micro_recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "macro_f1": sum(x["f1"] for x in rows) / len(rows) if rows else 0.0,
        "empty_predictions": sum(x["empty_pred"] for x in rows),
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def evaluate(model_base, model_flip, features, masks, names):
    rows = {method: [] for method in METHODS}
    count = len(names)
    for start in range(0, count, BATCH_SIZE):
        ids = np.arange(start, min(start + BATCH_SIZE, count))
        inputs, target = base.load_batch(features, masks, ids)
        pb = torch.sigmoid(model_base(inputs))
        ph = torch.sigmoid(model_flip(inputs))
        pf = (pb + ph) * 0.5

        if not torch.isfinite(pb).all() or not torch.isfinite(ph).all():
            raise RuntimeError("预测概率包含 NaN/Inf")
        if pb.shape != target.shape or ph.shape != target.shape:
            raise RuntimeError("模型输出与 GT 掩码尺寸不一致")

        predictions = {
            "Baseline": pb >= THRESHOLD,
            "HFlip": ph >= THRESHOLD,
            "Ensemble50_50": pf >= THRESHOLD,
        }
        target = target >= 0.5
        for j, idx in enumerate(ids):
            fname = names[int(idx)]
            gt = target[j, 0]
            for method in METHODS:
                rows[method].append(
                    one_image_row(method, fname, gt, predictions[method][j, 0])
                )

        if len(rows["Baseline"]) % 80 < BATCH_SIZE or start+BATCH_SIZE >= count:
            print(f"验证集: {len(rows['Baseline'])}/{count}", flush=True)
    return rows


def main():
    print("设备：", base.device)
    print("固定权重等权概率融合；不训练、不提取特征、不访问测试集。")

    # Load VAL only. The shared check verifies val split names against val cache.
    val_features, val_masks, names = diag.read_cache("val")
    if len(names) != 382:
        raise RuntimeError(f"预期 382 张验证图，实际 {len(names)}")
    model_base = load_model(BASELINE_PATH)
    model_flip = load_model(HFLIP_PATH)
    print("已加载 Baseline/HFlip，正在运行原始 Val 382 张。")

    all_rows = evaluate(model_base, model_flip, val_features, val_masks, names)
    overall = {method: summarize(all_rows[method]) for method in METHODS}

    # Require exact recovery of previous scores before trusting ensemble results.
    if abs(overall["Baseline"]["micro_f1"] - 0.4455) > 0.001:
        raise RuntimeError(
            f"Baseline 验证 F1={overall['Baseline']['micro_f1']:.4f}，"
            "与历史 0.4455 不匹配；不保存结果。"
        )
    if abs(overall["HFlip"]["micro_f1"] - 0.4489) > 0.001:
        raise RuntimeError(
            f"HFlip 验证 F1={overall['HFlip']['micro_f1']:.4f}，"
            "与历史 0.4489 不匹配；不保存结果。"
        )

    group_rows = []
    for method, images in all_rows.items():
        for group_type in ("overall", "area_group", "filename_type", "S_x_area"):
            buckets = defaultdict(list)
            for r in images:
                if group_type == "overall":
                    key = "all"
                elif group_type == "area_group":
                    key = r["area_group"]
                elif group_type == "filename_type":
                    key = r["filename_type"]
                else:
                    if r["filename_type"] != "S":
                        continue
                    key = r["area_group"]
                buckets[key].append(r)
            for key, subset in sorted(buckets.items()):
                group_rows.append({
                    "method": method,
                    "dimension": group_type,
                    "group": key,
                    **summarize(subset),
                })

    b = {r["name"]: r for r in all_rows["Baseline"]}
    h = {r["name"]: r for r in all_rows["HFlip"]}
    e = {r["name"]: r for r in all_rows["Ensemble50_50"]}
    epsilon = 1e-9
    comparison = {
        "ensemble_better_than_baseline_images": sum(
            e[name]["f1"] > b[name]["f1"] + epsilon for name in names
        ),
        "ensemble_worse_than_baseline_images": sum(
            e[name]["f1"] < b[name]["f1"] - epsilon for name in names
        ),
        "ensemble_better_than_hflip_images": sum(
            e[name]["f1"] > h[name]["f1"] + epsilon for name in names
        ),
        "ensemble_worse_than_hflip_images": sum(
            e[name]["f1"] < h[name]["f1"] - epsilon for name in names
        ),
        "ensemble_better_than_both_images": sum(
            e[name]["f1"] > max(b[name]["f1"], h[name]["f1"]) + epsilon
            for name in names
        ),
        "ensemble_worse_than_both_images": sum(
            e[name]["f1"] < min(b[name]["f1"], h[name]["f1"]) - epsilon
            for name in names
        ),
    }

    report = {
        "description": "fixed 50/50 probability ensemble; threshold=0.5",
        "split": "val",
        "test_data_used": False,
        "feature_extraction_performed": False,
        "training_performed": False,
        "overall": overall,
        "comparison": comparison,
        "important_note": (
            "All three scores are on the same repeatedly used development "
            "validation split; ensemble improvements are exploratory, "
            "not independent evidence of test generalization."
        ),
    }

    print("\n=== 整体验证 Micro-F1 @ 0.5 ===")
    for method in METHODS:
        stats = overall[method]
        print(
            f"{method:17s} | F1={stats['micro_f1']:.4f} "
            f"| Precision={stats['micro_precision']:.4f} "
            f"| Recall={stats['micro_recall']:.4f} "
            f"| Macro-F1={stats['macro_f1']:.4f}"
        )
    print("\n=== 面积对比（Micro-F1） ===")
    for area in AREA_ORDER:
        row = next(
            r for r in group_rows if r["method"] == "Baseline"
            and r["dimension"] == "area_group" and r["group"] == area
        )
        values = [
            next(
                r["micro_f1"] for r in group_rows
                if r["method"] == method
                and r["dimension"] == "area_group"
                and r["group"] == area
            ) for method in METHODS
        ]
        print(
            f"{area:6s} (n={row['n']:3d}) | "
            f"Baseline={values[0]:.4f} | HFlip={values[1]:.4f} | "
            f"Ensemble={values[2]:.4f}"
        )
    print("\n逐图互补性:", comparison)
    print("注意：同一验证集上反复试验，不等于独立测试结论。")

    # A unique output directory: fail rather than overwrite earlier reports.
    OUT.mkdir(parents=True, exist_ok=False)
    write_csv(OUT / "val_per_image.csv", [
        r for method in METHODS for r in all_rows[method]
    ])
    write_csv(OUT / "group_comparison.csv", group_rows)
    (OUT / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n结果已写入:", OUT)
    print("旧模型、缓存、划分和日志均未修改。")


if __name__ == "__main__":
    main()
