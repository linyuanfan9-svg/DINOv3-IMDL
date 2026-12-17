# -*- coding: utf-8 -*-
"""
CASIA2 validation failure diagnosis (read-only for existing project assets).

Runs existing trained Baseline & HFlip decoders on the existing VAL feature cache:
- Never trains, extracts DINOv3 features or touches test.txt.
- Doesn't modify checkpoints, images, masks, splits or older analysis results.
- Produces per-image precision/recall/F1, by-area failure types and preview grid.

Requires:
    scripts/analyze_baseline_hflip.py
    scripts/train_baseline.py
    datasets/dataset.py
    checkpoints/baseline_best.pth
    checkpoints/baseline_hflip_best.pth
    data/feature_cache/val_{features,masks}.npy, val_meta.json

Run from project root with dinov3_imdl Python:
    python scripts/diagnose_small_tampering.py
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

# This module has already been validated against this project's caches and models.
import analyze_baseline_hflip as old
from datasets.dataset import CASIA2Dataset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "small_tampering_diagnosis"
THRESHOLD = 0.5  # Fixed for fair, direct comparison (NOT a new threshold sweep)
GROUPS = ("<1%", "1%-5%", "5%-20%", ">=20%")
BATCH_SIZE = 8
CELL = 256
ROW_HEIGHT = 288

MODEL_FILES = {
    "Baseline": ROOT / "checkpoints" / "baseline_best.pth",
    "HFlip": ROOT / "checkpoints" / "baseline_hflip_best.pth",
}
BY_IMAGE_FIELDS = [
    "model", "name", "area_group", "gt_area_ratio", "gt_pixels",
    "pred_pixels", "pred_to_gt_ratio", "tp", "fp", "fn",
    "precision", "recall", "f1", "error_type",
]
BY_AREA_FIELDS = [
    "model", "area_group", "count", "micro_f1", "macro_f1",
    "micro_precision", "micro_recall", "empty_pred_count",
    "empty_pred_pct", "miss_or_shift_count", "under_segmented_count",
    "over_segmented_count", "low_overlap_count", "reasonable_count",
]


def write_csv(path, fields, items):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(items)


def get_area_group(ratio):
    if ratio < .01:
        return "<1%"
    if ratio < .05:
        return "1%-5%"
    if ratio < .20:
        return "5%-20%"
    return ">=20%"


def classify(pred_pixels, precision, recall, f1):
    """Diagnostic heuristics, not verified failure causes."""
    if pred_pixels == 0:
        return "empty_pred"
    if recall < 0.10:
        return "miss_or_shift"
    if recall < 0.50 and precision >= 0.50:
        return "under_segmented"
    if precision < 0.50 and recall >= 0.50:
        return "over_segmented"
    if precision < 0.50 and recall < 0.50:
        return "low_overlap"
    if f1 < 0.50:
        return "partial_overlap"
    return "reasonable"


def calc_row(name, model_name, gt, pred):
    gt = gt.astype(bool, copy=False)
    pred = pred.astype(bool, copy=False)
    gp = int(gt.sum())
    pp = int(pred.sum())
    tp = int(np.count_nonzero(gt & pred))
    fp = pp - tp
    fn = gp - tp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 1.0
    ratio = gp / (gt.shape[0] * gt.shape[1])
    return {
        "model": model_name,
        "name": name,
        "area_group": get_area_group(ratio),
        "gt_area_ratio": ratio,
        "gt_pixels": gp,
        "pred_pixels": pp,
        "pred_to_gt_ratio": pp / gp if gp else float("nan"),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "error_type": classify(pp, precision, recall, f1),
    }


def summarize_by_area(rows):
    result = []
    model_name = rows[0]["model"]
    for group in GROUPS:
        subset = [r for r in rows if r["area_group"] == group]
        tp = sum(r["tp"] for r in subset)
        fp = sum(r["fp"] for r in subset)
        fn = sum(r["fn"] for r in subset)
        labels = Counter(r["error_type"] for r in subset)
        count = len(subset)
        result.append({
            "model": model_name, "area_group": group, "count": count,
            "micro_f1": 2*tp / (2*tp + fp + fn) if (2*tp + fp + fn) else float("nan"),
            "macro_f1": float(np.mean([r["f1"] for r in subset])) if count else float("nan"),
            "micro_precision": tp/(tp+fp) if tp+fp else 0,
            "micro_recall": tp/(tp+fn) if tp+fn else 0,
            "empty_pred_count": labels["empty_pred"],
            "empty_pred_pct": 100*labels["empty_pred"]/count if count else 0,
            "miss_or_shift_count": labels["miss_or_shift"],
            "under_segmented_count": labels["under_segmented"],
            "over_segmented_count": labels["over_segmented"],
            "low_overlap_count": labels["low_overlap"],
            "reasonable_count": labels["reasonable"],
        })
    return result


@torch.inference_mode()
def predict_masks(model, features_np, masks_np, names, model_name):
    """Single validation forward pass; use the existing cached features."""
    n = len(names)
    predictions = np.zeros((n, CELL, CELL), dtype=np.bool_)
    rows = []
    for start in range(0, n, BATCH_SIZE):
        ids = np.arange(start, min(start + BATCH_SIZE, n))
        features, target = old.baseline.load_batch(features_np, masks_np, ids)
        probabilities = torch.sigmoid(model(features))
        pred_batch = (probabilities >= THRESHOLD).cpu().numpy()[:, 0]
        gt_batch = (target >= 0.5).cpu().numpy()[:, 0]
        predictions[start:start + len(ids)] = pred_batch
        for j, idx in enumerate(ids):
            rows.append(calc_row(names[idx], model_name, gt_batch[j], pred_batch[j]))
    return predictions, rows


def image_from_sample(sample):
    rgb = sample["image"].detach().cpu().permute(1, 2, 0).numpy()
    return np.uint8(np.clip(rgb * 255.0, 0, 255))


def overlay_rgb(rgb, mask, color, opacity=.55):
    result = rgb.astype(np.float32).copy()
    result[mask] = (
        result[mask]*(1.0-opacity)
        + np.array(color, dtype=np.float32)*opacity
    )
    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8))


def error_rgb(rgb, gt, pred):
    """Green=TP, Red=FN, Cyan=FP; uncolored pixels retain context."""
    result = (rgb.astype(np.float32)*0.56 + 36).clip(0, 255)
    tp = gt & pred
    fn = gt & ~pred
    fp = ~gt & pred
    result[tp] = [40, 180, 93]
    result[fn] = [235, 75, 74]
    result[fp] = [42, 196, 230]
    return Image.fromarray(result.astype(np.uint8))


def pick_examples(baseline_rows):
    """For each area group: 2 worst and 1 median F1 (diagnostic, not random)."""
    chosen = []
    for group in GROUPS:
        items = [r for r in baseline_rows if r["area_group"] == group]
        items.sort(key=lambda x: (x["f1"], x["name"]))
        if not items:
            continue
        wanted = [0, 1, len(items)//2]
        for i in wanted:
            if 0 <= i < len(items) and items[i]["name"] not in chosen:
                chosen.append(items[i]["name"])
    return chosen


def make_preview(names, masks, pred_by_model, by_model):
    samples = pick_examples(by_model["Baseline"])
    if not samples:
        return None
    lookup = {name: j for j, name in enumerate(names)}
    ds = CASIA2Dataset(ROOT / "data" / "CASIA2", image_size=CELL)
    source_index = {img.name: j for j, (img, _) in enumerate(ds.samples)}
    missing = [name for name in samples if name not in source_index]
    if missing:
        raise RuntimeError("无法从数据集中找到示例图片: " + str(missing[:3]))

    width = CELL*5
    header_height = 49
    height = header_height + ROW_HEIGHT*len(samples)
    canvas = Image.new("RGB", (width, height), (250, 248, 243))
    draw = ImageDraw.Draw(canvas)
    headings = ("Original", "GT (red)", "Baseline pred", "HFlip pred", "Baseline errors")
    for col, text in enumerate(headings):
        draw.text((col*CELL + 8, 10), text, fill=(20, 50, 60))
    draw.text((8, 28), "Error colors: green=TP | red=FN | cyan=FP", fill=(60, 84, 90))

    baseline_lookup = {r["name"]: r for r in by_model["Baseline"]}
    hflip_lookup = {r["name"]: r for r in by_model["HFlip"]}

    for row, name in enumerate(samples):
        j = lookup[name]
        rgb = image_from_sample(ds[source_index[name]])
        gt = np.asarray(masks[j, 0]) >= 0.5
        bp = pred_by_model["Baseline"][j]
        hp = pred_by_model["HFlip"][j]
        y = header_height + row*ROW_HEIGHT
        b = baseline_lookup[name]
        h = hflip_lookup[name]
        label = (
            f"{b['area_group']} | B F1={b['f1']:.3f} | "
            f"H F1={h['f1']:.3f} | {b['error_type']}"
        )
        draw.text((7, y+2), label, fill=(23, 50, 58))
        draw.text((7, y+16), name[:75], fill=(75, 83, 89))
        imgs = [
            Image.fromarray(rgb),
            overlay_rgb(rgb, gt, (237, 65, 67)),
            overlay_rgb(rgb, bp, (255, 177, 51)),
            overlay_rgb(rgb, hp, (43, 175, 213)),
            error_rgb(rgb, gt, bp),
        ]
        for col, img in enumerate(imgs):
            canvas.paste(img, (col*CELL, y+ROW_HEIGHT-CELL))
    path = OUT / "failure_examples.png"
    canvas.save(path)
    return path


def main():
    print("Validation-only error diagnosis: Baseline vs HFlip, threshold 0.5")
    print("No training / no DINOv3 feature extraction / no test data / no checkpoint modification")
    features, masks, names = old.open_verified_cache("val")
    if len(names) != 382:
        raise RuntimeError(f"验证集应有382张，实际: {len(names)}")
    device = old.baseline.device
    print("Device:", device, "| VAL images:", len(names))
    OUT.mkdir(parents=True, exist_ok=True)
    pred_by_model = {}
    by_model = {}
    summary = []
    for model_name, ckpt in MODEL_FILES.items():
        model, _ = old.load_decoder(ckpt)
        preds, rows = predict_masks(model, features, masks, names, model_name)
        pred_by_model[model_name] = preds
        by_model[model_name] = rows
        areas = summarize_by_area(rows)
        summary.extend(areas)
        tp = sum(r["tp"] for r in rows)
        fp = sum(r["fp"] for r in rows)
        fn = sum(r["fn"] for r in rows)
        all_f1 = 2*tp/(2*tp+fp+fn)
        print(f"\n{model_name} | overall Micro-F1@0.5: {all_f1:.4f}")
        for group in areas:
            print(
                f"  {group['area_group']:>6} n={group['count']:3} "
                f"MicroF1={group['micro_f1']:.4f} "
                f"MacroF1={group['macro_f1']:.4f} "
                f"EmptyPred={group['empty_pred_count']:3} "
                f"LowOverlap={group['low_overlap_count']:3} "
                f"MissOrShift={group['miss_or_shift_count']:3}"
            )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    all_rows = by_model["Baseline"] + by_model["HFlip"]
    write_csv(OUT/"diagnostic_by_image.csv", BY_IMAGE_FIELDS, all_rows)
    write_csv(OUT/"diagnostic_by_area.csv", BY_AREA_FIELDS, summary)
    img = make_preview(names, masks, pred_by_model, by_model)
    print("\nOutput:", OUT)
    print("  diagnostic_by_image.csv  (each image's error type, precision, recall and F1)")
    print("  diagnostic_by_area.csv   (summarized failure types by size)")
    if img:
        print("  failure_examples.png    (worst 2 + median 1 per area; not random)")
    print("Finished: No model, split, feature-cache or test files modified.")


if __name__ == "__main__":
    main()
