# -*- coding: utf-8 -*-
r"""
Baseline + HFlip + fixed 50/50 Ensemble: validation qualitative comparisons.

READS ONLY the existing 382 validation rows, cached validation features/masks,
both frozen decoder checkpoints, and RGB images selected from the val filename
list. Never reads split/test.txt or uses any test images. Does not train or
extract DINOv3 features, tune thresholds, or modify prior files.

Requires previously generated:
    results/baseline_hflip_ensemble_v1/val_per_image.csv
    scripts/evaluate_baseline_hflip_ensemble.py
    scripts/diagnose_pipeline_domain.py
    scripts/train_baseline.py

PowerShell, from repository root:
& "D:\Anaconda\envs\dinov3_imdl\python.exe" "scripts\visualize_baseline_hflip_ensemble_v2.py"

Outputs to a NEW results/baseline_hflip_visualization_v2/ directory:
  selections.csv
  README.txt
  panels/*.png       (12 complete five-column sample comparisons)
  contact_*.png      (four three-row contact sheets)
"""
from __future__ import annotations

import csv
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import train_baseline as base
import diagnose_pipeline_domain as diag
import evaluate_baseline_hflip_ensemble as ens

VAL_CSV = ROOT / "results" / "baseline_hflip_ensemble_v1" / "val_per_image.csv"
TP = ROOT / "data" / "CASIA2" / "Tp"
OUT = ROOT / "results" / "baseline_hflip_visualization_v2"
EXPECTED = ("Baseline", "HFlip", "Ensemble50_50")
SEED = 42
WIDTH = HEIGHT = 256
LABEL_H = 33
META_H = 49
PANE_MARGIN = 12
PANE_GAP = 8
COLS = 5
PANEL_W = PANE_MARGIN * 2 + COLS * WIDTH + (COLS-1) * PANE_GAP
PANEL_H = META_H + HEIGHT + LABEL_H + 12
HEADERS = ("Original RGB", "Ground Truth", "Baseline", "HFlip", "Ensemble 50/50")


def use_font(size):
    # Optional system fonts; always fall back to PIL's bundled default.
    candidates = (
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/consola.ttf",
    )
    for name in candidates:
        if Path(name).is_file():
            try:
                return ImageFont.truetype(name, size=size)
            except (OSError, ValueError):
                pass
    return ImageFont.load_default()


FONT_TITLE = use_font(18)
FONT_SMALL = use_font(13)


def load_old_predictions():
    if not VAL_CSV.is_file():
        raise FileNotFoundError(
            "未找到既有逐图结果：" + str(VAL_CSV) +
            "\n请先运行 evaluate_baseline_hflip_ensemble.py"
        )
    data = {m: {} for m in EXPECTED}
    with VAL_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        must = {"name", "method", "tp", "fp", "fn", "f1", "area_group"}
        if not must.issubset(reader.fieldnames or []):
            raise RuntimeError(f"val_per_image.csv 列不齐：{sorted(must-set(reader.fieldnames or []))}")
        for row in reader:
            method, name = row["method"], row["name"]
            if method not in data or name in data[method]:
                raise RuntimeError(f"不认识的模型或重复图片：{method} / {name}")
            data[method][name] = {
                "f1": float(row["f1"]),
                "area_group": row["area_group"],
                "tp": int(row["tp"]),
                "fp": int(row["fp"]),
                "fn": int(row["fn"]),
                "gt_pixels": int(row["tp"])+int(row["fn"]),
            }
    all_names = set(data["Baseline"])
    if len(all_names) != 382:
        raise RuntimeError(f"验证样本数量不是 382，而是 {len(all_names)}")
    if any(set(data[m]) != all_names for m in EXPECTED):
        raise RuntimeError("三个模型的图像集合不一致")
    return data


def select_samples(data, cache_names):
    """Predeclared, reproducible selection -- NOT an overall performance estimate."""
    rng = random.Random(SEED)
    pool = set(cache_names)
    if pool != set(data["Baseline"]):
        raise RuntimeError("逐图 CSV 文件名与 Val 缓存不一致")

    def b(name): return data["Baseline"][name]["f1"]
    def h(name): return data["HFlip"][name]["f1"]
    def e(name): return data["Ensemble50_50"][name]["f1"]

    selected = []
    used = set()

    def add(names, reason, limit):
        n = 0
        for name in names:
            if name not in used:
                used.add(name)
                selected.append((name, reason))
                n += 1
                if n == limit:
                    return n
        return n

    # Top improvements measured relative to the better individual model.
    better = [
        n for n in sorted(pool)
        if e(n) > max(b(n), h(n)) + 1e-9
    ]
    better.sort(key=lambda n: (-(e(n)-max(b(n),h(n))), n))
    add(better, "Better than both", 3)

    # Largest regressions relative to the worse individual model.
    worse = [
        n for n in sorted(pool)
        if e(n) < min(b(n), h(n)) - 1e-9
    ]
    worse.sort(key=lambda n: (e(n)-min(b(n),h(n)), n))
    add(worse, "Worse than both", 3)

    # Three random extreme-small-area cases, including failures.
    very_small = [
        n for n in sorted(pool)
        if data["Baseline"][n]["area_group"] == "<1%"
        and n not in used
    ]
    rng.shuffle(very_small)
    add(very_small, "Random: GT area <1%", 3)

    # One random example per remaining area band.
    for group in ("1%-5%", "5%-20%", ">=20%"):
        candidates = [
            n for n in sorted(pool)
            if n not in used and data["Baseline"][n]["area_group"] == group
        ]
        rng.shuffle(candidates)
        add(candidates, f"Random: GT area {group}", 1)

    if len(selected) != 12:
        raise RuntimeError(f"无法选出预期 12 张图片；实际 {len(selected)} 张")
    return selected


def read_rgb(name):
    # Only filenames authorized by the existing VAL set may be passed here.
    p = TP / name
    if not p.is_file():
        raise FileNotFoundError(f"验证集 RGB 图片不存在：{p}")
    with Image.open(p) as im:
        return im.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)


def overlay(rgb, mask, color=(238, 61, 64), alpha=.55):
    if mask.shape != (HEIGHT, WIDTH):
        raise RuntimeError(f"掩码形状异常：{mask.shape}")
    base_img = np.asarray(rgb, dtype=np.float32).copy()
    mk = mask.astype(bool)
    color = np.asarray(color, dtype=np.float32)
    base_img[mk] = (1-alpha)*base_img[mk] + alpha*color
    return Image.fromarray(np.uint8(np.clip(base_img, 0, 255)), "RGB")


def row_picture(name, reason, rgb, true_mask, pred_masks, metrics):
    im = Image.new("RGB", (PANEL_W, PANEL_H), (250, 249, 246))
    draw = ImageDraw.Draw(im)
    short_name = name[:95]
    draw.text((PANE_MARGIN, 6), short_name, font=FONT_TITLE, fill=(26, 49, 67))
    draw.text((PANE_MARGIN, 27), reason, font=FONT_SMALL, fill=(92, 106, 115))
    views = [
        rgb,
        overlay(rgb, true_mask),
        overlay(rgb, pred_masks["Baseline"]),
        overlay(rgb, pred_masks["HFlip"]),
        overlay(rgb, pred_masks["Ensemble50_50"]),
    ]
    header_y = META_H + HEIGHT + 5
    for col, view in enumerate(views):
        left = PANE_MARGIN + col*(WIDTH+PANE_GAP)
        im.paste(view, (left, META_H))
        title = HEADERS[col]
        if col >= 2:
            method = EXPECTED[col-2]
            title += f"  F1={metrics[method]['f1']:.3f}"
        draw.text((left+2, header_y), title, font=FONT_SMALL, fill=(30, 51, 62))
    return im


def validate_per_image(gt, mask, old, name, method):
    tp = int(np.logical_and(gt, mask).sum())
    fp = int(np.logical_and(~gt, mask).sum())
    fn = int(np.logical_and(gt, ~mask).sum())
    actual = (tp, fp, fn)
    expected = (old["tp"], old["fp"], old["fn"])
    if actual != expected:
        raise RuntimeError(
            f"预测校验不通过：{name} / {method}："
            f"复算 TP/FP/FN={actual} 原始 CSV={expected}。\n"
            "当前 v2 已保持原评价的 Batch=8 和运算顺序。"
            "如果仍不一致，可能是 CUDA 数值实现差异；"
            "不要直接放宽阈值或跳过校验，请保留完整日志。"
        )


@torch.inference_mode()
def main():
    if not hasattr(Image, "Resampling"):
        raise RuntimeError("Pillow 版本过旧，请使用此前已测试的项目环境")
    print("仅生成融合验证集可视化；不训练、不使用测试集。")
    if OUT.exists():
        raise FileExistsError(f"输出目录已存在，为防覆盖旧结果，停止：{OUT}")
    data = load_old_predictions()
    val_feat, val_mask, cache_names = diag.read_cache("val")
    chosen = select_samples(data, cache_names)
    ix_by_name = {n:i for i,n in enumerate(cache_names)}
    model_base = ens.load_model(ens.BASELINE_PATH)
    model_hflip = ens.load_model(ens.HFLIP_PATH)

    pictures = []
    selected_rows = []
    # Use EXACT same original validation batches as ens.evaluate:
    # range(0, 382, 8); fixed contiguous IDs; same GPU computation order.
    # This avoids batch-1 vs batch-8 numerical differences near 0.5.
    cache = {}
    print(f"采用原始评价批次大小 Batch={ens.BATCH_SIZE} 和相同融合计算顺序")
    for i, (name, reason) in enumerate(chosen, 1):
        index = ix_by_name[name]
        start = (index // ens.BATCH_SIZE) * ens.BATCH_SIZE
        if start not in cache:
            ids = np.arange(start, min(start + ens.BATCH_SIZE, len(cache_names)))
            inputs, gt_batch = base.load_batch(val_feat, val_mask, ids)
            pb_batch = torch.sigmoid(model_base(inputs))
            ph_batch = torch.sigmoid(model_hflip(inputs))
            pf_batch = (pb_batch + ph_batch) * 0.5
            if (pb_batch.shape != gt_batch.shape
                    or ph_batch.shape != gt_batch.shape
                    or pf_batch.shape != gt_batch.shape):
                raise RuntimeError(f"预测形状与标签不匹配，批次 start={start}")
            cache[start] = {
                "gt": (gt_batch >= 0.5).cpu().numpy(),
                "Baseline": (pb_batch >= ens.THRESHOLD).cpu().numpy(),
                "HFlip": (ph_batch >= ens.THRESHOLD).cpu().numpy(),
                "Ensemble50_50": (pf_batch >= ens.THRESHOLD).cpu().numpy(),
            }
        local_index = index - start
        batch = cache[start]
        gt = batch["gt"][local_index, 0]
        preds = {
            method: batch[method][local_index, 0] for method in EXPECTED
        }
        old = {m:data[m][name] for m in EXPECTED}
        for method in EXPECTED:
            validate_per_image(gt, preds[method], old[method], name, method)

        rgb = read_rgb(name)
        sheet = row_picture(name, reason, rgb, gt, preds, old)
        pictures.append(sheet)
        selected_rows.append({
            "index": i,
            "name": name,
            "selection_reason": reason,
            "area_group": old["Baseline"]["area_group"],
            "baseline_f1": round(old["Baseline"]["f1"], 8),
            "hflip_f1": round(old["HFlip"]["f1"], 8),
            "ensemble_f1": round(old["Ensemble50_50"]["f1"], 8),
            "delta_ensemble_minus_baseline": round(
                old["Ensemble50_50"]["f1"] - old["Baseline"]["f1"], 8),
            "delta_ensemble_minus_hflip": round(
                old["Ensemble50_50"]["f1"] - old["HFlip"]["f1"], 8),
        })
        print(f"{i:02d}/12 | {reason:25s} | {name} "
              f"| F1={old['Baseline']['f1']:.3f}/"
              f"{old['HFlip']['f1']:.3f}/"
              f"{old['Ensemble50_50']['f1']:.3f}")

    # Write outputs only after all predictions have matched the saved CSV.
    OUT.mkdir(parents=True, exist_ok=False)
    panels = OUT/"panels"
    panels.mkdir()
    for i, picture in enumerate(pictures, 1):
        picture.save(panels/f"sample_{i:02d}.png", optimize=True)
    for k in range(4):
        group = pictures[k*3:k*3+3]
        contact = Image.new(
            "RGB", (PANEL_W, PANEL_H*3 + 24), (235, 236, 234)
        )
        for j, img in enumerate(group):
            contact.paste(img, (0, j*PANEL_H+6*(j+1)))
        contact.save(OUT/f"contact_{k+1:02d}.png", optimize=True)

    with (OUT/"selections.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(selected_rows[0]))
        writer.writeheader()
        writer.writerows(selected_rows)

    note = (
        "Baseline / HFlip / Ensemble 50:50 comparisons on VAL only.\n"
        "Source: existing val_per_image.csv, 382 validation entries.\n"
        "Selection (seed=42): top 3 improvements vs BOTH single models, "
        "top 3 regressions vs BOTH, 3 random <1% cases, "
        "and 1 random case from each other GT-area band.\n"
        "Prediction probabilities were recomputed from already cached "
        "DINOv3 validation features and two frozen SimpleDecoder weights.\n"
        "Each selected image's TP/FP/FN was checked against the saved CSV.\n"
        "Predictions use the same probability threshold 0.5.\n"
        "Red overlays mark foreground GT/predicted pixels respectively.\n"
        "The original RGB pictures are resized to 256x256 for display.\n"
        "Selection is descriptive and biased by construction; images cannot "
        "substitute for full-set metrics or independent test evaluation.\n"
        "No test data, training, weight change, or DINOv3 extraction occurred.\n"
    )
    (OUT/"README.txt").write_text(note, encoding="utf-8")
    print("\n完成：", OUT)
    print("输出：4 张 contact_*.png、12 张 panels/sample_*.png、"
          "selections.csv、README.txt。")
    print("旧模型、缓存、划分、汇总 CSV 均未修改。")


if __name__ == "__main__":
    main()
