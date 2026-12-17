# -*- coding: utf-8 -*-
r"""
Baseline 泛化差距的分层诊断（第十二组训练前；只读既有模型和缓存）。

目标：使用同一个 baseline_best.pth、相同的 0.5 阈值和评价代码，
分别在 4363 张 Train 与 382 张 Val 上计算：
1. Overall Micro-F1 / Macro-F1 / Precision / Recall；
2. 同一 S/D + 篡改面积子组的 Train/Val F1；
3. 仅按验证集的 S/D×面积比例重加权训练集每图 Macro-F1，
   将 *Macro-F1 差距* 描述性拆成「组间构成」和「组内差距」。

重要：重加权是描述性分析，不是因果证据；不能把它当作 Micro-F1。
不训练、不提取 DINOv3、不读取测试集、不更改旧实验和划分。

运行（项目根目录的 PowerShell）：
& "D:\Anaconda\envs\dinov3_imdl\python.exe" "scripts\diagnose_generalization_gap.py"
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

OUT = ROOT / "results" / "generalization_gap_diagnosis_v1"
CHECKPOINT = ROOT / "checkpoints" / "baseline_best.pth"
BATCH_SIZE = 8
THRESHOLD = 0.5
EXPECTED_VAL_F1 = 0.4455

AREA_ORDER = {"<1%": 0, "1%-5%": 1, "5%-20%": 2, ">=20%": 3}


def overall(rows):
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    den = 2 * tp + fp + fn
    return {
        "n": len(rows),
        "micro_f1": 2 * tp / den if den else 1.0,
        "micro_precision": tp / (tp + fp) if tp + fp else 0.0,
        "micro_recall": tp / (tp + fn) if tp + fn else 0.0,
        "macro_f1": float(np.mean([r["f1"] for r in rows])) if rows else float("nan"),
        "empty_predictions": sum(r["empty_pred"] for r in rows),
        "empty_masks": sum(r["gt_pixels"] == 0 for r in rows),
    }


@torch.inference_mode()
def run_inference(model, split, features, masks, names):
    model.eval()
    rows = []
    for start in range(0, len(names), BATCH_SIZE):
        indices = np.arange(start, min(start + BATCH_SIZE, len(names)))
        x, gt_float = base.load_batch(features, masks, indices)
        pred = torch.sigmoid(model(x)) >= THRESHOLD
        gt = gt_float >= 0.5

        tp_arr = (pred & gt).sum(dim=(1, 2, 3)).cpu().numpy()
        fp_arr = (pred & ~gt).sum(dim=(1, 2, 3)).cpu().numpy()
        fn_arr = (~pred & gt).sum(dim=(1, 2, 3)).cpu().numpy()

        for j, i in enumerate(indices):
            tp = int(tp_arr[j])
            fp = int(fp_arr[j])
            fn = int(fn_arr[j])
            area_ratio = (tp + fn) / float(256 * 256)
            ext, ftype, cat = diag.name_fields(names[i])
            denominator = 2 * tp + fp + fn
            rows.append({
                "split": split,
                "name": names[i],
                "extension": ext,
                "filename_type": ftype,
                "filename_category": cat,
                "area_group": diag.get_area_label(area_ratio),
                "area_ratio": area_ratio,
                "gt_pixels": tp + fn,
                "pred_pixels": tp + fp,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": tp / (tp + fp) if tp + fp else 0.0,
                "recall": tp / (tp + fn) if tp + fn else 0.0,
                "f1": 2 * tp / denominator if denominator else 1.0,
                "empty_pred": int(tp + fp == 0),
            })
        if (start + BATCH_SIZE) % 512 == 0 or start + BATCH_SIZE >= len(names):
            print(f"  {split}: {len(rows)}/{len(names)}", flush=True)
    return rows


def make_group_tables(train_rows, val_rows):
    getters = {
        "filename_type": lambda r: r["filename_type"],
        "area_group": lambda r: r["area_group"],
        "type_x_area": lambda r: r["filename_type"] + " / " + r["area_group"],
        "filename_category": lambda r: r["filename_category"],
        "extension": lambda r: r["extension"],
    }
    all_groups = defaultdict(lambda: {"train": [], "val": []})
    for split, rows in (("train", train_rows), ("val", val_rows)):
        for r in rows:
            for dimension, get_key in getters.items():
                all_groups[(dimension, get_key(r))][split].append(r)

    records = []
    for (dimension, key), subsets in sorted(all_groups.items()):
        train_stats = overall(subsets["train"]) if subsets["train"] else None
        val_stats = overall(subsets["val"]) if subsets["val"] else None
        records.append({
            "dimension": dimension,
            "group": key,
            "train_n": len(subsets["train"]),
            "val_n": len(subsets["val"]),
            "train_share": len(subsets["train"]) / len(train_rows),
            "val_share": len(subsets["val"]) / len(val_rows),
            "train_micro_f1": train_stats["micro_f1"] if train_stats else "",
            "val_micro_f1": val_stats["micro_f1"] if val_stats else "",
            "train_macro_f1": train_stats["macro_f1"] if train_stats else "",
            "val_macro_f1": val_stats["macro_f1"] if val_stats else "",
            "train_micro_recall": train_stats["micro_recall"] if train_stats else "",
            "val_micro_recall": val_stats["micro_recall"] if val_stats else "",
            "val_empty_predictions": val_stats["empty_predictions"] if val_stats else "",
            "note": "val n < 10; unstable" if 0 < len(subsets["val"]) < 10 else "",
        })
    return records


def standardized_macro_decomposition(train_rows, val_rows):
    """仅分解每张图等权的 Macro-F1；绝不用于 Micro-F1。"""
    get_key = lambda r: (r["filename_type"], r["area_group"])
    train_groups = defaultdict(list)
    val_groups = defaultdict(list)
    for r in train_rows:
        train_groups[get_key(r)].append(r["f1"])
    for r in val_rows:
        val_groups[get_key(r)].append(r["f1"])

    missing = [k for k in val_groups if not train_groups[k]]
    if missing:
        return None, f"验证子组没有训练样本：{missing!r}"

    train_macro = float(np.mean([r["f1"] for r in train_rows]))
    val_macro = float(np.mean([r["f1"] for r in val_rows]))
    reweighted_train_macro = sum(
        len(group) / len(val_rows) * float(np.mean(train_groups[key]))
        for key, group in val_groups.items()
    )
    return {
        "train_macro": train_macro,
        "val_macro": val_macro,
        "train_macro_reweighted_to_val_mix": reweighted_train_macro,
        "raw_macro_gap": train_macro - val_macro,
        "composition_component": train_macro - reweighted_train_macro,
        "within_group_component": reweighted_train_macro - val_macro,
    }, None


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    print("设备:", base.device)
    if base.device.type != "cuda":
        raise RuntimeError("请使用已经验证 CUDA 正常的 dinov3_imdl 环境。")
    print("只读分析 Train/Val；不训练、不读取测试集、不提取 DINOv3 特征。")

    train_f, train_m, train_names = diag.read_cache("train")
    val_f, val_m, val_names = diag.read_cache("val")
    if set(train_names) & set(val_names):
        raise RuntimeError("Train/Val 文件名重叠")
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = base.SimpleDecoder().to(base.device)
    model.load_state_dict(checkpoint["decoder"], strict=True)
    model.eval()

    print("正在复算 Train，使用与 Val 相同的权重和评价方式。")
    train_rows = run_inference(model, "train", train_f, train_m, train_names)
    print("正在复算 Val。")
    val_rows = run_inference(model, "val", val_f, val_m, val_names)
    del model

    train_stats = overall(train_rows)
    val_stats = overall(val_rows)
    if abs(val_stats["micro_f1"] - EXPECTED_VAL_F1) > 0.001:
        raise RuntimeError(
            f"验证集 F1={val_stats['micro_f1']:.4f}，不匹配历史值 "
            f"{EXPECTED_VAL_F1:.4f}，不写入结果。"
        )

    group_rows = make_group_tables(train_rows, val_rows)
    decomposition, warning = standardized_macro_decomposition(train_rows, val_rows)

    lines = [
        "Baseline 泛化差距分层诊断",
        "同一模型 checkpoint、同一阈值 0.5、同一缓存特征、同一评价代码。",
        "没有训练新模型，也没有重新提取 DINOv3 特征。",
        "",
        ("Train | n={n} | Micro-F1={micro_f1:.4f} | Macro-F1={macro_f1:.4f} "
         "| Precision={micro_precision:.4f} | Recall={micro_recall:.4f}"
         ).format(**train_stats),
        ("Val   | n={n} | Micro-F1={micro_f1:.4f} | Macro-F1={macro_f1:.4f} "
         "| Precision={micro_precision:.4f} | Recall={micro_recall:.4f}"
         ).format(**val_stats),
        f"Micro-F1 差距(Train-Val): {train_stats['micro_f1']-val_stats['micro_f1']:+.4f}",
        f"GT 全空数量: Train={train_stats['empty_masks']}, Val={val_stats['empty_masks']}",
        "",
        "[S/D x GT area: 同组 Train 与 Val Micro-F1]",
    ]
    candidates = [r for r in group_rows if r["dimension"] == "type_x_area"]
    candidates.sort(key=lambda r: (
        r["group"].split(" / ")[0],
        AREA_ORDER.get(r["group"].split(" / ")[-1], 99),
    ))
    for r in candidates:
        def fmt(v):
            return f"{v:.4f}" if isinstance(v, (float, int)) else "N/A"
        lines.append(
            f" {r['group']:15s} | Train={r['train_n']:4d} "
            f"F1={fmt(r['train_micro_f1'])} "
            f"| Val={r['val_n']:3d} F1={fmt(r['val_micro_f1'])}"
            + (" [Val n < 10]" if 0 < r["val_n"] < 10 else "")
        )
    lines += ["", "[Macro-F1 分布标准化：描述性分解，不是因果归因]"]
    if warning:
        lines.append(warning)
    else:
        for key, value in decomposition.items():
            lines.append(f"{key}: {value:+.6f}")
        lines.append(
            "raw_macro_gap = composition_component + within_group_component"
        )
        lines.append(
            "注意：这里只针对每图等权 Macro-F1 做分解；Micro-F1 不能如此分解。"
        )
    lines += [
        "",
        "解释规则：",
        "1. 同组 Train 高、Val 低：不只是组间数量比例变化，还有组内泛化差距。",
        "2. 组间构成差异大：说明样本比例变化对 Macro-F1 有影响。",
        "3. D/少量验证样本的统计很不稳定，请谨慎解读。",
        "4. 分组相关性不等于因果；来源组及近重复跨集问题仍需独立核验。",
    ]

    # 故意新建独立目录，若已经存在则停止，防止覆盖诊断历史。
    OUT.mkdir(parents=True, exist_ok=False)
    write_csv(OUT / "train_val_per_image.csv", train_rows + val_rows)
    write_csv(OUT / "group_train_val_comparison.csv", group_rows)
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "macro_decomposition.json").write_text(
        json.dumps(decomposition or {"warning": warning},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n".join(lines))
    print("\n结果保存于:", OUT)
    print("未改动任何旧权重、缓存、划分和诊断结果。")


if __name__ == "__main__":
    main()
