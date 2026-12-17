# -*- coding: utf-8 -*-
r"""
对既有 382 张验证集逐图结果做配对 Bootstrap（不调用 GPU、训练或读取测试集）。

输入：results/baseline_hflip_ensemble_v1/val_per_image.csv
需要列：method,name,tp,fp,fn
输出：results/baseline_hflip_bootstrap_v1/summary.txt + summary.json

比较：同一图像的 Baseline / HFlip / Ensemble50_50，
按「图像」有放回重采样，再合计像素 TP/FP/FN 算 Micro-F1。
该区间只反映当前 Val 样本重采样不确定性，不解决重复模型选择、
同源跨集候选或外部分布偏移问题。
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results" / "baseline_hflip_ensemble_v1" / "val_per_image.csv"
OUT = ROOT / "results" / "baseline_hflip_bootstrap_v1"
METHODS = ("Baseline", "HFlip", "Ensemble50_50")
SEED = 42
RESAMPLES = 5000


def micro_f1(counts):
    """counts(...,3) => F1 with combined micro TP, FP, FN."""
    tp, fp, fn = (counts[..., i] for i in range(3))
    den = 2.0 * tp + fp + fn
    return np.divide(
        2.0 * tp, den,
        out=np.ones_like(den, dtype=np.float64),
        where=den > 0,
    )


def read():
    if not INPUT.is_file():
        raise FileNotFoundError(f"缺少输入文件：{INPUT}")

    tables = {method: {} for method in METHODS}
    with INPUT.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        needed = {"method", "name", "tp", "fp", "fn"}
        missing = needed - set(reader.fieldnames or ())
        if missing:
            raise RuntimeError(f"CSV 缺少必要字段：{sorted(missing)}")
        for row in reader:
            method = row["method"].strip()
            if method not in tables:
                raise RuntimeError(f"未知 method={method!r}")
            name = row["name"].strip()
            if not name or name in tables[method]:
                raise RuntimeError(f"空文件名或重复样本：{method} / {name!r}")
            triple = (int(row["tp"]), int(row["fp"]), int(row["fn"]))
            if any(x < 0 for x in triple):
                raise RuntimeError("TP / FP / FN 不能为负数")
            tables[method][name] = triple

    names = sorted(tables[METHODS[0]])
    if len(names) != 382:
        raise RuntimeError(f"Baseline 应有 382 张图，实际 {len(names)}")
    for method in METHODS[1:]:
        if set(tables[method]) != set(names):
            raise RuntimeError(f"{method} 与 Baseline 的图像集合不一致")
    arrays = {
        method: np.asarray([tables[method][name] for name in names],
                           dtype=np.float64)
        for method in METHODS
    }

    # Per-image total GT positives must be identical across methods.
    gt_counts = arrays[METHODS[0]][:, 0] + arrays[METHODS[0]][:, 2]
    for method in METHODS[1:]:
        actual = arrays[method][:, 0] + arrays[method][:, 2]
        if not np.array_equal(actual, gt_counts):
            raise RuntimeError(f"{method} 的 GT 像素总数与 Baseline 不一致")

    expected = {"Baseline": .4455, "HFlip": .4489,
                "Ensemble50_50": .4737}
    observed = {
        method: float(micro_f1(arr.sum(axis=0)))
        for method, arr in arrays.items()
    }
    for method, val in observed.items():
        if abs(val - expected[method]) > .001:
            raise RuntimeError(
                f"{method} 复算 F1={val:.4f} 与历史 {expected[method]} 不符。"
            )
    return arrays, observed


def main():
    arrays, observed = read()
    rng = np.random.default_rng(SEED)
    n = len(arrays[METHODS[0]])
    replicates = {method: np.empty(RESAMPLES, dtype=np.float64)
                  for method in METHODS}

    # Chunk bootstrap indices to bound RAM and keep the resampling paired.
    for start in range(0, RESAMPLES, 250):
        end = min(RESAMPLES, start + 250)
        idx = rng.integers(0, n, size=(end-start, n))
        for method in METHODS:
            totals = arrays[method][idx].sum(axis=1)
            replicates[method][start:end] = micro_f1(totals)

    def ci(values):
        low, high = np.percentile(values, [2.5, 97.5])
        return [float(low), float(high)]

    pairs = {
        "Ensemble minus Baseline": ("Ensemble50_50", "Baseline"),
        "Ensemble minus HFlip": ("Ensemble50_50", "HFlip"),
    }
    comparison = {}
    for label, (a, b) in pairs.items():
        diff = replicates[a] - replicates[b]
        comparison[label] = {
            "observed_difference": observed[a] - observed[b],
            "bootstrap_95pct_percentile_CI": ci(diff),
            "fraction_of_bootstrap_differences_le_zero": float(
                np.mean(diff <= 0)
            ),
        }
    individual = {
        method: {
            "observed_micro_f1": observed[method],
            "bootstrap_95pct_percentile_CI": ci(replicates[method]),
        }
        for method in METHODS
    }

    digest = hashlib.sha256(INPUT.read_bytes()).hexdigest()
    report = {
        "input": str(INPUT),
        "input_sha256": digest,
        "images": n,
        "seed": SEED,
        "paired_image_bootstrap_replicates": RESAMPLES,
        "methods": individual,
        "paired_comparisons": comparison,
        "warning": (
            "区间仅反映当前验证集按图像重采样的不确定性。"
            "由于同一 Val 已被反复用于模型选择，且存在同源近重复候选，"
            "不能将区间解释为独立测试集上的提升或严格因果显著性。"
        ),
    }

    lines = [
        "Baseline/HFlip/等权融合：配对 Bootstrap 验证集不确定性分析",
        f"图像数：{n}；重采样次数：{RESAMPLES}；随机种子：{SEED}",
        "同一次重采样使用相同的图片索引，分别计算各模型的 Micro-F1。",
        "",
    ]
    for method in METHODS:
        value = individual[method]
        lo, hi = value["bootstrap_95pct_percentile_CI"]
        lines.append(f"{method:16s}: F1={value['observed_micro_f1']:.4f}; "
                     f"95% bootstrap interval=[{lo:.4f}, {hi:.4f}]")
    lines.append("")
    for name, stats in comparison.items():
        lo, hi = stats["bootstrap_95pct_percentile_CI"]
        lines.append(
            f"{name}: ΔF1={stats['observed_difference']:+.4f}; "
            f"95% bootstrap interval=[{lo:+.4f}, {hi:+.4f}]"
        )
    lines += [
        "",
        "说明：这不是经过独立评估集确认的泛化改进；",
        "       不能通过继续微调融合权重/阈值来使用同一验证集。",
    ]

    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n".join(lines))
    print("\n新结果目录：", OUT)
    print("原有模型、缓存、划分、验证集结果均未改动。")


if __name__ == "__main__":
    main()
