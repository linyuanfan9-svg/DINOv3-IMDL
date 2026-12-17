# -*- coding: utf-8 -*-
r"""
CASIA2 378-image FINAL TEST -- locked Baseline/HFlip probability ensemble.

This is a ONE-TIME final evaluation; NOT a training/tuning script.
The frozen configuration is taken from:
  results/final_ensemble_preflight_v1/frozen_protocol.json
It checks weights and split SHA256 against the frozen manifest before reading
ANY test image or mask. Val feature parity is also checked before test access.

Protocol (predeclared from validation):
  DINOv3 ViT-S/16; layers [2,5,8,11]; 256x256;
  Original Baseline and HFlip SimpleDecoder checkpoints;
  prediction = (sigmoid(logits_baseline)+sigmoid(logits_hflip))*0.5;
  fixed threshold 0.5, and BOTH individual decoders for comparison;
  evaluate all 378 listed Test samples, no selective deletion.

Does NOT retrain anything, use Test for choices, or modify train/val/test
lists or existing caches/checkpoints. It does open the Test RGB+GT once to
calculate the final metrics. The DINOv3 features are extracted online
without creating/replacing a global test cache.

PowerShell (project root):
  & "D:\Anaconda\envs\dinov3_imdl\python.exe" "scripts\final_test_baseline_hflip_ensemble.py" --mode final

New outputs:
  results/final_ensemble_test_v1/
    protocol_snapshot.json
    test_per_image.csv
    test_group_comparison.csv
    test_summary.json
    summary.txt

If the output folder exists, the script STOPS rather than overwriting results.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from datasets.dataset import CASIA2Dataset
import train_baseline as base
import diagnose_pipeline_domain as diag
import evaluate_baseline_hflip_ensemble as ensemble

DATA = ROOT / "data" / "CASIA2"
SPLITS = ROOT / "data" / "splits"
CACHE = ROOT / "data" / "feature_cache"
REPO = ROOT / "third_party" / "dinov3"
WEIGHTS = ROOT / "weights" / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
FROZEN_PROTOCOL = (ROOT / "results" / "final_ensemble_preflight_v1"
                   / "frozen_protocol.json")
OUTPUT = ROOT / "results" / "final_ensemble_test_v1"
SIZE = 256
LAYERS = [2, 5, 8, 11]
FEATURE_SHAPE = (4, 384, 16, 16)
BATCH_SIZE = 8
THRESHOLD = 0.5
EXPECTED = {"train": 4363, "val": 382, "test": 378}
METHODS = ("Baseline", "HFlip", "Ensemble50_50")
AREAS = ("<1%", "1%-5%", "5%-20%", ">=20%")


def file_sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for b in iter(lambda: fp.read(2 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def read_split(name):
    p = SPLITS / (name + ".txt")
    if not p.is_file():
        raise FileNotFoundError(p)
    names = [x.strip() for x in p.read_text(encoding="utf-8-sig").splitlines()
             if x.strip()]
    if len(names) != EXPECTED[name] or len(set(names)) != len(names):
        raise RuntimeError(
            f"{name}.txt 预期 {EXPECTED[name]} 个唯一文件名，实际 {len(names)}"
        )
    return names


def check_frozen_protocol():
    if OUTPUT.exists():
        raise FileExistsError(
            f"最终测试结果目录已存在：{OUTPUT}\n"
            "为防止覆盖或根据 Test 结果反复选模型，本程序停止。"
        )
    if not FROZEN_PROTOCOL.is_file():
        raise FileNotFoundError(
            f"缺少预先冻结的配置：{FROZEN_PROTOCOL}\n"
            "请先保留之前运行 preflight_final_ensemble.py 生成的文件。"
        )
    fixed = json.loads(FROZEN_PROTOCOL.read_text(encoding="utf-8"))
    names = {part: read_split(part) for part in EXPECTED}
    sets = {key: set(value) for key, value in names.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sets[a] & sets[b]
        if overlap:
            raise RuntimeError(f"{a}/{b} 出现重复文件名: {len(overlap)}")
    if fixed.get("split_counts") != EXPECTED:
        raise RuntimeError("冻结记录中的 Train/Val/Test 样本数不匹配")
    if fixed.get("layers") != LAYERS:
        raise RuntimeError("冻结记录中的 DINOv3 层不匹配")
    if fixed.get("input_size") != [SIZE, SIZE]:
        raise RuntimeError("冻结记录中的输入图像尺寸不匹配")
    if fixed.get("prediction_threshold") != THRESHOLD:
        raise RuntimeError("冻结记录中的预测阈值不匹配")
    method = fixed.get("method", "")
    if method != "0.5*sigmoid(Baseline) + 0.5*sigmoid(HFlip)":
        raise RuntimeError(f"冻结融合规则与预期不一致: {method}")
    if fixed.get("test_evaluation_performed") is not False:
        raise RuntimeError("预检查冻结记录的测试状态异常")

    hashes = fixed.get("split_sha256", {})
    for part in EXPECTED:
        expected_digest = hashes.get(part)
        current = file_sha256(SPLITS / (part + ".txt"))
        if not expected_digest or current != expected_digest:
            raise RuntimeError(
                f"{part}.txt 的 SHA256 与冻结记录不同，不允许混用划分。"
            )
    expected_weights = fixed.get("weights_sha256", {})
    for key, path in (("Baseline", ensemble.BASELINE_PATH),
                      ("HFlip", ensemble.HFLIP_PATH)):
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = file_sha256(path)
        if digest != expected_weights.get(key):
            raise RuntimeError(
                f"{key} 权重 SHA256 与冻结记录不匹配，停止测试。"
            )
    if file_sha256(CACHE / "val_meta.json") != fixed.get("val_meta_sha256"):
        raise RuntimeError("原验证集特征元数据 SHA256 与冻结记录不一致")
    if file_sha256(ROOT / "results" / "baseline_hflip_ensemble_v1"
                   / "val_per_image.csv") != fixed.get("val_per_image_sha256"):
        raise RuntimeError("验证集预测 CSV 与冻结记录不一致")
    return fixed, names


def load_dataset(names):
    ds = CASIA2Dataset(DATA, image_size=SIZE)
    image_to_index = {p.name: i for i, (p, _) in enumerate(ds.samples)}
    if len(image_to_index) != len(ds.samples):
        raise RuntimeError("数据集存在重复文件名，无法安全对应缓存和划分")
    all_names = set(names["train"] + names["val"] + names["test"])
    missing = all_names - set(image_to_index)
    if missing:
        raise RuntimeError(
            f"划分中的 {len(missing)} 张图在 CASIA2Dataset 中不存在："
            + repr(sorted(missing)[:3])
        )
    return ds, image_to_index


def load_backbone():
    if not (REPO / "hubconf.py").is_file():
        raise FileNotFoundError(REPO / "hubconf.py")
    if not WEIGHTS.is_file():
        raise FileNotFoundError(WEIGHTS)
    if base.device.type != "cuda":
        raise RuntimeError("请使用之前已验证的 CUDA 环境")
    print("加载冻结 DINOv3...", flush=True)
    model = torch.hub.load(
        str(REPO), "dinov3_vits16",
        source="local", weights=str(WEIGHTS)
    ).to(base.device).eval()
    model.requires_grad_(False)
    return model


@torch.inference_mode()
def extract_one(ds, index, backbone, mean, std):
    sample = ds[int(index)]
    img = sample["image"]
    mask = sample["mask"]
    if not torch.is_tensor(img) or img.shape != (3, SIZE, SIZE):
        raise RuntimeError(
            f"Dataset image 应为 (3,256,256)，得到 {getattr(img,'shape',None)}"
        )
    if not torch.is_tensor(mask) or mask.shape != (1, SIZE, SIZE):
        raise RuntimeError(
            f"Dataset mask 应为 (1,256,256)，得到 {getattr(mask,'shape',None)}"
        )
    if not torch.isfinite(img).all() or not torch.isfinite(mask).all():
        raise RuntimeError(f"无效数值：{sample['name']}")
    # Original baseline input: Dataset image in [0,1], ImageNet normalization.
    lo, hi = float(img.min()), float(img.max())
    if lo < -0.001 or hi > 1.001:
        raise RuntimeError(
            f"图像值域不是 [0,1]：{sample['name']} min={lo} max={hi}"
        )
    x = img.unsqueeze(0).to(base.device, dtype=torch.float32)
    x = (x - mean) / std
    tensors = backbone.get_intermediate_layers(
        x, n=LAYERS, reshape=True, norm=True
    )
    if len(tensors) != 4:
        raise RuntimeError("DINOv3 中间层返回数量不是 4")
    feat = torch.stack([t[0] for t in tensors], dim=0)
    if feat.shape != FEATURE_SHAPE or not torch.isfinite(feat).all():
        raise RuntimeError(f"特征形状或数值异常：{sample['name']} {feat.shape}")
    feat_np = feat.to(dtype=torch.float16).cpu().numpy()
    mask_np = (mask.detach().cpu().numpy() >= 0.5).astype(np.uint8)
    if not mask_np.any():
        raise RuntimeError(f"测试/验证图片掩码全空：{sample['name']}")
    return feat_np, mask_np, sample["name"]


@torch.inference_mode()
def val_feature_parity(ds, lookup, backbone, mean, std):
    """Compare real-time DINOv3 extraction to OLD validation cache, no Test."""
    features, masks, cached_names = diag.read_cache("val")
    # The predeclared sample indices deliberately cover different cache positions.
    probes = (0, len(cached_names)//2, len(cached_names)-1)
    print("先检查 Val 旧缓存与实时提取的特征一致性：", probes)
    for pos in probes:
        filename = cached_names[pos]
        extracted, label, actual_name = extract_one(
            ds, lookup[filename], backbone, mean, std
        )
        if filename != actual_name:
            raise RuntimeError(f"Val 样本映射错位：{filename}/{actual_name}")
        if not np.array_equal(label, np.asarray(masks[pos])):
            raise RuntimeError(f"Val 原始掩码与缓存掩码不同：{filename}")
        ref = np.asarray(features[pos], dtype=np.float32)
        now = np.asarray(extracted, dtype=np.float32)
        scale = max(float(np.linalg.norm(ref.ravel())), 1e-12)
        rel_error = float(np.linalg.norm((now - ref).ravel()) / scale)
        print(f"  Val probe {pos:3d}: relative feature L2 = {rel_error:.6g}")
        if rel_error > 0.01:
            raise RuntimeError(
                f"实时特征与验证缓存不一致：{filename}，相对误差 "
                f"{rel_error:.6g} > 0.01。停止，避免错误测试。"
            )
    print("验证集特征一致性检查通过；现在才允许读取 Test。")


def write_csv(path, rows):
    if not rows:
        raise RuntimeError(f"没有可写入的记录：{path}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def make_groups(rows_by_method):
    result = []
    for method in METHODS:
        rows = rows_by_method[method]
        for dimension in ("overall", "area_group", "filename_type", "S_x_area"):
            buckets = defaultdict(list)
            for row in rows:
                if dimension == "overall":
                    key = "all"
                elif dimension == "area_group":
                    key = row["area_group"]
                elif dimension == "filename_type":
                    key = row["filename_type"]
                else:
                    if row["filename_type"] != "S":
                        continue
                    key = row["area_group"]
                buckets[key].append(row)
            for key, group in sorted(buckets.items()):
                result.append({
                    "method": method,
                    "dimension": dimension,
                    "group": key,
                    **ensemble.summarize(group),
                })
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", required=True, choices=("final",),
        help="明确批准使用固定方案执行一次最终测试"
    )
    args = parser.parse_args()
    assert args.mode == "final"

    print("=== 最终测试：冻结 DINOv3 + Baseline/HFlip 等权概率融合 ===")
    print("固定融合比例 50:50；固定阈值 0.5；使用全部 Test 378 张。")
    print("不训练、不修改模型、不删候选图片、不针对测试集调参。")

    fixed, splits = check_frozen_protocol()
    ds, lookup = load_dataset(splits)
    backbone = load_backbone()
    model_baseline = ensemble.load_model(ensemble.BASELINE_PATH)
    model_hflip = ensemble.load_model(ensemble.HFLIP_PATH)
    model_baseline.eval()
    model_hflip.eval()
    mean = torch.tensor(
        [0.485, 0.456, 0.406], device=base.device, dtype=torch.float32
    ).view(1, 3, 1, 1)
    std = torch.tensor(
        [0.229, 0.224, 0.225], device=base.device, dtype=torch.float32
    ).view(1, 3, 1, 1)

    # Ensure feature preprocessing matches historical validation BEFORE Test.
    val_feature_parity(ds, lookup, backbone, mean, std)

    # Prevent accidental repeat evaluations: create a NEW output folder
    # before any test GT/image is loaded. Never overwrite existing results.
    OUTPUT.mkdir(parents=True, exist_ok=False)
    metadata = {
        "status": "IN_PROGRESS",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_protocol_source": str(FROZEN_PROTOCOL),
        "frozen_protocol_sha256": file_sha256(FROZEN_PROTOCOL),
        "model_weights_sha256": fixed["weights_sha256"],
        "split_sha256": fixed["split_sha256"],
        "test_count": EXPECTED["test"],
        "backbone": "DINOv3 ViT-S/16 frozen",
        "layers": LAYERS,
        "resolution": SIZE,
        "fusion": "(sigmoid(Baseline)+sigmoid(HFlip))*0.5",
        "threshold": THRESHOLD,
        "batch_size_decoder": BATCH_SIZE,
        "validation_selection_f1": fixed.get("reference_val_micro_f1", {}),
        "test_used_for_tuning": False,
        "source_independence": (
            "Old cross-split dHash candidates remain unreviewed. "
            "Report this limitation; do NOT claim a strictly source-independent test."
        ),
    }
    snapshot = OUTPUT / "protocol_snapshot.json"
    snapshot.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    rows_by_method = {m: [] for m in METHODS}
    test_names = splits["test"]
    print("开始最终 Test 推理...", flush=True)
    for start in range(0, len(test_names), BATCH_SIZE):
        names = test_names[start:start+BATCH_SIZE]
        f_batch, y_batch = [], []
        for name in names:
            feature, mask, actual = extract_one(
                ds, lookup[name], backbone, mean, std
            )
            if actual != name:
                raise RuntimeError(f"测试样本对应错误：{name}/{actual}")
            f_batch.append(feature)
            y_batch.append(mask)

        # Use the SAME load_batch and decoder batch size as existing Val script.
        features, targets = base.load_batch(
            np.stack(f_batch), np.stack(y_batch),
            np.arange(len(names), dtype=np.int64)
        )
        pb = torch.sigmoid(model_baseline(features))
        ph = torch.sigmoid(model_hflip(features))
        pf = (pb + ph) * 0.5
        if pb.shape != targets.shape or ph.shape != targets.shape:
            raise RuntimeError("Decoder 输出与测试掩码尺寸不同")
        if not (torch.isfinite(pb).all() and torch.isfinite(ph).all()
                and torch.isfinite(pf).all()):
            raise RuntimeError("Test 预测存在 NaN/Inf")
        predictions = {
            "Baseline": pb >= THRESHOLD,
            "HFlip": ph >= THRESHOLD,
            "Ensemble50_50": pf >= THRESHOLD,
        }
        true = targets >= 0.5
        for j, name in enumerate(names):
            gt = true[j, 0]
            for method in METHODS:
                rows_by_method[method].append(
                    ensemble.one_image_row(
                        method, name, gt, predictions[method][j, 0]
                    )
                )
        print(f"  Test: {min(start+BATCH_SIZE,len(test_names))}/"
              f"{len(test_names)}", flush=True)

    for method in METHODS:
        observed = [r["name"] for r in rows_by_method[method]]
        if observed != test_names:
            raise RuntimeError(f"{method} 结果样本顺序或集合不匹配")
    overall = {
        method: ensemble.summarize(rows_by_method[method])
        for method in METHODS
    }
    groups = make_groups(rows_by_method)

    summary = {
        "split": "test",
        "test_count": len(test_names),
        "fixed_threshold": THRESHOLD,
        "fixed_ensemble_weights": [0.5, 0.5],
        "checkpoint_paths": {
            "Baseline": str(ensemble.BASELINE_PATH),
            "HFlip": str(ensemble.HFLIP_PATH),
        },
        "overall": overall,
        "difference_ensemble_minus_baseline": (
            overall["Ensemble50_50"]["micro_f1"] -
            overall["Baseline"]["micro_f1"]
        ),
        "difference_ensemble_minus_hflip": (
            overall["Ensemble50_50"]["micro_f1"] -
            overall["HFlip"]["micro_f1"]
        ),
        "source_independence_warning": (
            "Prior audit flagged 79 cross-split similarity candidates, "
            "including 25 unique Test filenames. They were not removed "
            "or adjudicated. Independent-source claims are not warranted."
        ),
        "test_tuning_performed": False,
    }

    write_csv(OUTPUT/"test_per_image.csv", [
        row for method in METHODS for row in rows_by_method[method]
    ])
    write_csv(OUTPUT/"test_group_comparison.csv", groups)
    (OUTPUT/"test_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "=== FIXED FINAL TEST / 378 CASIA2 tampered images ===",
        "Weights locked via SHA256; DINOv3 frozen; equal probability average;",
        "Threshold=0.5, Decoder Batch=8. No Test tuning or data removal.",
        "",
    ]
    for method in METHODS:
        r = overall[method]
        lines.append(
            f"{method:16s} | n={r['n']:3d} | "
            f"Micro-F1={r['micro_f1']:.4f} | "
            f"Micro-IoU={r['micro_iou']:.4f} | "
            f"Precision={r['micro_precision']:.4f} | "
            f"Recall={r['micro_recall']:.4f} | "
            f"Macro-F1={r['macro_f1']:.4f}"
        )
    lines.extend([
        "",
        f"Ensemble - Baseline Micro-F1: "
        f"{summary['difference_ensemble_minus_baseline']:+.4f}",
        f"Ensemble - HFlip Micro-F1: "
        f"{summary['difference_ensemble_minus_hflip']:+.4f}",
        "",
        "Test area groups (Micro-F1):",
    ])
    for area in AREAS:
        subset = [
            row for row in groups
            if row["dimension"] == "area_group" and row["group"] == area
        ]
        vals = {row["method"]: row for row in subset}
        if all(k in vals for k in METHODS):
            lines.append(
                f"{area:6s} n={vals['Baseline']['n']:3d} | "
                f"B={vals['Baseline']['micro_f1']:.4f} | "
                f"H={vals['HFlip']['micro_f1']:.4f} | "
                f"Ensemble={vals['Ensemble50_50']['micro_f1']:.4f}"
            )
    lines.extend([
        "",
        "IMPORTANT LIMITATION:",
        "  Historical dHash audit had 79 cross-split visual-similarity pairs,",
        "  involving 25 Test images; their source relationships are unverified.",
        "  No items were excluded; report this limitation alongside Test metrics.",
        "  Do not use Test metrics to change the model, threshold or ensemble.",
    ])
    (OUTPUT/"summary.txt").write_text(
        "\n".join(lines)+"\n", encoding="utf-8"
    )
    metadata["status"] = "COMPLETE"
    metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
    snapshot.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n".join(lines))
    print(f"\n测试完成。结果：{OUTPUT}")


if __name__ == "__main__":
    main()
