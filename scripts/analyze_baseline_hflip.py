"""
比较 DINOv3 Baseline 与水平翻转增强 (HFlip) 的泛化效果。

不重新训练模型，不提取 DINOv3 特征，不使用 test.txt。
会在同一训练集原图及同一验证集上比较：
1) 验证集不同阈值的 Micro-F1（同样的阈值候选）
2) 验证集不同篡改面积组的 Micro-F1、Macro-F1 (阈值=0.5)
3) 训练集原图 vs 验证集的 Micro-F1 (阈值=0.5)

依赖与 train_baseline.py 同处 scripts 目录。
"""
from pathlib import Path
import sys
import csv
import json

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import train_baseline as baseline

CACHE_DIR = ROOT / "data" / "feature_cache"
CKPT_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"
SPLITS_DIR = ROOT / "data" / "splits"

BATCH_SIZE = 8
THRESHOLDS = [0.10, 0.20, 0.30, 0.35, 0.40, 0.45, 0.50,
              0.55, 0.60, 0.65, 0.70, 0.80, 0.90]
AREA_LABELS = ["<1%", "1%-5%", "5%-20%", ">=20%"]

THRESHOLD_CSV = RESULT_DIR / "hflip_analysis_thresholds.csv"
AREA_CSV = RESULT_DIR / "hflip_analysis_by_area.csv"
SUMMARY_TXT = RESULT_DIR / "hflip_analysis_summary.txt"


def open_verified_cache(split):
    """校验缓存样本名称与 train.txt / val.txt 一致。"""
    mpath = CACHE_DIR / f"{split}_meta.json"
    fpath = CACHE_DIR / f"{split}_features.npy"
    ypath = CACHE_DIR / f"{split}_masks.npy"
    spath = SPLITS_DIR / f"{split}.txt"
    for path in (mpath, fpath, ypath, spath):
        if not path.is_file():
            raise FileNotFoundError(f"缺少必要文件: {path}")

    meta = json.loads(mpath.read_text(encoding="utf-8"))
    names = meta.get("names")
    expected = [s.strip() for s in
                spath.read_text(encoding="utf-8-sig").splitlines()
                if s.strip()]

    if not isinstance(names, list) or not names:
        raise RuntimeError(f"{split} 缓存元数据缺少 names")
    if (len(names) != len(set(names))
            or len(expected) != len(set(expected))
            or set(names) != set(expected)):
        raise RuntimeError(f"{split} 缓存中的文件名与划分文件不一致")
    if meta.get("image_size") != 256:
        raise RuntimeError(f"{split} 图像尺寸不是 256")

    features = np.load(fpath, mmap_mode="r")
    masks = np.load(ypath, mmap_mode="r")
    if features.shape != (len(names), 4, 384, 16, 16):
        raise RuntimeError(f"{split} 特征尺寸异常: {features.shape}")
    if masks.shape != (len(names), 1, 256, 256):
        raise RuntimeError(f"{split} 掩码尺寸异常: {masks.shape}")
    return features, masks, names


def load_decoder(file_path):
    if not file_path.is_file():
        raise FileNotFoundError(f"找不到模型文件: {file_path}")
    checkpoint = torch.load(
        file_path, map_location="cpu", weights_only=True
    )
    if "decoder" not in checkpoint:
        raise RuntimeError(
            f"检查点缺少 'decoder' 权重: {file_path}"
        )
    model = baseline.SimpleDecoder().to(baseline.device)
    model.load_state_dict(checkpoint["decoder"], strict=True)
    model.eval()
    return model, checkpoint


def get_area_groups(masks):
    """基于真实掩码计算篡改面积比例，结果是 0,1,2,3。"""
    ratios = np.empty(len(masks), dtype=np.float64)
    for start in range(0, len(masks), 64):
        end = min(start + 64, len(masks))
        block = np.asarray(masks[start:end])
        ratios[start:end] = (
            np.count_nonzero(block >= 0.5, axis=(1, 2, 3))
            / (256.0 * 256.0)
        )
    return np.searchsorted([0.01, 0.05, 0.20], ratios, side="right")


@torch.inference_mode()
def evaluate_val(model, features_np, masks_np, groups):
    """一次前向传播，同时统计所有阈值和 0.5 下的面积分组。"""
    model.eval()
    n = len(features_np)
    dev = baseline.device
    thresholds = torch.tensor(
        THRESHOLDS, dtype=torch.float32, device=dev
    ).view(-1, 1, 1, 1, 1)

    global_tp = np.zeros(len(THRESHOLDS), dtype=np.int64)
    global_fp = np.zeros(len(THRESHOLDS), dtype=np.int64)
    global_fn = np.zeros(len(THRESHOLDS), dtype=np.int64)

    area_tp = np.zeros(4, dtype=np.int64)
    area_fp = np.zeros(4, dtype=np.int64)
    area_fn = np.zeros(4, dtype=np.int64)
    area_macro_sum = np.zeros(4, dtype=np.float64)
    area_counts = np.zeros(4, dtype=np.int64)

    for start in range(0, n, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n)
        ids = np.arange(start, end)
        features, target = baseline.load_batch(features_np, masks_np, ids)
        prob = torch.sigmoid(model(features))  # [B, 1, 256, 256]
        gt = target >= 0.5

        p = prob.unsqueeze(0) >= thresholds
        y = gt.unsqueeze(0)
        reduce_dims = (1, 2, 3, 4)
        global_tp += (p & y).sum(dim=reduce_dims).cpu().numpy()
        global_fp += (p & ~y).sum(dim=reduce_dims).cpu().numpy()
        global_fn += (~p & y).sum(dim=reduce_dims).cpu().numpy()

        pred = prob >= 0.5
        dims = (1, 2, 3)
        tp_image = (pred & gt).sum(dim=dims).cpu().numpy()
        fp_image = (pred & ~gt).sum(dim=dims).cpu().numpy()
        fn_image = (~pred & gt).sum(dim=dims).cpu().numpy()
        denom = 2 * tp_image + fp_image + fn_image
        f1_image = np.divide(
            2 * tp_image, denom,
            out=np.ones(len(ids), dtype=np.float64),
            where=denom > 0
        )
        batch_groups = groups[start:end]
        for g in range(4):
            subset = batch_groups == g
            if np.any(subset):
                area_tp[g] += int(tp_image[subset].sum())
                area_fp[g] += int(fp_image[subset].sum())
                area_fn[g] += int(fn_image[subset].sum())
                area_macro_sum[g] += float(f1_image[subset].sum())
                area_counts[g] += int(subset.sum())

    sweep = []
    for i, thr in enumerate(THRESHOLDS):
        tp = int(global_tp[i])
        fp = int(global_fp[i])
        fn = int(global_fn[i])
        sweep.append({
            "threshold": thr,
            "micro_f1": 2 * tp / (2 * tp + fp + fn + 1e-8),
            "micro_iou": tp / (tp + fp + fn + 1e-8),
        })

    by_area = []
    for g, label in enumerate(AREA_LABELS):
        tp = int(area_tp[g])
        fp = int(area_fp[g])
        fn = int(area_fn[g])
        by_area.append({
            "group": label,
            "count": int(area_counts[g]),
            "micro_f1": 2 * tp / (2 * tp + fp + fn + 1e-8),
            "micro_iou": tp / (tp + fp + fn + 1e-8),
            "macro_f1": (
                area_macro_sum[g] / area_counts[g]
                if area_counts[g] else float("nan")
            )
        })
    return sweep, by_area


@torch.inference_mode()
def evaluate_train_raw(model, features_np, masks_np):
    """只评价原始训练图片（不是翻转视图），便于两模型公平比较。"""
    model.eval()
    tp = fp = fn = 0
    n = len(features_np)
    for start in range(0, n, BATCH_SIZE):
        ids = np.arange(start, min(start + BATCH_SIZE, n))
        features, target = baseline.load_batch(features_np, masks_np, ids)
        pred = torch.sigmoid(model(features)) >= 0.5
        gt = target >= 0.5
        tp += int((pred & gt).sum().item())
        fp += int((pred & ~gt).sum().item())
        fn += int((~pred & gt).sum().item())
        if (start + BATCH_SIZE) % 800 == 0:
            print(
                f"  训练集原图评价: {min(start+BATCH_SIZE,n)}/{n}",
                flush=True
            )
    return 2 * tp / (2 * tp + fp + fn + 1e-8)


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    print("设备:", baseline.device)
    print("只分析已保存模型，不训练、不重新提取特征、不使用测试集。")
    train_f, train_m, train_names = open_verified_cache("train")
    val_f, val_m, val_names = open_verified_cache("val")
    if len(train_names) != 4363 or len(val_names) != 382:
        raise RuntimeError(
            f"数据数量异常: 训练 {len(train_names)}, 验证 {len(val_names)}"
        )
    if set(train_names) & set(val_names):
        raise RuntimeError("训练集与验证集的文件名有重复")

    groups = get_area_groups(val_m)
    print("验证集面积分布:", {
        AREA_LABELS[i]: int((groups == i).sum()) for i in range(4)
    })

    configs = [
        ("Baseline", CKPT_DIR / "baseline_best.pth"),
        ("HFlip", CKPT_DIR / "baseline_hflip_best.pth"),
    ]
    results = {}

    for name, checkpoint_file in configs:
        print("=" * 60)
        print(f"分析模型: {name}", flush=True)
        model, checkpoint = load_decoder(checkpoint_file)

        sweep, areas = evaluate_val(model, val_f, val_m, groups)
        val05 = next(r["micro_f1"] for r in sweep
                     if abs(r["threshold"] - 0.5) < 1e-8)
        best_thr = max(sweep, key=lambda x: x["micro_f1"])
        print(
            f"验证 F1@0.5={val05:.4f} | "
            f"验证扫阈值最佳 F1={best_thr['micro_f1']:.4f} "
            f"(阈值={best_thr['threshold']:.2f})",
            flush=True
        )
        print("正在评价原始训练集上的 F1 ...", flush=True)
        train05 = evaluate_train_raw(model, train_f, train_m)
        print(
            f"训练原图 F1@0.5={train05:.4f} | "
            f"训练-验证差距={train05-val05:.4f}",
            flush=True
        )
        results[name] = {
            "sweep": sweep,
            "areas": areas,
            "val05": val05,
            "train05": train05,
            "best_thr": best_thr,
            "epoch": checkpoint.get("epoch"),
        }
        del model
        if baseline.device.type == "cuda":
            torch.cuda.empty_cache()

    base = results["Baseline"]
    flip = results["HFlip"]

    write_csv(
        THRESHOLD_CSV,
        ["threshold", "baseline_micro_f1", "hflip_micro_f1",
         "hflip_minus_baseline"],
        [
            [
                a["threshold"], a["micro_f1"], b["micro_f1"],
                b["micro_f1"] - a["micro_f1"]
            ]
            for a, b in zip(base["sweep"], flip["sweep"])
        ]
    )

    write_csv(
        AREA_CSV,
        ["mask_area", "val_images", "baseline_micro_f1",
         "hflip_micro_f1", "delta_micro_f1",
         "baseline_macro_f1", "hflip_macro_f1"],
        [
            [
                a["group"], a["count"], a["micro_f1"], b["micro_f1"],
                b["micro_f1"] - a["micro_f1"],
                a["macro_f1"], b["macro_f1"],
            ]
            for a, b in zip(base["areas"], flip["areas"])
        ]
    )

    print("\n" + "=" * 60)
    print("验证集 Micro-F1：不同面积组，统一阈值=0.5")
    print(f"{'面积':>8} {'数量':>5} {'Baseline':>10} {'HFlip':>10} {'变化':>10}")
    for a, b in zip(base["areas"], flip["areas"]):
        print(
            f"{a['group']:>8} {a['count']:>5d} "
            f"{a['micro_f1']:>10.4f} {b['micro_f1']:>10.4f} "
            f"{b['micro_f1']-a['micro_f1']:>+10.4f}"
        )

    print("\n验证集 Micro-F1：阈值扫描")
    print(f"{'阈值':>6} {'Baseline':>10} {'HFlip':>10}")
    for a, b in zip(base["sweep"], flip["sweep"]):
        print(
            f"{a['threshold']:>6.2f} "
            f"{a['micro_f1']:>10.4f} "
            f"{b['micro_f1']:>10.4f}"
        )

    print("\n训练原图/验证集 F1：固定阈值=0.5")
    print(f"{'模型':>10} {'训练F1':>10} {'验证F1':>10} {'差距':>10}")
    for name in ("Baseline", "HFlip"):
        item = results[name]
        print(
            f"{name:>10} {item['train05']:>10.4f} "
            f"{item['val05']:>10.4f} "
            f"{item['train05']-item['val05']:>10.4f}"
        )

    summary_lines = [
        "DINOv3 Baseline vs HFlip analysis",
        "Data: train 4363 (original images), val 382; test not used",
        "All area and train/val comparisons: threshold=0.5",
        "",
    ]
    for name in ("Baseline", "HFlip"):
        item = results[name]
        summary_lines += [
            f"{name}:",
            f"  Best checkpoint epoch: {item['epoch']}",
            f"  Train raw micro-F1@0.5: {item['train05']:.6f}",
            f"  Val micro-F1@0.5: {item['val05']:.6f}",
            f"  Train-val gap: {item['train05']-item['val05']:.6f}",
            f"  Best VAL sweep threshold: {item['best_thr']['threshold']:.2f}",
            f"  Best VAL sweep micro-F1: {item['best_thr']['micro_f1']:.6f}",
            "",
        ]
    summary_lines += [
        "Caution: Sweep best thresholds are chosen on validation, not on test.",
        "A single training run cannot establish statistically robust improvement.",
        "Train F1 evaluates original training views, not augmented HFlip views.",
    ]
    SUMMARY_TXT.write_text(
        "\n".join(summary_lines) + "\n", encoding="utf-8"
    )

    print("\n保存结果：")
    print(THRESHOLD_CSV)
    print(AREA_CSV)
    print(SUMMARY_TXT)
    print("全部分析完成，无需重新训练。")


if __name__ == "__main__":
    main()
