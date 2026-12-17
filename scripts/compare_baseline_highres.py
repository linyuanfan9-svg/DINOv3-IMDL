"""
Baseline vs HighRes: 同一验证集、同一阈值下的篡改面积分组对比。
只推理，不训练，不修改模型权重，不使用 test.txt。
依赖已有 scripts/train_baseline.py、scripts/train_highres.py 和 models/highres_fusion.py。
"""
from pathlib import Path
import sys
import csv

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.dataset import CASIA2Dataset
from models.highres_fusion import HighResFusionModel
from train_baseline import SimpleDecoder
from train_highres import (
    DATA, IMAGE_SIZE, CKPT_DIR, RESULT_DIR, THRESHOLD,
    CachedFusionDataset, move_batch,
)

BATCH_SIZE = 4

# 与之前的 check_highres_area_f1.py 采用相同的面积分组。
AREA_GROUPS = [
    ("0%-1%", 0.0, 0.01),
    ("1%-5%", 0.01, 0.05),
    ("5%-20%", 0.05, 0.20),
    ("20%-60%", 0.20, 0.60),
    ("60%-100%", 0.60, 1.000001),
]


def area_group(ratio):
    for label, low, high in AREA_GROUPS:
        if low <= ratio < high:
            return label
    raise ValueError(f"掩码面积比例异常: {ratio}")


def make_counter():
    return {"count": 0, "tp": 0, "fp": 0, "fn": 0, "macro_sum": 0.0}


def add_sample(counter, tp, fp, fn):
    tp, fp, fn = int(tp), int(fp), int(fn)
    denom = 2 * tp + fp + fn
    f1 = (2 * tp / denom) if denom else 1.0

    counter["count"] += 1
    counter["tp"] += tp
    counter["fp"] += fp
    counter["fn"] += fn
    counter["macro_sum"] += f1
    return f1


def micro_f1(counter):
    tp, fp, fn = counter["tp"], counter["fp"], counter["fn"]
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom else float("nan")


def micro_iou(counter):
    tp, fp, fn = counter["tp"], counter["fp"], counter["fn"]
    denom = tp + fp + fn
    return (tp / denom) if denom else float("nan")


def macro_f1(counter):
    return counter["macro_sum"] / counter["count"] if counter["count"] else float("nan")


def load_models(device):
    baseline_path = CKPT_DIR / "baseline_best.pth"
    highres_path = CKPT_DIR / "highres_best.pth"

    for path in (baseline_path, highres_path):
        if not path.is_file():
            raise FileNotFoundError(f"缺少已训练的权重文件: {path}")

    baseline_ckpt = torch.load(
        baseline_path, map_location="cpu", weights_only=True
    )
    highres_ckpt = torch.load(
        highres_path, map_location="cpu", weights_only=True
    )

    # 不要把原来的 512 张 baseline_debug 权重拿来对比。
    for name, ckpt in (("Baseline", baseline_ckpt), ("HighRes", highres_ckpt)):
        count = ckpt.get("train_count")
        if count is not None and count != 4363:
            raise RuntimeError(
                f"{name} 权重训练样本数为 {count}，不是预期的 4363；"
                "请核对是否载入了完整训练权重"
            )
        val_count = ckpt.get("val_count")
        if val_count is not None and val_count != 382:
            raise RuntimeError(f"{name} 权重的验证集数量为 {val_count}，请先核对")

    if highres_ckpt.get("debug", False):
        raise RuntimeError("HighRes 权重属于 DEBUG 实验，不能用于正式比较")

    baseline = SimpleDecoder().to(device)
    baseline.load_state_dict(baseline_ckpt["decoder"])
    baseline.eval()

    highres = HighResFusionModel().to(device)
    highres.load_state_dict(highres_ckpt["model"])
    highres.eval()

    print(f"Baseline 最佳 Epoch: {baseline_ckpt.get('epoch', '未知')}")
    print(f"HighRes 最佳 Epoch: {highres_ckpt.get('epoch', '未知')}")
    print(f"评价阈值: {THRESHOLD}")
    return baseline, highres


@torch.inference_mode()
def compare_val(baseline, highres, dataset, device):
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=(device.type == "cuda"),
    )

    groups = ["ALL"] + [item[0] for item in AREA_GROUPS]
    stats = {
        model_name: {group: make_counter() for group in groups}
        for model_name in ("Baseline", "HighRes")
    }
    per_image = []
    sample_index = 0

    for batch_index, batch in enumerate(loader, start=1):
        images, features, gt_float = move_batch(batch, device)
        gt = gt_float >= 0.5

        pred_baseline = torch.sigmoid(baseline(features)) >= THRESHOLD
        pred_highres = torch.sigmoid(highres(images, features)) >= THRESHOLD

        gt_counts = gt.sum(dim=(1, 2, 3)).cpu().numpy()
        scores = {}
        for key, pred in (("Baseline", pred_baseline), ("HighRes", pred_highres)):
            tp = (pred & gt).sum(dim=(1, 2, 3)).cpu().numpy()
            fp = (pred & ~gt).sum(dim=(1, 2, 3)).cpu().numpy()
            fn = (~pred & gt).sum(dim=(1, 2, 3)).cpu().numpy()
            scores[key] = (tp, fp, fn)

        for j in range(images.size(0)):
            pos = dataset.positions[sample_index]
            name = dataset.names[pos]
            sample_index += 1

            ratio = float(gt_counts[j]) / (IMAGE_SIZE * IMAGE_SIZE)
            group = area_group(ratio)
            image_result = {
                "filename": name,
                "area_group": group,
                "mask_area_ratio": round(ratio, 8),
            }

            for key in ("Baseline", "HighRes"):
                tp, fp, fn = [int(v[j]) for v in scores[key]]
                f1 = add_sample(stats[key][group], tp, fp, fn)
                add_sample(stats[key]["ALL"], tp, fp, fn)
                image_result[f"{key.lower()}_f1"] = round(f1, 6)
                denom = tp + fp + fn
                image_result[f"{key.lower()}_iou"] = round(
                    tp / denom if denom else 1.0, 6
                )

            image_result["highres_minus_baseline_f1"] = round(
                image_result["highres_f1"] - image_result["baseline_f1"], 6
            )
            per_image.append(image_result)

        if batch_index % 20 == 0 or batch_index == len(loader):
            print(f"验证进度: {batch_index}/{len(loader)} Batch", flush=True)

    return stats, per_image


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备:", device)
    print("本次只检查 val 验证集，绝不读取 test 测试集")

    baseline, highres = load_models(device)

    base = CASIA2Dataset(DATA, image_size=IMAGE_SIZE)
    val_ds = CachedFusionDataset(base, "val", limit=0)
    print(f"验证图片: {len(val_ds)} 张")

    stats, per_image = compare_val(baseline, highres, val_ds, device)

    rows = []
    print()
    print(
        f"{'面积分组':12} {'数量':>5} {'Baseline F1':>12} "
        f"{'HighRes F1':>11} {'差值':>9}"
    )
    for label in [x[0] for x in AREA_GROUPS] + ["ALL"]:
        b = stats["Baseline"][label]
        h = stats["HighRes"][label]
        assert b["count"] == h["count"]
        b_f1 = micro_f1(b)
        h_f1 = micro_f1(h)
        delta = h_f1 - b_f1
        print(
            f"{label:12} {b['count']:5d} {b_f1:12.4f} "
            f"{h_f1:11.4f} {delta:+9.4f}"
        )
        rows.append({
            "area_group": label,
            "images": b["count"],
            "baseline_micro_f1": b_f1,
            "highres_micro_f1": h_f1,
            "highres_minus_baseline": delta,
            "baseline_macro_f1": macro_f1(b),
            "highres_macro_f1": macro_f1(h),
            "baseline_micro_iou": micro_iou(b),
            "highres_micro_iou": micro_iou(h),
        })

    improved = sum(r["highres_minus_baseline_f1"] > 1e-6 for r in per_image)
    worsened = sum(r["highres_minus_baseline_f1"] < -1e-6 for r in per_image)
    tied = len(per_image) - improved - worsened
    print(
        f"\n按单张图片 F1 比较：HighRes 更好 {improved} 张，"
        f"更差 {worsened} 张，几乎相同 {tied} 张"
    )

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    group_path = RESULT_DIR / "baseline_vs_highres_area.csv"
    image_path = RESULT_DIR / "baseline_vs_highres_per_image.csv"

    with group_path.open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with image_path.open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(per_image[0].keys()))
        writer.writeheader()
        writer.writerows(per_image)

    print("面积分组对比保存至:", group_path)
    print("逐张图片对比保存至:", image_path)
    print("分析完成！没有训练或修改模型。")


if __name__ == "__main__":
    main()
