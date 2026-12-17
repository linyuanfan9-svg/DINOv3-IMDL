"""
HighRes 分面积区间 F1 诊断。
只加载保存的最佳权重并做推理，不进行反向传播或模型训练。
与 train_highres.py 共用数据加载、阈值和模型，保持评估口径一致。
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
from train_highres import DATA, IMAGE_SIZE, CKPT_DIR, RESULT_DIR, THRESHOLD
from train_highres import CachedFusionDataset, move_batch

# 按真实掩码面积分组，边界与 check_mask_distribution.py 一致
AREA_BINS = [
    ("0%-1%", 0.0, 0.01),
    ("1%-5%", 0.01, 0.05),
    ("5%-20%", 0.05, 0.20),
    ("20%-60%", 0.20, 0.60),
    ("60%-100%", 0.60, 1.000001),
]
BATCH_SIZE = 4


def empty_stats():
    return dict(count=0, tp=0, fp=0, fn=0, macro_sum=0.0,
                gt_pixels=0, pred_pixels=0)


@torch.inference_mode()
def evaluate_by_area(model, dataset, device, split):
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    model.eval()
    groups = [empty_stats() for _ in AREA_BINS]
    total = empty_stats()

    print(f"正在检查 {split}: {len(dataset)} 张", flush=True)

    for batch_id, batch in enumerate(loader, 1):
        images, features, target = move_batch(batch, device)
        logits = model(images, features)
        pred = torch.sigmoid(logits) >= THRESHOLD
        gt = target >= 0.5

        dims = (1, 2, 3)
        tp = (pred & gt).sum(dims).cpu().numpy().astype(np.int64)
        fp = (pred & ~gt).sum(dims).cpu().numpy().astype(np.int64)
        fn = (~pred & gt).sum(dims).cpu().numpy().astype(np.int64)
        gt_count = gt.sum(dims).cpu().numpy().astype(np.int64)
        pred_count = pred.sum(dims).cpu().numpy().astype(np.int64)

        for i in range(len(tp)):
            ratio = float(gt_count[i]) / (IMAGE_SIZE * IMAGE_SIZE)
            group_index = next(
                (j for j, (_label, low, high) in enumerate(AREA_BINS)
                 if low <= ratio < high),
                None
            )
            if group_index is None:
                raise ValueError(f"异常的掩码面积比例: {ratio}")

            denom = int(2 * tp[i] + fp[i] + fn[i])
            f1 = (2 * int(tp[i]) / denom) if denom else 1.0

            for stats in (groups[group_index], total):
                stats["count"] += 1
                stats["tp"] += int(tp[i])
                stats["fp"] += int(fp[i])
                stats["fn"] += int(fn[i])
                stats["gt_pixels"] += int(gt_count[i])
                stats["pred_pixels"] += int(pred_count[i])
                stats["macro_sum"] += f1

        if batch_id % 200 == 0 or batch_id == len(loader):
            print(f"  {split}: {batch_id}/{len(loader)} Batch", flush=True)

    output = []
    for label, stats in [*zip([x[0] for x in AREA_BINS], groups), ("ALL", total)]:
        n = stats["count"]
        tp, fp, fn = stats["tp"], stats["fp"], stats["fn"]
        f1_denom = 2 * tp + fp + fn
        iou_denom = tp + fp + fn
        output.append({
            "split": split,
            "area_group": label,
            "images": n,
            "micro_f1": 2 * tp / f1_denom if f1_denom else float("nan"),
            "micro_iou": tp / iou_denom if iou_denom else float("nan"),
            "macro_f1": stats["macro_sum"] / n if n else float("nan"),
            "gt_pixel_ratio": stats["gt_pixels"] / (n * IMAGE_SIZE**2) if n else float("nan"),
            "pred_pixel_ratio": stats["pred_pixels"] / (n * IMAGE_SIZE**2) if n else float("nan"),
        })
    return output


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = CKPT_DIR / "highres_best.pth"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"找不到最佳模型: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if checkpoint.get("debug", False):
        raise RuntimeError("当前载入的是 DEBUG 权重，不能用于正式对比")

    model = HighResFusionModel().to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    print(f"设备: {device} | HighRes 最佳 Epoch: {checkpoint['epoch']}")

    base = CASIA2Dataset(DATA, image_size=IMAGE_SIZE)
    rows = []
    for split in ("train", "val"):
        dataset = CachedFusionDataset(base, split, limit=0)
        result = evaluate_by_area(model, dataset, device, split)
        rows.extend(result)
        print(f"\n=== {split.upper()} ===")
        print(f"{'Area group':12} {'Count':>7} {'Micro-F1':>10} {'Macro-F1':>10} {'Micro-IoU':>10}")
        for r in result:
            print(f"{r['area_group']:12} {r['images']:7} "
                  f"{r['micro_f1']:10.4f} {r['macro_f1']:10.4f} "
                  f"{r['micro_iou']:10.4f}")
        print()

    out_path = RESULT_DIR / "highres_area_f1.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("分面积 F1 结果保存至:", out_path)
    print("仅评估已保存模型，未修改任何模型权重或训练参数。")


if __name__ == "__main__":
    main()
