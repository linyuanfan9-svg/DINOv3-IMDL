"""
比较 Baseline 与 HighRes 在不同分割阈值下的验证集 F1。
仅使用 val 数据，不训练、不修改权重、不使用 test 数据。
用于判断当前固定阈值 0.5 是否导致额外漏检。
"""
from pathlib import Path
import sys
import csv

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.dataset import CASIA2Dataset
from train_baseline import SimpleDecoder
from models.highres_fusion import HighResFusionModel
from train_highres import DATA, IMAGE_SIZE, CKPT_DIR, RESULT_DIR, CachedFusionDataset, move_batch

THRESHOLDS = (0.10, 0.20, 0.30, 0.35, 0.40, 0.45, 0.50,
              0.55, 0.60, 0.65, 0.70, 0.80, 0.90)
BATCH_SIZE = 4


def new_counters():
    return {
        name: {
            "all": [[0, 0, 0, 0] for _ in THRESHOLDS],
            "small": [[0, 0, 0, 0] for _ in THRESHOLDS],
            "tiny": [[0, 0, 0, 0] for _ in THRESHOLDS],
        }
        for name in ("Baseline", "HighRes")
    }


def f1(tp, fp, fn):
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom else float("nan")


@torch.inference_mode()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("设备:", device, "| 仅使用验证集 | 不进行训练", flush=True)

    base_ckpt = torch.load(
        CKPT_DIR / "baseline_best.pth", map_location="cpu", weights_only=True
    )
    high_ckpt = torch.load(
        CKPT_DIR / "highres_best.pth", map_location="cpu", weights_only=True
    )
    for label, ckpt in (("Baseline", base_ckpt), ("HighRes", high_ckpt)):
        if ckpt.get("train_count") not in (None, 4363):
            raise RuntimeError(f"{label} 的权重似乎不是完整训练权重")
        if ckpt.get("val_count") not in (None, 382):
            raise RuntimeError(f"{label} 的验证样本数不匹配")
    if high_ckpt.get("debug", False):
        raise RuntimeError("HighRes 权重属于 DEBUG 模式")

    baseline = SimpleDecoder().to(device).eval()
    baseline.load_state_dict(base_ckpt["decoder"])
    highres = HighResFusionModel().to(device).eval()
    highres.load_state_dict(high_ckpt["model"])

    ds = CachedFusionDataset(
        CASIA2Dataset(DATA, image_size=IMAGE_SIZE), "val", limit=0
    )
    loader = DataLoader(
        ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    counters = new_counters()
    print(f"验证样本: {len(ds)} 张 | 阈值个数: {len(THRESHOLDS)}", flush=True)

    for batch_num, batch in enumerate(loader, 1):
        images, features, masks = move_batch(batch, device)
        gt = masks >= 0.5
        gt_pixel_counts = gt.sum(dim=(1, 2, 3))
        area_ratio = gt_pixel_counts.float() / (IMAGE_SIZE * IMAGE_SIZE)
        is_small = area_ratio < 0.05
        is_tiny = area_ratio < 0.01

        outputs = {
            "Baseline": torch.sigmoid(baseline(features)),
            "HighRes": torch.sigmoid(highres(images, features)),
        }
        for model_name, probs in outputs.items():
            for ti, threshold in enumerate(THRESHOLDS):
                pred = probs >= threshold
                tp_i = (pred & gt).sum(dim=(1, 2, 3))
                fp_i = (pred & ~gt).sum(dim=(1, 2, 3))
                fn_i = (~pred & gt).sum(dim=(1, 2, 3))
                pp_i = pred.sum(dim=(1, 2, 3))
                for group, selection in (
                    ("all", torch.ones_like(is_small, dtype=torch.bool)),
                    ("small", is_small),
                    ("tiny", is_tiny),
                ):
                    v = counters[model_name][group][ti]
                    v[0] += int(tp_i[selection].sum().item())
                    v[1] += int(fp_i[selection].sum().item())
                    v[2] += int(fn_i[selection].sum().item())
                    v[3] += int(pp_i[selection].sum().item())

        if batch_num % 20 == 0 or batch_num == len(loader):
            print(f"  已处理 {batch_num}/{len(loader)} Batch", flush=True)

    rows = []
    print("\n阈值      Baseline F1   HighRes F1   Baseline (<5%)   HighRes (<5%)")
    for ti, threshold in enumerate(THRESHOLDS):
        b = counters["Baseline"]["all"][ti]
        h = counters["HighRes"]["all"][ti]
        bs = counters["Baseline"]["small"][ti]
        hs = counters["HighRes"]["small"][ti]
        rb = f1(*b[:3])
        rh = f1(*h[:3])
        rbs = f1(*bs[:3])
        rhs = f1(*hs[:3])
        print(f"{threshold:5.2f}      {rb:10.4f}   {rh:10.4f}       {rbs:10.4f}       {rhs:10.4f}")
        for name in ("Baseline", "HighRes"):
            row = {"model": name, "threshold": threshold}
            for group in ("all", "small", "tiny"):
                tp, fp, fn, pred_pixels = counters[name][group][ti]
                row[f"{group}_micro_f1"] = f1(tp, fp, fn)
                row[f"{group}_tp"] = tp
                row[f"{group}_fp"] = fp
                row[f"{group}_fn"] = fn
                row[f"{group}_pred_pixels"] = pred_pixels
            rows.append(row)

    for name in ("Baseline", "HighRes"):
        candidates = [r for r in rows if r["model"] == name]
        best = max(candidates, key=lambda r: r["all_micro_f1"])
        at_half = next(r for r in candidates if r["threshold"] == 0.5)
        print(
            f"\n{name}: 阈值0.50 F1={at_half['all_micro_f1']:.4f} | "
            f"当前扫描的最佳验证阈值={best['threshold']:.2f}, "
            f"F1={best['all_micro_f1']:.4f}",
            flush=True
        )

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    output = RESULT_DIR / "baseline_highres_threshold_sweep.csv"
    with output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\n结果保存至:", output)
    print("注意：这些阈值是在验证集上选择的，不能当作最终测试集成绩。")
    print("两个模型应使用同一验证集、按同一规则调整阈值后再公平比较。")


if __name__ == "__main__":
    main()
