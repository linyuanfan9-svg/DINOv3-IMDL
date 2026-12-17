# 仅检查训练集和验证集的篡改掩码面积分布，不会重新训练。
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "feature_cache"
BINS = [
    ("空掩码 0%", 0, 1e-12),
    ("(0%, 1%)", 1e-12, 0.01),
    ("[1%, 5%)", 0.01, 0.05),
    ("[5%, 20%)", 0.05, 0.20),
    ("[20%, 60%)", 0.20, 0.60),
    ("[60%, 100%]", 0.60, 1.00001)
]

def report(split):
    meta = json.loads((CACHE / f"{split}_meta.json").read_text(encoding="utf-8"))
    masks = np.load(CACHE / f"{split}_masks.npy", mmap_mode="r")
    names = meta["names"]
    if masks.shape != (len(names), 1, 256, 256):
        raise RuntimeError(f"{split} 掩码数量或尺寸不匹配: {masks.shape}")

    areas = np.empty(len(names), dtype=np.float64)
    for start in range(0, len(names), 64):
        end = min(start + 64, len(names))
        chunk = np.asarray(masks[start:end])
        areas[start:end] = np.count_nonzero(chunk >= 0.5, axis=(1, 2, 3)) / (256 * 256)

    print(f"\n===== {split.upper()} ({len(names)} 张) =====")
    print(f"整体篡改像素比例: {areas.mean():.2%}")
    print(f"单图篡改面积中位数: {np.median(areas):.2%}")
    print(f"单图面积10%/90%分位: {np.quantile(areas, 0.1):.2%} / {np.quantile(areas, 0.9):.2%}")
    for label, lo, hi in BINS:
        n = int(np.count_nonzero((areas >= lo) & (areas < hi)))
        print(f"{label:13} {n:4} 张 ({n / len(areas):.1%})")

if __name__ == "__main__":
    report("train")
    report("val")
