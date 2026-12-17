"""
用已有 Baseline / HighRes 最佳权重可视化六张典型验证图片：
- HighRes 提升最大的两张
- HighRes 下降最大的两张
- 两模型 F1 都为 0 的两张（不同篡改面积区间）
只推理，不训练、不触碰测试集。
"""
from pathlib import Path
import sys
import csv

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.dataset import CASIA2Dataset
from models.highres_fusion import HighResFusionModel
from train_baseline import SimpleDecoder
from train_highres import DATA, IMAGE_SIZE, CKPT_DIR, RESULT_DIR, THRESHOLD, CachedFusionDataset


def load_cases(csv_path):
    if not csv_path.is_file():
        raise FileNotFoundError(f"请先运行 compare_baseline_highres.py: {csv_path}")

    with csv_path.open("r", newline="", encoding="utf-8-sig") as fp:
        rows = list(csv.DictReader(fp))
    if not rows:
        raise RuntimeError("逐图 CSV 文件为空")

    for row in rows:
        for key in ("baseline_f1", "highres_f1", "mask_area_ratio"):
            row[key] = float(row[key])
        row["delta"] = row["highres_f1"] - row["baseline_f1"]

    gains = sorted(rows, key=lambda row: row["delta"], reverse=True)[:2]
    declines = sorted(rows, key=lambda row: row["delta"])[:2]
    both_zero = [
        row for row in rows
        if row["baseline_f1"] == 0 and row["highres_f1"] == 0
    ]

    # 选两个不同面积区间中掩码较大的例子，以便人工查看。
    def pick_zero(group):
        group_rows = [
            row for row in both_zero if row["area_group"] == group
        ]
        if not group_rows:
            raise RuntimeError(f"没有找到面积区间 {group} 的双模型 F1=0 样本")
        return max(group_rows, key=lambda row: row["mask_area_ratio"])

    cases = (
        [("GAIN", row) for row in gains]
        + [("DECLINE", row) for row in declines]
        + [("BOTH_ZERO", pick_zero("0%-1%")),
           ("BOTH_ZERO", pick_zero("1%-5%"))]
    )
    if len({row["filename"] for _tag, row in cases}) != len(cases):
        raise RuntimeError("可视化案例发生重复，检查 CSV")
    return cases


@torch.inference_mode()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备:", device)
    cases = load_cases(RESULT_DIR / "baseline_vs_highres_per_image.csv")

    baseline_ckpt = torch.load(
        CKPT_DIR / "baseline_best.pth", map_location="cpu", weights_only=True
    )
    highres_ckpt = torch.load(
        CKPT_DIR / "highres_best.pth", map_location="cpu", weights_only=True
    )
    for name, ckpt in (("Baseline", baseline_ckpt), ("HighRes", highres_ckpt)):
        if ckpt.get("train_count") not in (None, 4363):
            raise RuntimeError(f"{name} 不是完整训练集权重")
    if highres_ckpt.get("debug", False):
        raise RuntimeError("HighRes 是调试权重")

    baseline = SimpleDecoder().to(device).eval()
    baseline.load_state_dict(baseline_ckpt["decoder"])
    highres = HighResFusionModel().to(device).eval()
    highres.load_state_dict(highres_ckpt["model"])

    base = CASIA2Dataset(DATA, image_size=IMAGE_SIZE)
    dataset = CachedFusionDataset(base, "val", limit=0)
    index_by_name = {
        dataset.names[pos]: index
        for index, pos in enumerate(dataset.positions)
    }

    row_height = 315
    width = 4 * IMAGE_SIZE
    canvas = Image.new("RGB", (width, len(cases) * row_height), "white")
    draw = ImageDraw.Draw(canvas)

    for row_idx, (tag, record) in enumerate(cases):
        name = record["filename"]
        if name not in index_by_name:
            raise RuntimeError(f"案例图片不在当前验证特征缓存中: {name}")

        image, packed, gt = dataset[index_by_name[name]]
        image_gpu = image.unsqueeze(0).to(device)
        feature_list = [
            packed[k].unsqueeze(0).to(device) for k in range(4)
        ]

        pred_b = (
            torch.sigmoid(baseline(feature_list))[0, 0] >= THRESHOLD
        ).cpu().numpy()
        pred_h = (
            torch.sigmoid(highres(image_gpu, feature_list))[0, 0] >= THRESHOLD
        ).cpu().numpy()

        y = row_idx * row_height
        draw.rectangle((0, y, width - 1, y + row_height - 1), outline="#cccccc", width=1)
        header = (
            f"{tag} | area={record['mask_area_ratio']:.2%} "
            f"| Base={record['baseline_f1']:.3f} "
            f"| HighRes={record['highres_f1']:.3f} "
            f"| delta={record['delta']:+.3f}"
        )
        draw.text((8, y + 5), header, fill="#232b35")
        draw.text((8, y + 22), name, fill="#555555")
        for i, label in enumerate(("Original", "Ground Truth", "Baseline", "HighRes")):
            draw.text((i * IMAGE_SIZE + 8, y + 42), label, fill="#242424")

        image_arr = (image.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
        gt_arr = (gt[0].numpy() >= 0.5).astype(np.uint8) * 255
        pred_b_arr = pred_b.astype(np.uint8) * 255
        pred_h_arr = pred_h.astype(np.uint8) * 255
        items = [
            Image.fromarray(image_arr, "RGB"),
            Image.fromarray(gt_arr, "L").convert("RGB"),
            Image.fromarray(pred_b_arr, "L").convert("RGB"),
            Image.fromarray(pred_h_arr, "L").convert("RGB"),
        ]
        for i, item in enumerate(items):
            canvas.paste(item, (i * IMAGE_SIZE, y + 57))

        print(
            f"{tag:9} | B={record['baseline_f1']:.3f} | "
            f"H={record['highres_f1']:.3f} | {name}",
            flush=True
        )

    output_dir = RESULT_DIR / "diagnostics"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "baseline_highres_cases.png"
    canvas.save(output)
    print("\n预测对比图已保存:", output)
    print("列顺序：Original / Ground Truth / Baseline / HighRes")
    print("黑色=背景，白色=预测的篡改区域（或真实掩码）")


if __name__ == "__main__":
    main()
