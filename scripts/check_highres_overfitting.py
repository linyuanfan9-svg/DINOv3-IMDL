# 检查 HighRes 最佳模型的训练集与验证集表现；只评估，不训练、不修改权重。
from pathlib import Path
import sys
import json

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# 复用你已经测试过的缓存数据集和评价指标，保持计算口径完全一致
from train_highres import (
    DATA, IMAGE_SIZE, CKPT_DIR, RESULT_DIR,
    CachedFusionDataset, evaluate,
)
from datasets.dataset import CASIA2Dataset
from models.highres_fusion import HighResFusionModel


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备:", device, flush=True)

    ckpt_path = CKPT_DIR / "highres_best.pth"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"找不到模型文件: {ckpt_path}")

    checkpoint = torch.load(
        ckpt_path, map_location="cpu", weights_only=True
    )
    if checkpoint.get("debug", False):
        raise RuntimeError("当前权重来自 DEBUG 训练，不能用于正式结果诊断")

    model = HighResFusionModel().to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    print("载入 HighRes 最佳模型，Epoch:", checkpoint["epoch"], flush=True)

    base_dataset = CASIA2Dataset(DATA, image_size=IMAGE_SIZE)
    results = {}

    for split in ("train", "val"):
        ds = CachedFusionDataset(base_dataset, split, limit=0)
        loader = DataLoader(
            ds,
            batch_size=4,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )
        print(f"正在评估 {split}: {len(ds)} 张", flush=True)
        with torch.inference_mode():
            metrics = evaluate(model, loader, device)
        results[split] = {"count": len(ds), **metrics}
        print(
            f"{split.upper()} | Micro-F1={metrics['micro_f1']:.4f} | "
            f"IoU={metrics['micro_iou']:.4f} | "
            f"Macro-F1={metrics['macro_f1']:.4f} | "
            f"Loss={metrics['loss']:.4f} | "
            f"PredPos={metrics['pred_ratio']:.2%}",
            flush=True
        )

    gap = results["train"]["micro_f1"] - results["val"]["micro_f1"]
    print(f"训练 - 验证 Micro-F1 差距: {gap:+.4f}", flush=True)

    out = RESULT_DIR / "highres_overfitting_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"checkpoint_epoch": checkpoint["epoch"],
             "results": results, "micro_f1_gap": gap},
            indent=2, ensure_ascii=False
        ),
        encoding="utf-8"
    )
    print("指标记录已保存:", out, flush=True)


if __name__ == "__main__":
    main()
