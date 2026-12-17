
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.dataset import CASIA2Dataset
from models.adaptive_fusion import AdaptiveFusionModel
from scripts.train_concat import (
    CachedFusionDataset,
    DATA,
    IMAGE_SIZE
)


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    # 加载最佳门控融合模型
    model = AdaptiveFusionModel().to(device)

    checkpoint = torch.load(
        ROOT / "checkpoints" / "adaptive_best.pth",
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(checkpoint["model"])
    model.eval()

    # 使用真实验证图片
    base = CASIA2Dataset(
        DATA,
        image_size=IMAGE_SIZE
    )

    dataset = CachedFusionDataset(
        base,
        split="val"
    )

    print("开始检查门控权重...")
    print("最佳模型 Epoch:", checkpoint["epoch"])

    with torch.inference_mode():
        for i in range(min(8, len(dataset))):
            image, packed_features, mask = dataset[i]

            image = image.unsqueeze(0).to(device)

            features = [
                packed_features[j]
                .unsqueeze(0)
                .to(device)
                for j in range(4)
            ]

            logits, gate = model(
                image,
                features,
                return_gate=True
            )

            print(
                f"图片 {i + 1:02d} | "
                f"Mean={gate.mean().item():.4f} | "
                f"Std={gate.std().item():.4f} | "
                f"Min={gate.min().item():.4f} | "
                f"Max={gate.max().item():.4f}"
            )

    print("门控权重检查完成！")


if __name__ == "__main__":
    main()