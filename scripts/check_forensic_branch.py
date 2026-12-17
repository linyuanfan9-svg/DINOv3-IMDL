
from pathlib import Path
import sys

import torch

# ==========================================
# 1. 项目路径
# ==========================================
ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from models.forensic_branch import (
    MultiScaleForensicBranch
)


def main():

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("使用设备:", device)

    # ======================================
    # 2. 创建取证分支
    # ======================================
    model = MultiScaleForensicBranch()
    model = model.to(device)

    model.train()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # ======================================
    # 3. 构造随机测试图片
    # ======================================
    image = torch.rand(
        2, 3, 256, 256,
        device=device
    )

    # ======================================
    # 4. 前向传播
    # ======================================
    features = model(image)

    print(
        "输入图像:",
        tuple(image.shape)
    )

    print(
        "高分辨率特征:",
        tuple(features["high"].shape)
    )

    print(
        "低分辨率特征:",
        tuple(features["low"].shape)
    )

    # ======================================
    # 5. 检查输出尺寸
    # ======================================
    assert features["high"].shape == (
        2, 64, 64, 64
    )

    assert features["low"].shape == (
        2, 64, 16, 16
    )

    # 检查NaN和Inf
    for value in features.values():
        assert torch.isfinite(value).all().item()

    # ======================================
    # 6. 检查梯度是否可以反向传播
    # ======================================
    loss = (
        features["high"].square().mean()
        +
        features["low"].square().mean()
    )

    loss.backward()

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    grad_count = sum(
        p.grad is not None
        for p in model.parameters()
    )

    print(
        "测试损失:",
        round(loss.item(), 6)
    )

    print(
        "可训练参数量:",
        total_params
    )

    print(
        "收到梯度的参数张量:",
        grad_count
    )

    assert grad_count == len(
        list(model.parameters())
    )

    # ======================================
    # 7. 查看GPU显存
    # ======================================
    if device.type == "cuda":

        memory = (
            torch.cuda.max_memory_allocated(device)
            / 1024 ** 2
        )

        print(
            "本脚本显存峰值(MiB):",
            round(memory, 1)
        )

    print(
        "多尺度取证分支前向和反向测试通过！"
    )


if __name__ == "__main__":
    main()