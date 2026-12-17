
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

# ==========================================
# 1. 项目路径
# ==========================================
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.concat_fusion import ConcatFusionModel


def main():

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("使用设备:", device)

    # ======================================
    # 2. 初始化融合模型
    # ======================================
    model = ConcatFusionModel().to(device)

    model.train()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # ======================================
    # 3. 构造测试输入
    # ======================================
    B = 2

    # 模拟RGB图片，数值在[0,1]
    image = torch.rand(
        B, 3, 256, 256,
        device=device
    )

    # 模拟DINOv3四层缓存特征
    # 这里只测试融合模型，不加载DINOv3
    dino_features = [
        torch.randn(
            B, 384, 16, 16,
            device=device
        )
        for _ in range(4)
    ]

    # 模拟二值篡改掩码
    mask = (
        torch.rand(
            B, 1, 256, 256,
            device=device
        ) > 0.9
    ).float()

    # ======================================
    # 4. 前向传播
    # ======================================
    logits = model(
        image,
        dino_features
    )

    print("输入图片:", tuple(image.shape))
    print("DINOv3特征层数:", len(dino_features))
    print("融合后通道数:", 384 * 4 + 64)
    print("输出logits:", tuple(logits.shape))

    assert logits.shape == (
        B, 1, 256, 256
    )

    assert torch.isfinite(logits).all().item()

    # ======================================
    # 5. BCE + Dice测试损失
    # ======================================
    bce = F.binary_cross_entropy_with_logits(
        logits, mask
    )

    probs = torch.sigmoid(logits)

    intersection = (probs * mask).sum(
        dim=(1, 2, 3)
    )

    union = (probs + mask).sum(
        dim=(1, 2, 3)
    )

    dice = 1 - (
        (2 * intersection + 1)
        / (union + 1)
    ).mean()

    loss = bce + dice

    # ======================================
    # 6. 反向传播
    # ======================================
    loss.backward()

    # 确认所有参数都获得有效梯度
    missing = [
        name
        for name, param in model.named_parameters()
        if param.grad is None
        or not torch.isfinite(
            param.grad
        ).all().item()
    ]

    assert not missing, (
        f"参数梯度异常: {missing}"
    )

    total_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    grad_count = sum(
        p.grad is not None
        for p in model.parameters()
    )

    print("测试损失:", round(loss.item(), 6))
    print("可训练参数量:", total_params)
    print("获得有效梯度的参数张量:", grad_count)

    # ======================================
    # 7. 显存统计
    # ======================================
    if device.type == "cuda":

        memory = (
            torch.cuda.max_memory_allocated(device)
            / 1024 ** 2
        )

        print(
            "本脚本显存分配峰值(MiB):",
            round(memory, 1)
        )

    print(
        "普通拼接融合模型前向和反向测试通过！"
    )


if __name__ == "__main__":
    main()