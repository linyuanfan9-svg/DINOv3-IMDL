
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.concat_fusion import ConcatFusionModel
from models.adaptive_fusion import AdaptiveFusionModel


def main():
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("使用设备:", device)

    # 1. 创建普通融合模型与门控融合模型
    base = ConcatFusionModel().to(device).eval()
    model = AdaptiveFusionModel().to(device).eval()

    # 2. 复制公共结构的权重
    missing, extra = model.load_state_dict(
        base.state_dict(),
        strict=False
    )

    expected = {
        "gate.0.weight",
        "gate.0.bias",
        "gate.2.weight",
        "gate.2.bias"
    }

    assert set(missing) == expected
    assert not extra

    # 3. 构造模拟输入
    B = 2

    image = torch.rand(
        B, 3, 256, 256,
        device=device
    )

    features = [
        torch.randn(
            B, 384, 16, 16,
            device=device
        )
        for _ in range(4)
    ]

    # 4. 测试前向传播
    with torch.no_grad():
        old_logits = base(image, features)

        logits, gate = model(
            image,
            features,
            return_gate=True
        )

    assert logits.shape == (B, 1, 256, 256)
    assert gate.shape == (B, 1, 16, 16)

    # 初始门控应该全部等于1
    assert torch.allclose(
        gate,
        torch.ones_like(gate)
    )

    # 公共权重一致时，初始输出应与Concat接近
    assert torch.allclose(
        old_logits,
        logits,
        atol=1e-5,
        rtol=1e-4
    )

    # 5. 测试反向传播
    model.train()

    logits = model(image, features)

    target = (
        torch.rand_like(logits) > 0.9
    ).float()

    loss = F.binary_cross_entropy_with_logits(
        logits,
        target
    )

    loss.backward()

    # 6. 检查梯度
    bad = [
        name
        for name, param in model.named_parameters()
        if param.grad is None
        or not torch.isfinite(param.grad).all().item()
    ]

    assert not bad, f"梯度异常: {bad}"

    print("输出形状:", tuple(logits.shape))
    print("门控形状:", tuple(gate.shape))
    print("初始门控均值:", gate.mean().item())

    print(
        "可训练参数量:",
        sum(p.numel() for p in model.parameters())
    )

    print(
        "获得梯度的参数张量:",
        sum(
            p.grad is not None
            for p in model.parameters()
        )
    )

    if device.type == "cuda":
        print(
            "显存峰值(MiB):",
            round(
                torch.cuda.max_memory_allocated()
                / 1024 ** 2,
                1
            )
        )

    print("自适应门控融合测试通过！")


if __name__ == "__main__":
    main()