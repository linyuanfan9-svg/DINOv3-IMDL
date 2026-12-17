from pathlib import Path
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.concat_fusion import ConcatFusionModel
from models.highres_fusion import HighResFusionModel


def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备:", device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Verify that the new model starts from the same computation
    # as Concat when both models share their common weights.
    base = ConcatFusionModel().to(device).eval()
    model = HighResFusionModel().to(device).eval()

    incompat = model.load_state_dict(base.state_dict(), strict=False)
    expected_missing = {"high_adapter.weight", "high_adapter.bias"}
    assert set(incompat.missing_keys) == expected_missing, incompat.missing_keys
    assert not incompat.unexpected_keys, incompat.unexpected_keys

    B = 2
    images = torch.rand(B, 3, 256, 256, device=device)
    features = [
        torch.randn(B, 384, 16, 16, device=device)
        for _ in range(4)
    ]

    with torch.no_grad():
        base_logits = base(images, features)
        highres_logits = model(images, features)

    assert highres_logits.shape == (B, 1, 256, 256)
    assert torch.allclose(
        base_logits, highres_logits, atol=1e-5, rtol=1e-4
    ), "Zero-initialized high-resolution skip should match Concat output"

    # Verify that the new layer can receive gradients.
    model.train()
    target = (torch.rand(B, 1, 256, 256, device=device) > 0.9).float()
    logits = model(images, features)
    loss = F.binary_cross_entropy_with_logits(logits, target)
    loss.backward()

    no_grads = [
        name for name, p in model.named_parameters()
        if p.requires_grad and (
            p.grad is None or not torch.isfinite(p.grad).all().item()
        )
    ]
    assert not no_grads, f"梯度缺失或异常: {no_grads}"

    extra_grad = model.high_adapter.weight.grad.abs().sum().item()
    assert extra_grad > 0, "high_adapter did not receive a useful gradient"

    base_params = sum(p.numel() for p in base.parameters() if p.requires_grad)
    model_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("输入图片:", tuple(images.shape))
    print("DINOv3特征层数:", len(features))
    print("输出logits:", tuple(logits.shape))
    print("测试损失:", round(loss.item(), 6))
    print("Concat可训练参数:", base_params)
    print("HighRes可训练参数:", model_params)
    print("新增参数量:", model_params - base_params)
    print("高分辨率连接梯度和:", round(extra_grad, 6))
    print("有效梯度参数张量:", sum(
        p.requires_grad and p.grad is not None for p in model.parameters()
    ))

    if device.type == "cuda":
        print("显存峰值(MiB):", round(
            torch.cuda.max_memory_allocated() / 1024**2, 1
        ))
    print("高分辨率融合模型前向和反向测试通过！")


if __name__ == "__main__":
    main()
