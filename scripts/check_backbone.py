
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "third_party" / "dinov3"
WEIGHTS = ROOT / "weights" / (
    "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
)

assert (REPO / "hubconf.py").is_file(), "找不到 DINOv3 源代码"
assert WEIGHTS.is_file(), "找不到预训练权重"
assert torch.cuda.is_available(), "CUDA 不可用"

device = torch.device("cuda:0")
print("GPU:", torch.cuda.get_device_name(0))

# 加载官方 DINOv3 ViT-S/16
model = torch.hub.load(
    str(REPO),
    "dinov3_vits16",
    source="local",
    weights=str(WEIGHTS)
)

model = model.to(device).eval()
model.requires_grad_(False)
print("DINOv3 模型加载成功！")

# 用模拟图像验证特征提取
x = torch.randn(1, 3, 256, 256, device=device)

with torch.inference_mode():
    features = model.get_intermediate_layers(
        x,
        n=[2, 5, 8, 11],
        reshape=True,
        norm=True
    )

for i, feature in enumerate(features, start=1):
    print(f"第 {i} 组特征: {feature.shape}")

print("DINOv3 测试完成！")