# -*- coding: utf-8 -*-
"""One-batch LoRA feasibility check for the EXISTING DINOv3-IMDL project.

Requires:
  scripts/train_baseline.py  (existing SimpleDecoder and segmentation_loss)
  datasets/dataset.py       (existing CASIA2Dataset)
  checkpoints/baseline_best.pth
  local DINOv3 repository and the existing ViT-S weights.

Reads ONE training example. No training step, no model saving, no test-set use.
Usage (from PyCharm: Run this file):
    python scripts/check_dinov3_lora.py
"""
from __future__ import annotations

import sys
import argparse
from contextlib import nullcontext
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from models.lora_dinov3 import inject_last_blocks_lora, adapter_parameters
from datasets.dataset import CASIA2Dataset
import train_baseline as baseline


WEIGHTS = ROOT / "weights" / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
DINO_REPO = ROOT / "third_party" / "dinov3"
DECODER_CKPT = ROOT / "checkpoints" / "baseline_best.pth"
DATA = ROOT / "data" / "CASIA2"
TRAIN_SPLIT = ROOT / "data" / "splits" / "train.txt"

LAYER_IDS = [2, 5, 8, 11]
IMAGE_SIZE = 256
RANK = 4
ALPHA = 8.0
LAST_BLOCKS = 4


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32", action="store_true",
                        help="Disable CUDA BF16 autocast for parity checks")
    args = parser.parse_args()

    for path in (WEIGHTS, DINO_REPO / "hubconf.py", DECODER_CKPT, TRAIN_SPLIT):
        if not path.is_file():
            raise FileNotFoundError(
                f"缺少现有项目文件：{path}\n请先核对路径；不要下载或覆盖已有权重。"
            )

    if not torch.cuda.is_available():
        raise RuntimeError("本次要验证笔记本 GPU 显存，未检测到 CUDA。")

    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("PyTorch:", torch.__version__, flush=True)
    torch.cuda.reset_peak_memory_stats()

    # This is the same hub entry and weight file used by previous feature caching.
    backbone = torch.hub.load(
        str(DINO_REPO), "dinov3_vits16",
        source="local", weights=str(WEIGHTS),
    ).to(device)
    chosen = inject_last_blocks_lora(
        backbone, last_n=LAST_BLOCKS, rank=RANK, alpha=ALPHA
    )
    backbone = backbone.to(device)
    backbone.eval()  # No stochastic train-mode behavior; gradients still flow.
    print("LoRA blocks (0-based):", chosen, flush=True)
    print("Trainable backbone parameters:",
          sum(p.numel() for p in adapter_parameters(backbone)), flush=True)

    decoder = baseline.SimpleDecoder().to(device)
    checkpoint = torch.load(DECODER_CKPT, map_location="cpu", weights_only=True)
    if "decoder" not in checkpoint:
        raise RuntimeError("baseline_best.pth 缺少 decoder 权重")
    decoder.load_state_dict(checkpoint["decoder"], strict=True)
    decoder.requires_grad_(False)
    decoder.eval()

    # Load only one named TRAIN image, never val or test, for a backward smoke test.
    train_names = [
        s.strip() for s in TRAIN_SPLIT.read_text(encoding="utf-8-sig").splitlines()
        if s.strip()
    ]
    if not train_names:
        raise RuntimeError("train.txt 为空")
    ds = CASIA2Dataset(DATA, image_size=IMAGE_SIZE)
    position = {path.name: i for i, (path, _) in enumerate(ds.samples)}
    name = next((n for n in train_names if n in position), None)
    if name is None:
        raise RuntimeError("无法在 CASIA2Dataset 中匹配 train.txt 的图片名")
    sample = ds[position[name]]
    x = sample["image"].unsqueeze(0).to(device=device, dtype=torch.float32)
    target = sample["mask"].unsqueeze(0).to(device=device, dtype=torch.float32)
    if x.shape != (1, 3, 256, 256) or target.shape != (1, 1, 256, 256):
        raise RuntimeError(f"样本尺寸异常: {tuple(x.shape)}, {tuple(target.shape)}")
    if x.min() < 0 or x.max() > 1:
        raise RuntimeError("图像不在 [0,1]，请核对 dataset.py")

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1,3,1,1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1,3,1,1)
    x = (x - mean) / std

    use_amp = not args.fp32 and torch.cuda.is_bf16_supported()
    if use_amp:
        print("精度: CUDA BF16 autocast", flush=True)
        context = torch.autocast("cuda", dtype=torch.bfloat16)
    else:
        print("精度: FP32", flush=True)
        context = nullcontext()

    for parameter in adapter_parameters(backbone):
        parameter.grad = None

    with context:
        feats = backbone.get_intermediate_layers(
            x, n=LAYER_IDS, reshape=True, norm=True
        )
        if len(feats) != 4:
            raise RuntimeError("DINOv3 中间层输出数不等于 4")
        for i, feature in enumerate(feats):
            if feature.shape != (1, 384, 16, 16):
                raise RuntimeError(f"第 {i} 层特征尺寸异常: {tuple(feature.shape)}")
        # The Baseline decoder was trained from FP32 cached features.
        # Keep its input FP32 for compatible behavior, regardless of AMP.
        logits = decoder([feature.float() for feature in feats])
        if logits.shape != target.shape:
            raise RuntimeError(
                f"分割头输出尺寸不匹配: {tuple(logits.shape)} vs {tuple(target.shape)}"
            )
        loss = baseline.segmentation_loss(logits, target)

    if not torch.isfinite(loss):
        raise RuntimeError(f"损失非有限值: {loss.item()}")
    loss.backward()

    named_grad = [
        (name, p.grad)
        for name, p in backbone.named_parameters()
        if p.requires_grad
    ]
    active = [(name, float(grad.detach().float().abs().sum().item()))
              for name, grad in named_grad if grad is not None]
    if not active or max(x[1] for x in active) <= 0:
        raise RuntimeError("LoRA 参数没有非零梯度；微调没有真正连通")

    frozen_with_grad = [
        name for name, p in backbone.named_parameters()
        if not p.requires_grad and p.grad is not None
    ]
    if frozen_with_grad:
        raise RuntimeError(f"冻结的主干参数出现梯度: {frozen_with_grad[:3]}")

    print("训练样本:", name, flush=True)
    print("特征尺寸:", [tuple(t.shape) for t in feats], flush=True)
    print("预测尺寸:", tuple(logits.shape), flush=True)
    print("损失:", round(float(loss.item()), 6), flush=True)
    print("LoRA 梯度非零参数个数:", sum(v > 0 for _, v in active), flush=True)
    print("CUDA 峰值显存: %.2f GiB" %
          (torch.cuda.max_memory_allocated() / (1024 ** 3)), flush=True)
    print("检查成功：LoRA 真实连通，尚未执行训练或保存权重。", flush=True)


if __name__ == "__main__":
    main()
