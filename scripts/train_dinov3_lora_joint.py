# -*- coding: utf-8 -*-
"""
DINOv3 ViT-S + LoRA + jointly fine-tuned ORIGINAL Baseline decoder.

- Trains Q/V LoRA (last four DINOv3 blocks) AND original Baseline decoder.
- Reuses scripts/train_baseline.py (SimpleDecoder, segmentation_loss).
- Reuses datasets/dataset.py (CASIA2Dataset).
- Reads only train.txt / val.txt, never test.txt.
- Loads original RGB on each batch (static DINOv3 cache cannot train LoRA).
- Starts from ZERO LoRA and original baseline_best.pth decoder (fair A/B).
- Does NOT initialize from prior trained best_lora.pth.
- Saves BOTH LoRA and decoder weights in a new separate checkpoint.
- Leaves all previous experiment checkpoints untouched.

Run smoke test first:
    python scripts/train_dinov3_lora_joint.py --mode smoke
Then full training:
    python scripts/train_dinov3_lora_joint.py --mode train
Optional consistency check with FP32:
    python scripts/train_dinov3_lora_joint.py --mode parity --fp32
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from datasets.dataset import CASIA2Dataset
from models.lora_dinov3 import (
    adapter_parameters,
    adapter_state_dict,
    inject_last_blocks_lora,
)
import train_baseline as baseline

# Reuse exactly the paths and inputs that worked in check_dinov3_lora.py.
DATA = ROOT / "data" / "CASIA2"
REPO = ROOT / "third_party" / "dinov3"
WEIGHTS = ROOT / "weights" / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
BASELINE_CKPT = ROOT / "checkpoints" / "baseline_best.pth"
TRAIN_LIST = ROOT / "data" / "splits" / "train.txt"
VAL_LIST = ROOT / "data" / "splits" / "val.txt"

# Unique output names: never replace baseline_best.pth or other old experiments.
RUN_NAME = "dinov3_lora_joint_decoder_v1"
SAVE_DIR = ROOT / "checkpoints" / RUN_NAME
RESULT_DIR = ROOT / "results" / RUN_NAME
BEST_PATH = SAVE_DIR / "best_joint.pth"
LOG_PATH = RESULT_DIR / "training_log.csv"
INFO_PATH = RESULT_DIR / "run_info.json"

SEED = 42
IMAGE_SIZE = 256
FEATURE_LAYERS = [2, 5, 8, 11]
MAX_EPOCHS = 10
PATIENCE = 3
BATCH_SIZE = 1
ACCUM_STEPS = 4
LR_LORA = 1e-4
LR_DECODER = 3e-5   # Conservative LR for an already-trained decoder
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
RANK = 4
ALPHA = 8.0
LAST_N = 4
THRESHOLD = 0.5
REFERENCE_F1 = 0.4455


def set_seeds():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def read_names(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    names = [x.strip() for x in path.read_text("utf-8-sig").splitlines() if x.strip()]
    if len(names) != len(set(names)):
        raise RuntimeError(f"划分文件中存在重复文件名: {path}")
    return names


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_loaders(mode):
    ds = CASIA2Dataset(DATA, image_size=IMAGE_SIZE)
    filename_to_index = {}
    for index, (image_path, _) in enumerate(ds.samples):
        if image_path.name in filename_to_index:
            raise RuntimeError(f"数据集中出现重复文件名: {image_path.name}")
        filename_to_index[image_path.name] = index

    train_names = read_names(TRAIN_LIST)
    val_names = read_names(VAL_LIST)
    if len(train_names) != 4363 or len(val_names) != 382:
        raise RuntimeError(
            f"预期 train=4363 / val=382，得到 {len(train_names)} / {len(val_names)}"
        )
    if set(train_names) & set(val_names):
        raise RuntimeError("训练、验证文件名重叠")
    missing = (set(train_names) | set(val_names)) - set(filename_to_index)
    if missing:
        raise RuntimeError(f"划分中的文件不存在: {sorted(missing)[:3]}")

    # IMPORTANT: no test split is read anywhere in this script.
    train_ids = [filename_to_index[n] for n in train_names]
    val_ids = [filename_to_index[n] for n in val_names]
    if mode == "smoke":
        train_ids = train_ids[:4]
        val_ids = val_ids[:4]

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        Subset(ds, train_ids), batch_size=BATCH_SIZE, shuffle=(mode != "parity"),
        num_workers=0, pin_memory=pin,
        generator=torch.Generator().manual_seed(SEED),
    )
    val_loader = DataLoader(
        Subset(ds, val_ids), batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=pin,
    )
    return train_loader, val_loader, len(train_names), len(val_names)


def load_models(device):
    for needed in (WEIGHTS, REPO / "hubconf.py", BASELINE_CKPT):
        if not needed.is_file():
            raise FileNotFoundError(needed)

    # Inject LoRA on CPU FIRST, then move all newly created LoRA layers to GPU.
    backbone = torch.hub.load(
        str(REPO), "dinov3_vits16", source="local", weights=str(WEIGHTS)
    )
    blocks = inject_last_blocks_lora(
        backbone, last_n=LAST_N, rank=RANK, alpha=ALPHA
    )
    backbone = backbone.to(device).eval()
    trainable = adapter_parameters(backbone)
    if sum(p.numel() for p in trainable) != 24576:
        raise RuntimeError("LoRA 可训练参数量不是 24576，请核对模块版本")

    decoder = baseline.SimpleDecoder().to(device)
    ckpt = torch.load(BASELINE_CKPT, map_location="cpu", weights_only=True)
    decoder.load_state_dict(ckpt["decoder"], strict=True)
    decoder.requires_grad_(True)
    decoder.eval()  # parity/validation mode; train_one_epoch calls train()
    decoder_params = [p for p in decoder.parameters() if p.requires_grad]
    if not decoder_params:
        raise RuntimeError("Decoder 参数未解冻")
    trainable_all = trainable + decoder_params
    print("LoRA 注入层:", blocks, "| LoRA 可训练参数:",
          sum(p.numel() for p in trainable), flush=True)
    print("Decoder 可训练参数:",
          sum(p.numel() for p in decoder_params), flush=True)
    return backbone, decoder, trainable, decoder_params, trainable_all


def feature_forward(backbone, rgb, device, use_bf16):
    # The prior cache generator uses ImageNet mean/std, norm=True,
    # and layers [2,5,8,11]. Preserve these exact settings.
    mean = rgb.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = rgb.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    normalized = (rgb - mean) / std
    autocast = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if use_bf16 else nullcontext()
    )
    with autocast:
        feats = backbone.get_intermediate_layers(
            normalized, n=FEATURE_LAYERS, reshape=True, norm=True
        )
    if len(feats) != 4:
        raise RuntimeError(f"预期 4 层特征，得到 {len(feats)} 层")
    for i, tensor in enumerate(feats):
        if tuple(tensor.shape[1:]) != (384, 16, 16):
            raise RuntimeError(f"第 {i} 层特征形状错误: {tuple(tensor.shape)}")
    # Run pretrained FP32 decoder outside autocast; gradients still propagate.
    return [tensor.float() for tensor in feats]


def forward_loss(backbone, decoder, batch, device, use_bf16):
    rgb = batch["image"].to(device, dtype=torch.float32, non_blocking=True)
    target = batch["mask"].to(device, dtype=torch.float32, non_blocking=True)
    features = feature_forward(backbone, rgb, device, use_bf16)
    logits = decoder(features)
    loss = baseline.segmentation_loss(logits, target)
    return loss, logits, target


@torch.no_grad()
def evaluate(backbone, decoder, loader, device, use_bf16):
    backbone.eval()
    decoder.eval()
    tp = fp = fn = n_images = 0
    macro_sum = loss_sum = 0.0
    for batch in loader:
        loss, logits, target = forward_loss(
            backbone, decoder, batch, device, use_bf16
        )
        if not torch.isfinite(loss):
            raise RuntimeError("验证损失出现 NaN/Inf")
        predicted = torch.sigmoid(logits) >= THRESHOLD
        groundtruth = target >= 0.5
        tp_i = (predicted & groundtruth).sum(dim=(1, 2, 3)).cpu().numpy()
        fp_i = (predicted & ~groundtruth).sum(dim=(1, 2, 3)).cpu().numpy()
        fn_i = (~predicted & groundtruth).sum(dim=(1, 2, 3)).cpu().numpy()

        tp += int(tp_i.sum())
        fp += int(fp_i.sum())
        fn += int(fn_i.sum())
        denominator = 2 * tp_i + fp_i + fn_i
        img_f1 = np.divide(
            2 * tp_i, denominator,
            out=np.ones_like(denominator, dtype=np.float64),
            where=denominator > 0,
        )
        macro_sum += float(img_f1.sum())
        count = int(target.shape[0])
        n_images += count
        loss_sum += float(loss.item()) * count

    if n_images == 0:
        raise RuntimeError("验证集为空")
    return {
        "val_loss": loss_sum / n_images,
        "micro_f1": (2 * tp) / (2 * tp + fp + fn + 1e-8),
        "micro_iou": tp / (tp + fp + fn + 1e-8),
        "macro_f1": macro_sum / n_images,
    }


def train_one_epoch(backbone, decoder, loader, optimizer, params, device, use_bf16):
    # DINOv3 eval mode prevents stochastic backbone changes, but autograd
    # still updates LoRA layers because requires_grad=True.
    backbone.eval()
    decoder.train()  # jointly train decoder (including its normal train-mode layers)
    optimizer.zero_grad(set_to_none=True)
    raw_loss_sum = 0.0
    num_batches = len(loader)
    for step, batch in enumerate(loader):
        loss, _, _ = forward_loss(backbone, decoder, batch, device, use_bf16)
        if not torch.isfinite(loss):
            raise RuntimeError(f"训练 loss 异常，batch={step + 1}")
        raw_loss_sum += float(loss.item()) * batch["image"].shape[0]

        # Last incomplete gradient-accumulation group must use its own size.
        group_first = (step // ACCUM_STEPS) * ACCUM_STEPS
        group_size = min(ACCUM_STEPS, num_batches - group_first)
        (loss / group_size).backward()
        if (step + 1) % ACCUM_STEPS == 0 or step + 1 == num_batches:
            torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        if (step + 1) % 500 == 0 or step + 1 == num_batches:
            print(f"  训练进度: {step + 1}/{num_batches}", flush=True)

    return raw_loss_sum / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "parity", "train"),
                        default="smoke",
                        help="smoke=4图单次梯度更新; parity=全验证集初始F1; train=正式训练")
    parser.add_argument("--fp32", action="store_true",
                        help="关闭 BF16 autocast，用 FP32 特征提取")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("没有检测到 CUDA GPU")
    set_seeds()
    device = torch.device("cuda")
    use_bf16 = not args.fp32 and torch.cuda.is_bf16_supported()
    print("GPU:", torch.cuda.get_device_name(0))
    print("精度:", "BF16 backbone + FP32 decoder" if use_bf16 else "FP32")
    print("模式:", args.mode)
    train_loader, val_loader, train_count, val_count = make_loaders(args.mode)
    backbone, decoder, lora_params, decoder_params, all_params = load_models(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": LR_LORA},
            {"params": decoder_params, "lr": LR_DECODER},
        ],
        weight_decay=WEIGHT_DECAY,
    )

    # Starting with zero LoRA B matrices, we should recover approximately
    # the original Baseline F1. Differences from the FP16 cached pipeline
    # can arise due to BF16 and/or feature quantization.
    if args.mode == "smoke":
        before = evaluate(backbone, decoder, val_loader, device, use_bf16)
        decoder_before = [p.detach().clone() for p in decoder_params]
        lora_before = [p.detach().clone() for p in lora_params]
        loss = train_one_epoch(
            backbone, decoder, train_loader, optimizer, all_params, device, use_bf16
        )
        decoder_change = max(
            float((p.detach() - old).abs().max().item())
            for p, old in zip(decoder_params, decoder_before)
        )
        lora_change = max(
            float((p.detach() - old).abs().max().item())
            for p, old in zip(lora_params, lora_before)
        )
        print("SMOKE Decoder 最大参数变化:", f"{decoder_change:.8g}")
        print("SMOKE LoRA 最大参数变化:", f"{lora_change:.8g}")
        if decoder_change <= 0 or lora_change <= 0:
            raise RuntimeError("联合微调检查失败：LoRA 或 Decoder 参数未更新")
        after = evaluate(backbone, decoder, val_loader, device, use_bf16)
        print("SMOKE 训练损失:", round(loss, 6))
        print("SMOKE 验证 F1（4图，训练前/后）:",
              round(before["micro_f1"], 4), round(after["micro_f1"], 4))
        print("CUDA 峰值已分配显存: %.3f GiB" %
              (torch.cuda.max_memory_allocated() / 1024**3))
        print("SMOKE 完成：进行了 1 次梯度累积更新；未保存、未覆盖文件。")
        return

    initial = evaluate(backbone, decoder, val_loader, device, use_bf16)
    print("零初始化 LoRA 的验证集初始 F1@0.5:",
          f'{initial["micro_f1"]:.4f}', "| 历史 Baseline:", REFERENCE_F1, flush=True)
    if abs(initial["micro_f1"] - REFERENCE_F1) > 0.01:
        print(
            "注意：与历史缓存 Baseline 的 F1 差异较大。"
            "请先核对 BF16/FP32、特征缓存量化和模型版本；"
            "建议运行 --mode parity --fp32。"
        )
        if args.mode == "train":
            raise RuntimeError(
                "初始预测与历史 Baseline 不一致（差距 > 0.01），停止训练以保证可比性。"
            )

    if args.mode == "parity":
        print("仅验证一致性，未训练、未保存文件。")
        return

    # All guards happen before creating anything. Never overwrite a prior run.
    if BEST_PATH.exists() or LOG_PATH.exists() or INFO_PATH.exists():
        raise FileExistsError(
            "联合训练运行输出已存在。为避免覆盖，请先备份原运行，"
            "或修改脚本顶部 RUN_NAME 为新的实验名称。"
        )
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    config = {
        "seed": SEED, "epoch_limit": MAX_EPOCHS, "patience": PATIENCE,
        "train_count": train_count, "val_count": val_count,
        "batch_size": BATCH_SIZE, "accumulation_steps": ACCUM_STEPS,
        "lr_lora": LR_LORA, "lr_decoder": LR_DECODER,
        "weight_decay": WEIGHT_DECAY,
        "lora_last_n": LAST_N, "lora_rank": RANK, "lora_alpha": ALPHA,
        "feature_layer_indices": FEATURE_LAYERS,
        "decoder": "trainable, initialized from baseline_best.pth",
        "lora_initialization": "zero update, NOT prior trained LoRA checkpoint",
        "training_regime": "joint_LoRA_and_decoder",
        "precision": "bf16_backbone_fp32_decoder" if use_bf16 else "fp32",
        "train_sha256": sha256(TRAIN_LIST), "val_sha256": sha256(VAL_LIST),
        "dinov3_weights": WEIGHTS.name, "baseline_decoder_ckpt": BASELINE_CKPT.name,
        "threshold": THRESHOLD, "initial_validation_f1": initial["micro_f1"],
        "baseline_f1_at_05": REFERENCE_F1,
        "previous_frozen_decoder_lora_best_f1_at_05": 0.4492,
        "limitations": "This split may contain cross-split source overlap candidates.",
    }
    INFO_PATH.write_text(json.dumps(config, ensure_ascii=False, indent=2),
                         encoding="utf-8")

    best_score, best_epoch, stale = -1.0, 0, 0
    with LOG_PATH.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch", "train_loss", "val_loss",
            "val_micro_f1", "val_micro_iou", "val_macro_f1",
        ])
        for epoch in range(1, MAX_EPOCHS + 1):
            train_loss = train_one_epoch(
                backbone, decoder, train_loader, optimizer, all_params, device, use_bf16
            )
            stats = evaluate(backbone, decoder, val_loader, device, use_bf16)
            writer.writerow([
                epoch, train_loss, stats["val_loss"], stats["micro_f1"],
                stats["micro_iou"], stats["macro_f1"],
            ])
            f.flush()
            print(
                f'Epoch {epoch:02d} | TrainLoss={train_loss:.4f} | '
                f'ValLoss={stats["val_loss"]:.4f} | '
                f'ValF1={stats["micro_f1"]:.4f} | '
                f'ValIoU={stats["micro_iou"]:.4f}',
                flush=True,
            )
            if stats["micro_f1"] > best_score + 1e-5:
                best_score, best_epoch, stale = stats["micro_f1"], epoch, 0
                checkpoint = {
                    "lora": adapter_state_dict(backbone),
                    "decoder": {key: val.detach().cpu()
                                for key, val in decoder.state_dict().items()},
                    "epoch": epoch,
                    "val_micro_f1": best_score,
                    "val_micro_iou": stats["micro_iou"],
                    "config": config,
                }
                torch.save(checkpoint, BEST_PATH)
            else:
                stale += 1
                if stale >= PATIENCE:
                    print(f"早停：验证指标连续 {PATIENCE} 轮未改善。")
                    break
    print("训练完成 | 最佳 Epoch:", best_epoch, "| 最佳 F1:", round(best_score, 4))
    print("联合 LoRA + Decoder 权重:", BEST_PATH)
    print("训练日志:", LOG_PATH)
    print("CUDA 峰值已分配显存: %.3f GiB" %
          (torch.cuda.max_memory_allocated() / 1024**3))


if __name__ == "__main__":
    main()
