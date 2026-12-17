# -*- coding: utf-8 -*-
"""DINOv3 ViT-S LoRA: Q/V-only adapters on the last four attention blocks.

Designed for the official local DINOv3 repo. It does NOT modify pre-trained
weights or existing checkpoints. The original packed qkv projection is frozen.
"""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F


class LoRAQKV(nn.Module):
    """Wrap an existing [C -> 3C] qkv projection; add LoRA only to Q and V."""

    def __init__(self, base_qkv: nn.Linear, rank: int = 4, alpha: float = 8.0):
        super().__init__()
        if not isinstance(base_qkv, nn.Linear):
            raise TypeError("Expected an nn.Linear attention.qkv projection")
        if base_qkv.out_features != 3 * base_qkv.in_features:
            raise ValueError("qkv output must be 3x its input dimension")
        if rank <= 0:
            raise ValueError("rank must be positive")

        self.base_qkv = base_qkv
        self.base_qkv.requires_grad_(False)
        width = base_qkv.in_features
        self.in_features = width       # DINOv3 attention may inspect this
        self.out_features = width * 3
        self.rank = rank
        self.scale = alpha / rank

        self.q_a = nn.Linear(width, rank, bias=False)
        self.q_b = nn.Linear(rank, width, bias=False)
        self.v_a = nn.Linear(width, rank, bias=False)
        self.v_b = nn.Linear(rank, width, bias=False)

        # Zero adapter contribution initially -> EXACT original qkv at step 0.
        nn.init.kaiming_uniform_(self.q_a.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.v_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.q_b.weight)
        nn.init.zeros_(self.v_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.base_qkv(x)
        q_update = self.q_b(self.q_a(x)) * self.scale
        v_update = self.v_b(self.v_a(x)) * self.scale
        k_update = torch.zeros_like(q_update)
        # [Q, K, V] agrees with the official fused-qkv implementation.
        update = torch.cat((q_update, k_update, v_update), dim=-1)
        return qkv + update


def inject_last_blocks_lora(backbone: nn.Module, last_n: int = 4,
                            rank: int = 4, alpha: float = 8.0) -> list[int]:
    """Freeze all backbone parameters and attach LoRA to blocks[-last_n:]."""
    if not hasattr(backbone, "blocks"):
        raise RuntimeError("Backbone lacks 'blocks'; check official DINOv3 version")
    depth = len(backbone.blocks)
    if last_n <= 0 or last_n > depth:
        raise ValueError(f"last_n must be in 1..{depth}")

    backbone.requires_grad_(False)
    changed = []
    for index in range(depth - last_n, depth):
        attention = getattr(backbone.blocks[index], "attn", None)
        qkv = getattr(attention, "qkv", None)
        if not isinstance(qkv, nn.Linear):
            raise RuntimeError(
                f"blocks[{index}].attn.qkv is not nn.Linear; stop to inspect API"
            )
        attention.qkv = LoRAQKV(qkv, rank=rank, alpha=alpha)
        changed.append(index)
    return changed


def adapter_parameters(backbone: nn.Module):
    return [p for p in backbone.parameters() if p.requires_grad]


def adapter_state_dict(backbone: nn.Module):
    """Only four matrices per LoRA block; small, stand-alone checkpoint."""
    keys = ("q_a.weight", "q_b.weight", "v_a.weight", "v_b.weight")
    return {
        name: tensor.detach().cpu()
        for name, tensor in backbone.state_dict().items()
        if any(name.endswith("." + key) for key in keys)
    }
