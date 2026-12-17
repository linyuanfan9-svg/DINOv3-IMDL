
import torch
from torch import nn
from torch.nn import functional as F

from models.concat_fusion import ConcatFusionModel


class AdaptiveFusionModel(ConcatFusionModel):
    """
    自适应空间门控融合模型。

    与 ConcatFusionModel 保持相同的：
    1. DINOv3特征输入
    2. 多尺度取证分支
    3. Decoder结构

    仅增加对取证特征的空间门控。
    """

    def __init__(self):
        super().__init__()

        # 输入：1536 + 64 = 1600通道
        # 输出：1通道空间门控图
        self.gate = nn.Sequential(
            nn.Conv2d(
                1600, 16,
                kernel_size=1
            ),
            nn.GELU(),
            nn.Conv2d(
                16, 1,
                kernel_size=1
            )
        )

        # 初始时门控权重 = 1
        # 使模型最开始等价于普通Concat
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(
        self,
        image,
        dino_features,
        return_gate=False
    ):

        # 1. 检查输入
        if (
            image.ndim != 4
            or image.shape[1:] != (3, 256, 256)
        ):
            raise ValueError(
                f"图像尺寸异常: {tuple(image.shape)}"
            )

        if (
            not isinstance(dino_features, (list, tuple))
            or len(dino_features) != 4
        ):
            raise ValueError(
                "需要4层DINOv3特征"
            )

        B = image.shape[0]

        for i, feat in enumerate(dino_features):
            if feat.shape != (B, 384, 16, 16):
                raise ValueError(
                    f"第{i}层DINOv3特征尺寸异常"
                )

        # 2. 提取取证特征
        forensic_low = self.forensic(image)["low"]

        # [B, 64, 16, 16]

        # 3. 拼接4层DINOv3特征
        dino = torch.cat(
            dino_features,
            dim=1
        )

        # [B, 1536, 16, 16]

        # 4. 构造门控输入
        combined = torch.cat(
            [dino, forensic_low],
            dim=1
        )

        # [B, 1600, 16, 16]

        # 5. 计算空间门控权重
        gate = 2.0 * torch.sigmoid(
            self.gate(combined)
        )

        # [B, 1, 16, 16]
        # 权重范围：(0, 2)

        # 6. 调整取证特征的贡献
        weighted_forensic = forensic_low * gate

        # 7. 融合特征
        fused = torch.cat(
            [dino, weighted_forensic],
            dim=1
        )

        # 8. 使用原有Decoder
        x = self.project(fused)

        x = F.interpolate(
            x,
            size=(64, 64),
            mode="bilinear",
            align_corners=False
        )

        x = self.refine(x)

        x = F.interpolate(
            x,
            size=(256, 256),
            mode="bilinear",
            align_corners=False
        )

        logits = self.head(x)

        if return_gate:
            return logits, gate

        return logits