
import torch
from torch import nn
from torch.nn import functional as F

from models.forensic_branch import (
    MultiScaleForensicBranch
)


class ConcatFusionModel(nn.Module):
    """
    普通拼接融合模型

    输入：
        image: [B, 3, 256, 256]

        dino_features:
            4个 [B, 384, 16, 16] 特征张量

    输出：
        logits: [B, 1, 256, 256]

    注意：
        输出是原始logits，不是概率图。
    """

    def __init__(self):
        super().__init__()

        # 1. 多尺度取证分支
        self.forensic = MultiScaleForensicBranch()

        # 2. 拼接后的特征投影
        # DINOv3: 384 * 4 = 1536通道
        # Forensic low: 64通道
        # 总计: 1600通道
        self.project = nn.Sequential(
            nn.Conv2d(
                384 * 4 + 64, 96,
                kernel_size=1
            ),
            nn.GELU(),

            nn.Conv2d(
                96, 64,
                kernel_size=3,
                padding=1
            ),
            nn.GELU()
        )

        # 3. 分割特征细化
        self.refine = nn.Sequential(
            nn.Conv2d(
                64, 32,
                kernel_size=3,
                padding=1
            ),
            nn.GELU(),

            nn.Conv2d(
                32, 32,
                kernel_size=3,
                padding=1
            ),
            nn.GELU()
        )

        # 4. 像素级预测
        self.head = nn.Conv2d(
            32, 1,
            kernel_size=1
        )

    def forward(self, image, dino_features):

        # ==================================
        # A. 检查输入
        # ==================================
        if (
            image.ndim != 4
            or image.shape[1:] != (3, 256, 256)
        ):
            raise ValueError(
                f"image尺寸错误: {tuple(image.shape)}"
            )

        if (
            not isinstance(
                dino_features, (list, tuple)
            )
            or len(dino_features) != 4
        ):
            raise ValueError(
                "需要4层DINOv3特征"
            )

        batch_size = image.shape[0]

        for i, feature in enumerate(dino_features):
            if feature.shape != (
                batch_size, 384, 16, 16
            ):
                raise ValueError(
                    f"第{i}层DINOv3特征尺寸错误: "
                    f"{tuple(feature.shape)}"
                )

        # ==================================
        # B. 提取取证特征
        # ==================================
        forensic_features = self.forensic(image)

        # [B, 64, 16, 16]
        forensic_low = forensic_features["low"]

        # ==================================
        # C. 拼接DINOv3四层特征
        # ==================================
        # [B, 1536, 16, 16]
        dino = torch.cat(
            dino_features,
            dim=1
        )

        # ==================================
        # D. 拼接DINOv3与取证特征
        # ==================================
        # [B, 1600, 16, 16]
        x = torch.cat(
            [dino, forensic_low],
            dim=1
        )

        # ==================================
        # E. 特征投影
        # ==================================
        # [B, 64, 16, 16]
        x = self.project(x)

        # ==================================
        # F. 上采样到64x64
        # ==================================
        x = F.interpolate(
            x,
            size=(64, 64),
            mode="bilinear",
            align_corners=False
        )

        # ==================================
        # G. 特征细化
        # ==================================
        # [B, 32, 64, 64]
        x = self.refine(x)

        # ==================================
        # H. 上采样到256x256
        # ==================================
        x = F.interpolate(
            x,
            size=(256, 256),
            mode="bilinear",
            align_corners=False
        )

        # ==================================
        # I. 输出预测logits
        # ==================================
        # [B, 1, 256, 256]
        logits = self.head(x)

        return logits