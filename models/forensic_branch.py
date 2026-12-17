
import torch
from torch import nn
from torch.nn import functional as F


# ==========================================
# 1. 基础卷积模块
# ==========================================
class ConvGNAct(nn.Module):
    """
    Conv2d + GroupNorm + GELU

    使用 GroupNorm，适合较小 Batch Size。
    """

    def __init__(
        self,
        in_ch,
        out_ch,
        kernel_size=3,
        stride=1,
        dilation=1
    ):
        super().__init__()

        padding = (kernel_size // 2) * dilation

        self.net = nn.Sequential(
            nn.Conv2d(
                in_channels=in_ch,
                out_channels=out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=False
            ),

            nn.GroupNorm(
                num_groups=8,
                num_channels=out_ch
            ),

            nn.GELU()
        )

    def forward(self, x):
        return self.net(x)


# ==========================================
# 2. 多尺度取证特征分支
# ==========================================
class MultiScaleForensicBranch(nn.Module):
    """
    输入:
        image: [B, 3, 256, 256]
        RGB值域: [0, 1]

    输出:
        high: [B, 64, 64, 64]
        low:  [B, 64, 16, 16]

    high 用于高分辨率细节融合。
    low  用于与 DINOv3 特征对齐。
    """

    def __init__(self):
        super().__init__()

        # RGB + 高频残差 = 6通道
        # 256 -> 128
        self.stem = ConvGNAct(
            6, 24,
            kernel_size=3,
            stride=2
        )

        # 128 -> 64
        self.down64 = ConvGNAct(
            24, 48,
            kernel_size=3,
            stride=2
        )

        # ==================================
        # 三条多尺度卷积分支
        # ==================================

        # 3x3：局部纹理
        self.path3 = ConvGNAct(
            48, 32,
            kernel_size=3
        )

        # 5x5：较大邻域
        self.path5 = ConvGNAct(
            48, 32,
            kernel_size=5
        )

        # 3x3 空洞卷积：扩大感受野
        self.path_dilated = ConvGNAct(
            48, 32,
            kernel_size=3,
            dilation=2
        )

        # 拼接得到96通道，再压缩到64通道
        self.merge = ConvGNAct(
            96, 64,
            kernel_size=1
        )

        # 64 -> 32
        self.down32 = ConvGNAct(
            64, 64,
            kernel_size=3,
            stride=2
        )

        # 32 -> 16
        self.down16 = ConvGNAct(
            64, 64,
            kernel_size=3,
            stride=2
        )

    # ======================================
    # 3. 前向传播
    # ======================================
    def forward(self, image):

        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError(
                "image需要是[B, 3, H, W]"
            )

        if image.shape[-2:] != (256, 256):
            raise ValueError(
                "当前版本只支持256x256输入"
            )

        # ==================================
        # A. 高频残差提取
        # ==================================
        # 先进行5x5均值平滑
        blur = F.avg_pool2d(
            F.pad(
                image,
                (2, 2, 2, 2),
                mode="reflect"
            ),
            kernel_size=5,
            stride=1
        )

        # 原图减去平滑图
        residual = image - blur

        # 将RGB和残差拼接
        # [B, 6, 256, 256]
        x = torch.cat(
            [image, residual],
            dim=1
        )

        # ==================================
        # B. 基础特征提取
        # ==================================
        # [B, 24, 128, 128]
        x = self.stem(x)

        # [B, 48, 64, 64]
        x = self.down64(x)

        # ==================================
        # C. 多尺度特征提取
        # ==================================
        f3 = self.path3(x)
        f5 = self.path5(x)
        fd = self.path_dilated(x)

        # [B, 96, 64, 64]
        multi = torch.cat(
            [f3, f5, fd],
            dim=1
        )

        # [B, 64, 64, 64]
        high = self.merge(multi)

        # ==================================
        # D. 提取低分辨率特征
        # ==================================
        # [B, 64, 32, 32]
        low = self.down32(high)

        # [B, 64, 16, 16]
        low = self.down16(low)

        return {
            "high": high,
            "low": low
        }