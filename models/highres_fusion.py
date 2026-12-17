import torch
from torch import nn
from torch.nn import functional as F

from models.concat_fusion import ConcatFusionModel


class HighResFusionModel(ConcatFusionModel):
    """
    ConcatFusionModel + one high-resolution forensic skip connection.

    Low forensic features:  [B, 64, 16, 16]
    High forensic features: [B, 64, 64, 64]
    DINOv3 features: 4 x [B, 384, 16, 16]

    Compared with ConcatFusionModel, the only new trainable layer
    is a 1x1 convolution that injects high-resolution features.
    """

    def __init__(self):
        super().__init__()

        # Project 64 high-resolution forensic channels into the
        # 64-channel feature map immediately before self.refine.
        self.high_adapter = nn.Conv2d(
            in_channels=64,
            out_channels=64,
            kernel_size=1,
            bias=True,
        )

        # Start with a zero-valued skip connection. At initialization,
        # this model produces the same output as the original Concat
        # model, provided all shared weights are identical.
        nn.init.zeros_(self.high_adapter.weight)
        nn.init.zeros_(self.high_adapter.bias)

    def forward(self, image, dino_features):
        if image.ndim != 4 or tuple(image.shape[1:]) != (3, 256, 256):
            raise ValueError(f"RGB image shape must be [B,3,256,256], got {tuple(image.shape)}")

        if not isinstance(dino_features, (list, tuple)) or len(dino_features) != 4:
            raise ValueError("Expected four DINOv3 feature maps")

        batch_size = image.shape[0]
        for i, feat in enumerate(dino_features):
            if tuple(feat.shape) != (batch_size, 384, 16, 16):
                raise ValueError(f"DINOv3 feature {i} has wrong shape: {tuple(feat.shape)}")

        forensic = self.forensic(image)
        low = forensic["low"]   # [B, 64, 16, 16]
        high = forensic["high"] # [B, 64, 64, 64]

        dino = torch.cat(dino_features, dim=1)       # [B, 1536, 16, 16]
        fused = torch.cat([dino, low], dim=1)        # [B, 1600, 16, 16]

        x = self.project(fused)                      # [B, 64, 16, 16]
        x = F.interpolate(
            x, size=high.shape[-2:],
            mode="bilinear", align_corners=False
        )                                            # [B, 64, 64, 64]

        # New high-resolution skip connection
        x = x + self.high_adapter(high)              # [B, 64, 64, 64]

        x = self.refine(x)                           # [B, 32, 64, 64]
        x = F.interpolate(
            x, size=image.shape[-2:],
            mode="bilinear", align_corners=False
        )                                            # [B, 32, 256, 256]
        return self.head(x)                          # [B, 1, 256, 256]
