
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader


class CASIA2Dataset(Dataset):
    """
    CASIA v2.0 图像篡改定位数据集

    输入：RGB 篡改图像
    标签：0/1 二值篡改掩码
    """

    def __init__(self, root, image_size=256):
        self.root = Path(root)
        self.image_size = image_size

        self.img_dir = self.root / "Tp"
        self.mask_dir = self.root / "Gt"

        if not self.img_dir.is_dir():
            raise FileNotFoundError(self.img_dir)
        if not self.mask_dir.is_dir():
            raise FileNotFoundError(self.mask_dir)

        extensions = {
            ".jpg", ".jpeg", ".png",
            ".tif", ".tiff", ".bmp"
        }

        images = sorted(
            p for p in self.img_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in extensions
        )

        masks = {
            p.stem.lower(): p
            for p in self.mask_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in extensions
        }

        self.samples = []
        missing = []

        for img_path in images:
            name = img_path.stem.lower()

            mask_path = (
                masks.get(name + "_gt")
                or masks.get(name)
            )

            if mask_path is None:
                missing.append(img_path.name)
            else:
                self.samples.append(
                    (img_path, mask_path)
                )

        if missing:
            raise RuntimeError(
                f"有 {len(missing)} 张图像找不到掩码："
                f"{missing[:5]}"
            )

        if not self.samples:
            raise RuntimeError("数据集没有有效样本")

        print(f"数据集加载成功：{len(self.samples)} 组")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        img_path, mask_path = self.samples[index]

        with Image.open(img_path) as f:
            image = f.convert("RGB")

        with Image.open(mask_path) as f:
            mask = f.convert("L")

        if image.size != mask.size:
            raise ValueError(
                f"图片与掩码尺寸不一致：{img_path.name}"
            )

        # 图像使用双线性插值
        image = image.resize(
            (self.image_size, self.image_size),
            Image.Resampling.BILINEAR
        )

        # 掩码必须使用最近邻插值
        mask = mask.resize(
            (self.image_size, self.image_size),
            Image.Resampling.NEAREST
        )

        # RGB -> float32 [0, 1]
        image_np = (
            np.asarray(image, dtype=np.float32)
            / 255.0
        )

        image_np = image_np.transpose(2, 0, 1).copy()

        # 掩码转换成 0/1
        mask_np = np.asarray(mask, dtype=np.uint8)

        threshold = 0 if mask_np.max() <= 1 else 127

        mask_np = (
            mask_np > threshold
        ).astype(np.float32)

        # [H,W] -> [1,H,W]
        mask_np = mask_np[None, :, :].copy()

        return {
            "image": torch.from_numpy(image_np),
            "mask": torch.from_numpy(mask_np),
            "name": img_path.name
        }


if __name__ == "__main__":

    ROOT = Path(__file__).resolve().parents[1]
    DATA_ROOT = ROOT / "data" / "CASIA2"

    dataset = CASIA2Dataset(
        root=DATA_ROOT,
        image_size=256
    )

    # Windows 环境先使用 num_workers=0
    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0
    )

    batch = next(iter(loader))

    images = batch["image"]
    masks = batch["mask"]

    print("=" * 45)
    print("CASIA2 PyTorch 数据加载测试")
    print("=" * 45)

    print("图像张量:", images.shape)
    print("掩码张量:", masks.shape)

    print("图像数据类型:", images.dtype)
    print("掩码数据类型:", masks.dtype)

    print("图像范围:",
          images.min().item(),
          images.max().item())

    print("掩码取值:",
          torch.unique(masks).tolist())

    print("样本名称:", batch["name"])

    print("数据加载测试完成！")