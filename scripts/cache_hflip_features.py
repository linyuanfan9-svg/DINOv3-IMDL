"""冻结 DINOv3 离线生成训练集的水平翻转特征，先 DEBUG 再 FULL。"""
from pathlib import Path
import sys
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.dataset import CASIA2Dataset

DEBUG = False
DEBUG_COUNT = 16
DATA = ROOT / "data" / "CASIA2"
CACHE = ROOT / "data" / "feature_cache"
OUT = ROOT / "data" / ("feature_cache_hflip_debug" if DEBUG else "feature_cache_hflip")
SPLIT = ROOT / "data" / "splits" / "train.txt"
REPO = ROOT / "third_party" / "dinov3"
WEIGHTS = ROOT / "weights" / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    print("设备:", DEVICE, "| 模式:", "DEBUG" if DEBUG else "FULL", flush=True)
    meta_path = CACHE / "train_meta.json"
    for p in (meta_path, CACHE / "train_masks.npy", SPLIT, REPO / "hubconf.py", WEIGHTS):
        if not p.is_file():
            raise FileNotFoundError(p)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    all_names = meta["names"]
    split_names = [x.strip() for x in SPLIT.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    if len(all_names) != 4363 or len(set(all_names)) != 4363 or set(all_names) != set(split_names):
        raise RuntimeError("原始缓存与 train.txt 不一致")
    if meta.get("image_size") != 256:
        raise RuntimeError("原始缓存尺寸不是 256")
    names = all_names[:DEBUG_COUNT] if DEBUG else all_names
    orig_masks = np.load(CACHE / "train_masks.npy", mmap_mode="r")
    if orig_masks.shape != (4363, 1, 256, 256):
        raise RuntimeError(f"原始掩码缓存异常: {orig_masks.shape}")

    ds = CASIA2Dataset(DATA, image_size=256)
    lookup = {}
    for i, (path, _) in enumerate(ds.samples):
        if path.name in lookup:
            raise RuntimeError(f"存在重复文件名: {path.name}")
        lookup[path.name] = i
    if set(names) - set(lookup):
        raise RuntimeError("部分缓存图片在 CASIA2Dataset 中不存在")

    OUT.mkdir(parents=True, exist_ok=True)
    fpath, mpath, jpath = (
        OUT / "train_features.npy",
        OUT / "train_masks.npy",
        OUT / "train_meta.json",
    )
    w = WEIGHTS.stat()
    signature = {
        "transform": "horizontal_flip_rgb_mask", "names": names,
        "image_size": 256, "weight_size": w.st_size,
        "weight_mtime_ns": w.st_mtime_ns,
        "dataset_code_mtime_ns": (ROOT / "datasets" / "dataset.py").stat().st_mtime_ns,
    }
    if all(p.exists() for p in (fpath, mpath, jpath)):
        try:
            old = json.loads(jpath.read_text(encoding="utf-8"))
            f = np.load(fpath, mmap_mode="r")
            m = np.load(mpath, mmap_mode="r")
            if (old == signature and f.shape == (len(names), 4, 384, 16, 16)
                    and f.dtype == np.float16
                    and m.shape == (len(names), 1, 256, 256) and m.dtype == np.uint8):
                print("缓存已存在且校验通过，可以直接复用。")
                return
        except (OSError, ValueError):
            pass

    if not DEBUG:
        print(f"本次新增缓存预计约 {len(names) * (4*384*16*16*2+256*256)/1024**3:.2f} GiB")
    print("加载冻结的 DINOv3，生成水平翻转特征 ...", flush=True)
    jpath.unlink(missing_ok=True)
    backbone = torch.hub.load(
        str(REPO), "dinov3_vits16", source="local", weights=str(WEIGHTS)
    ).to(DEVICE).eval()
    backbone.requires_grad_(False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

    features = np.lib.format.open_memmap(
        fpath, mode="w+", dtype=np.float16,
        shape=(len(names), 4, 384, 16, 16)
    )
    masks = np.lib.format.open_memmap(
        mpath, mode="w+", dtype=np.uint8,
        shape=(len(names), 1, 256, 256)
    )
    with torch.inference_mode():
        for pos, name in enumerate(names):
            sample = ds[lookup[name]]
            image, mask = sample["image"], sample["mask"]
            if sample["name"] != name or image.shape != (3, 256, 256) or mask.shape != (1, 256, 256):
                raise RuntimeError(f"图片或掩码异常: {name}")
            if not np.array_equal(mask.numpy() >= 0.5, orig_masks[pos] >= 0.5):
                raise RuntimeError(f"掩码与原始缓存不一致: {name}")
            # CHW: 轴2是宽度轴；RGB与Mask执行相同翻转。
            flipped_image = torch.flip(image, dims=[2])
            flipped_mask = torch.flip(mask, dims=[2])
            x = (flipped_image.unsqueeze(0).to(DEVICE, dtype=torch.float32) - mean) / std
            layers = backbone.get_intermediate_layers(
                x, n=[2, 5, 8, 11], reshape=True, norm=True
            )
            feat = torch.stack([layer[0] for layer in layers], dim=0)
            if feat.shape != (4, 384, 16, 16) or not torch.isfinite(feat).all().item():
                raise RuntimeError(f"DINOv3 特征异常: {name}")
            features[pos] = feat.to(torch.float16).cpu().numpy()
            masks[pos] = (flipped_mask.numpy() >= 0.5).astype(np.uint8)
            if (pos + 1) % 50 == 0 or pos == 0 or pos + 1 == len(names):
                print(f"完成: {pos+1}/{len(names)}", flush=True)

    features.flush()
    masks.flush()
    del features, masks
    temp = OUT / "train_meta.json.tmp"
    temp.write_text(json.dumps(signature, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(jpath)
    print("缓存已完成。文件夹:", OUT)
    print("没有修改原始训练缓存、验证集或测试集。")


if __name__ == "__main__":
    main()
