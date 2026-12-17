# -*- coding: utf-8 -*-
"""
Native-resolution mask-guided zoom crops for original CASIA2 training images.
Reads train only; NEVER val images for crops or test data.
Creates a NEW offline feature cache. Does not touch old caches or checkpoints.

PREVIEW (no GPU / no new feature cache):
  python scripts/cache_zoom_features.py --mode preview
FULL (frozen DINOv3 feature extraction):
  python scripts/cache_zoom_features.py --mode full

Zoom strategy: selected TRAIN samples with GT mask area <5% at 256x256.
Crop a rectangle from the original native-resolution RGB and mask, preserving
the source aspect ratio. Scale= max(.45, 1.6*bbox_w/W, 1.6*bbox_h/H).
Skip samples needing crop scale >.85. Resize crop to 256x256, extract
DINOv3 [2,5,8,11] features. Only eligible samples get new cache entries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.dataset import CASIA2Dataset

TRAIN_CACHE = ROOT / "data" / "feature_cache"
TRAIN_LIST = ROOT / "data" / "splits" / "train.txt"
DATA = ROOT / "data" / "CASIA2"
REPO = ROOT / "third_party" / "dinov3"
WEIGHTS = ROOT / "weights" / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
OUT = ROOT / "data" / "feature_cache_zoom_v1"
PREVIEW_DIR = ROOT / "results" / "baseline_zoom_v1"
IMAGE_SIZE = 256
AREA_LIMIT = 0.05
MIN_SCALE = 0.45
BBOX_MARGIN = 1.60
MAX_SCALE = 0.85
FEATURE_LAYERS = [2, 5, 8, 11]
FEATURE_SHAPE = (4, 384, 16, 16)

if hasattr(Image, "Resampling"):
    BILINEAR = Image.Resampling.BILINEAR
    NEAREST = Image.Resampling.NEAREST
else:
    BILINEAR = Image.BILINEAR
    NEAREST = Image.NEAREST


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def threshold_mask(arr):
    a = np.asarray(arr, dtype=np.uint8)
    threshold = 0 if a.max() <= 1 else 127
    return a > threshold


def check_inputs():
    for p in (TRAIN_LIST, TRAIN_CACHE / "train_meta.json",
              TRAIN_CACHE / "train_masks.npy", REPO / "hubconf.py",
              WEIGHTS, ROOT / "datasets" / "dataset.py"):
        if not p.is_file():
            raise FileNotFoundError(p)
    meta_file = TRAIN_CACHE / "train_meta.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    names = meta.get("names")
    train_names = [
        x.strip()
        for x in TRAIN_LIST.read_text(encoding="utf-8-sig").splitlines()
        if x.strip()
    ]
    if (not isinstance(names, list) or len(names) != 4363
            or len(set(names)) != len(names) or len(set(train_names)) != 4363
            or set(names) != set(train_names)):
        raise RuntimeError("原始训练缓存与 train.txt 不匹配（预期4363张）")
    if meta.get("image_size") != IMAGE_SIZE:
        raise RuntimeError("原始训练缓存的图像尺寸不是256")
    masks = np.load(TRAIN_CACHE / "train_masks.npy", mmap_mode="r")
    if masks.shape != (4363, 1, 256, 256):
        raise RuntimeError(f"训练掩码缓存形状异常: {masks.shape}")
    ds = CASIA2Dataset(DATA, image_size=IMAGE_SIZE)
    lookup = {img.name: (img, gt) for img, gt in ds.samples}
    if len(lookup) != len(ds.samples):
        raise RuntimeError("CASIA2Dataset中存在同名图像")
    if set(names) - set(lookup):
        raise RuntimeError("缓存中的部分训练图片在数据集里不存在")
    return names, masks, lookup


def choose_crop(img_path, mask_path, reference_mask):
    with Image.open(img_path) as src:
        W, H = src.size
    with Image.open(mask_path) as src:
        mask = src.convert("L")
    if mask.size != (W, H):
        raise RuntimeError(f"图片与掩码原始尺寸不一致: {img_path.name}")

    # Verify the original cache mask uses exactly this mask convention.
    resized_full = mask.resize((IMAGE_SIZE, IMAGE_SIZE), NEAREST)
    check = threshold_mask(np.asarray(resized_full))
    if not np.array_equal(check, reference_mask):
        raise RuntimeError(f"原生掩码与原始特征缓存不一致: {img_path.name}")

    native = threshold_mask(np.asarray(mask))
    ys, xs = np.where(native)
    if not xs.size:
        return None

    bx0, bx1 = int(xs.min()), int(xs.max()) + 1
    by0, by1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = bx1 - bx0, by1 - by0
    scale = max(MIN_SCALE, BBOX_MARGIN*bw/W, BBOX_MARGIN*bh/H)
    if scale > MAX_SCALE:
        return None

    cw = max(1, min(W, int(math.ceil(scale*W))))
    ch = max(1, min(H, int(math.ceil(scale*H))))
    center_x = (bx0 + bx1) / 2.0
    center_y = (by0 + by1) / 2.0
    x0 = max(0, min(W-cw, int(round(center_x - cw/2.0))))
    y0 = max(0, min(H-ch, int(round(center_y - ch/2.0))))
    cropbox = (x0, y0, x0+cw, y0+ch)
    # Confirm the entire native GT mask remains inside the crop.
    if not (x0 <= bx0 and x0+cw >= bx1 and y0 <= by0 and y0+ch >= by1):
        return None

    cropped_mask = mask.crop(cropbox).resize((IMAGE_SIZE, IMAGE_SIZE), NEAREST)
    zoom_mask = threshold_mask(np.asarray(cropped_mask))
    if not zoom_mask.any():
        return None
    return cropbox


def collect():
    names, masks, lookup = check_inputs()
    accepted = []
    eligible = 0
    skipped = 0
    for i, name in enumerate(names):
        original_mask = np.asarray(masks[i, 0]) >= .5
        area = float(original_mask.mean())
        if not (0 < area < AREA_LIMIT):
            continue
        eligible += 1
        img_path, mask_path = lookup[name]
        cropbox = choose_crop(img_path, mask_path, original_mask)
        if cropbox is None:
            skipped += 1
            continue
        accepted.append({
            "name": name, "original_index": i, "area_ratio": area,
            "crop_box": list(cropbox),
        })
        if eligible % 500 == 0:
            print(f"扫描候选: {eligible} | 可裁剪: {len(accepted)}", flush=True)
    print(
        f"训练集总数: {len(names)} | 小于5%: {eligible} | "
        f"适合局部裁剪: {len(accepted)} | 无法安全裁剪: {skipped}",
        flush=True,
    )
    if not accepted:
        raise RuntimeError("没有找到可用裁剪样本")
    return accepted, lookup, names


def crop_pair(entry, lookup):
    img_path, mask_path = lookup[entry["name"]]
    cropbox = tuple(entry["crop_box"])
    with Image.open(img_path) as src:
        img = src.convert("RGB").crop(cropbox).resize(
            (IMAGE_SIZE, IMAGE_SIZE), BILINEAR
        )
    with Image.open(mask_path) as src:
        mask = src.convert("L").crop(cropbox).resize(
            (IMAGE_SIZE, IMAGE_SIZE), NEAREST
        )
    rgb = np.asarray(img, dtype=np.uint8)
    y = threshold_mask(np.asarray(mask)).astype(np.uint8)
    if y.sum() == 0:
        raise RuntimeError(f"裁剪后的GT掩码为空: {entry['name']}")
    return rgb, y


def overlay(rgb, label):
    rgb2 = rgb.astype(np.float32)
    rgb2[label > 0] = (
            0.5 * rgb2[label > 0]
            + 0.5 * np.array([238, 62, 70], dtype=np.float32)
    )
    return Image.fromarray(rgb2.clip(0, 255).astype(np.uint8))


def save_preview(entries, lookup):
    count = min(12, len(entries))
    # Spread samples across the candidate list instead of taking only first ones.
    chosen = [entries[j] for j in np.linspace(
        0, len(entries)-1, count, dtype=int
    )]
    canvas = Image.new("RGB", (IMAGE_SIZE * 4, count * 289 + 42), "white")
    draw = ImageDraw.Draw(canvas)
    for col, text in enumerate(
        ("Original RGB", "Original GT", "Zoom crop", "Zoom GT")
    ):
        draw.text((col*256 + 7, 7), text, fill=(25, 55, 65))
    draw.text((8, 24), "Red = tampered pixels; previews are training data only.",
              fill=(75, 85, 90))
    for row, entry in enumerate(chosen):
        img_path, mask_path = lookup[entry["name"]]
        with Image.open(img_path) as src:
            original = src.convert("RGB").resize((256,256), BILINEAR)
        with Image.open(mask_path) as src:
            original_mask = threshold_mask(np.asarray(
                src.convert("L").resize((256,256), NEAREST)
            )).astype(np.uint8)
        rgb, y = crop_pair(entry, lookup)
        panes = (
            original,
            overlay(np.asarray(original), original_mask),
            Image.fromarray(rgb),
            overlay(rgb,y),
        )
        top = 42 + row*289
        draw.text((7,top), entry["name"][:89], fill=(29, 55, 62))
        draw.text((7,top+15),
                  f"GT={entry['area_ratio']:.2%}; crop={entry['crop_box']}",
                  fill=(80,85,90))
        for col, im in enumerate(panes):
            canvas.paste(im, (col*256, top+33))
    PREVIEW_DIR.mkdir(parents=True,exist_ok=True)
    p = PREVIEW_DIR / "zoom_crop_preview.png"
    canvas.save(p)
    print("预览图:", p)
    return p


def signature(entries):
    w = WEIGHTS.stat()
    return {
        "transform": "native_resolution_mask_guided_zoom_v1",
        "image_size": IMAGE_SIZE,
        "layers": FEATURE_LAYERS,
        "area_limit": AREA_LIMIT,
        "min_scale": MIN_SCALE,
        "bbox_margin": BBOX_MARGIN,
        "max_scale": MAX_SCALE,
        "original_train_meta_sha256": sha256(TRAIN_CACHE / "train_meta.json"),
        "train_split_sha256": sha256(TRAIN_LIST),
        "dataset_py_sha256": sha256(ROOT / "datasets" / "dataset.py"),
        "weights_size": w.st_size,
        "weights_mtime_ns": w.st_mtime_ns,
        "names": [e["name"] for e in entries],
        "original_indices": [e["original_index"] for e in entries],
        "crop_boxes": [e["crop_box"] for e in entries],
    }


def run_full(entries, lookup):
    sig = signature(entries)
    fpath = OUT / "train_features.npy"
    mpath = OUT / "train_masks.npy"
    meta_path = OUT / "train_meta.json"
    tmp_feat = OUT / "train_features.npy.partial"
    tmp_mask = OUT / "train_masks.npy.partial"

    if all(p.is_file() for p in (fpath, mpath, meta_path)):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            f = np.load(fpath, mmap_mode="r")
            m = np.load(mpath, mmap_mode="r")
            if (meta == sig and f.shape == (len(entries),*FEATURE_SHAPE)
                    and f.dtype == np.float16
                    and m.shape == (len(entries),1,IMAGE_SIZE,IMAGE_SIZE)
                    and m.dtype == np.uint8):
                print("已有完整Zoom缓存，签名校验通过，无需重复生成。")
                return
        except (ValueError, OSError, KeyError, json.JSONDecodeError):
            pass
        raise FileExistsError(
            "Zoom缓存目录中已有文件，但签名/形状不匹配。"
            "请先备份或更换 OUT 名称，绝不覆盖旧实验。"
        )
    for p in (fpath, mpath, meta_path, tmp_feat, tmp_mask):
        if p.exists():
            raise FileExistsError(
                f"发现未完成或旧的Zoom缓存文件: {p}。"
                "请先确认再清理此新缓存文件，原始缓存不要动。"
            )

    OUT.mkdir(parents=True, exist_ok=True)
    estimated_gb = len(entries)*(np.prod(FEATURE_SHAPE)*2+256*256)/1024**3
    print(f"需要新增磁盘空间约 {estimated_gb:.2f} GiB + 临时文件开销")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("冻结 DINOv3 设备:", dev)
    backbone = torch.hub.load(
        str(REPO), "dinov3_vits16", source="local", weights=str(WEIGHTS)
    ).to(dev).eval()
    backbone.requires_grad_(False)
    mean = torch.tensor([.485,.456,.406], device=dev).view(1,3,1,1)
    std = torch.tensor([.229,.224,.225], device=dev).view(1,3,1,1)

    feats = np.lib.format.open_memmap(
        tmp_feat, mode="w+", dtype=np.float16,
        shape=(len(entries), *FEATURE_SHAPE)
    )
    labels = np.lib.format.open_memmap(
        tmp_mask, mode="w+", dtype=np.uint8,
        shape=(len(entries), 1, IMAGE_SIZE, IMAGE_SIZE)
    )
    with torch.inference_mode():
        for i, entry in enumerate(entries):
            rgb, gt = crop_pair(entry, lookup)
            x = torch.from_numpy(rgb.copy()).permute(2,0,1).unsqueeze(0).to(
                dev, dtype=torch.float32
            )/255.0
            x = (x-mean)/std
            layers = backbone.get_intermediate_layers(
                x, n=FEATURE_LAYERS, reshape=True, norm=True
            )
            tensor = torch.stack([t[0] for t in layers], dim=0)
            if tensor.shape != FEATURE_SHAPE or not torch.isfinite(tensor).all():
                raise RuntimeError(f"特征形状或数值异常: {entry['name']}")
            feats[i] = tensor.to(torch.float16).cpu().numpy()
            labels[i,0] = gt
            if (i+1)%100 == 0 or i+1==len(entries):
                print(f"局部裁剪特征生成: {i+1}/{len(entries)}",flush=True)
    feats.flush()
    labels.flush()
    del feats, labels, backbone
    os.replace(tmp_feat, fpath)
    os.replace(tmp_mask, mpath)
    meta_temp = OUT / "train_meta.json.partial"
    meta_temp.write_text(json.dumps(sig,ensure_ascii=False,indent=2),encoding="utf-8")
    os.replace(meta_temp,meta_path)
    print("Zoom特征缓存完成:", OUT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("preview","full"),default="preview")
    args = parser.parse_args()
    entries, lookup, _ = collect()
    save_preview(entries, lookup)
    if args.mode == "full":
        run_full(entries, lookup)
    else:
        print("本次只生成预览图，没有提取DINOv3特征。")
    print("未读取验证图片/测试数据，未更改原始缓存或模型。")


if __name__ == "__main__":
    main()
