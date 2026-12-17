# -*- coding: utf-8 -*-
"""
CASIA2 Baseline + native-resolution mask-guided zoom augmentation.

- 4363 original TRAIN samples once per epoch, exactly as original Baseline.
- Eligible small-mask train samples pick ORIGINAL or ZOOM feature view at 50%.
- SAME frozen DINOv3 features [2,5,8,11], SAME SimpleDecoder,
  SAME BCE+Dice, AdamW, batch size 8, 30 epochs, patience 7 and LR=3e-4.
- Validation uses the original 382 full-image val features (never cropped).
- All checkpoints, logs and final area summaries have NEW unique paths.
- No test data, no retraining of DINOv3, no modification of prior experiments.

Requires cache_zoom_features.py --mode full to complete first.

Run:
  python scripts/train_baseline_zoom.py --mode smoke
  python scripts/train_baseline_zoom.py --mode train
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train_baseline as base

SEED = 42
IMAGE_SIZE = 256
BATCH_SIZE = 8
EPOCHS = 30
PATIENCE = 7
LR = 3e-4
WEIGHT_DECAY = 1e-4
THRESHOLD = 0.5
ZOOM_PROBABILITY = 0.5

ORIGINAL_CACHE = ROOT / "data" / "feature_cache"
ZOOM_CACHE = ROOT / "data" / "feature_cache_zoom_v1"
SPLITS = ROOT / "data" / "splits"
OUT_CKPT = ROOT / "checkpoints" / "baseline_zoom_v1"
OUT_RESULTS = ROOT / "results" / "baseline_zoom_v1"
BEST_PATH = OUT_CKPT / "baseline_zoom_best.pth"
LOG_PATH = OUT_RESULTS / "training_log.csv"
AREA_PATH = OUT_RESULTS / "best_by_area.csv"
CONFIG_PATH = OUT_RESULTS / "run_config.json"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def open_original(split):
    meta_path = ORIGINAL_CACHE / f"{split}_meta.json"
    features_path = ORIGINAL_CACHE / f"{split}_features.npy"
    masks_path = ORIGINAL_CACHE / f"{split}_masks.npy"
    split_path = SPLITS / f"{split}.txt"
    for p in (meta_path, features_path, masks_path, split_path):
        if not p.is_file():
            raise FileNotFoundError(p)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    names = meta.get("names")
    expected = [x.strip() for x in split_path.read_text("utf-8-sig").splitlines()
                if x.strip()]
    n = 4363 if split == "train" else 382
    if (not isinstance(names,list) or len(names) != n
            or len(set(names)) != n
            or len(expected) != n or len(set(expected)) != n
            or set(names) != set(expected)):
        raise RuntimeError(f"{split} 缓存与划分不一致，预期{n}张")
    if meta.get("image_size") != IMAGE_SIZE:
        raise RuntimeError("原始缓存image_size应为256")
    f = np.load(features_path,mmap_mode="r")
    m = np.load(masks_path,mmap_mode="r")
    if f.shape != (n,4,384,16,16) or f.dtype != np.float16:
        raise RuntimeError(f"原始{split}特征格式错误: {f.shape} {f.dtype}")
    if m.shape != (n,1,256,256) or m.dtype != np.uint8:
        raise RuntimeError(f"原始{split}掩码格式错误: {m.shape} {m.dtype}")
    return f,m,names


def open_zoom(original_names, original_mask):
    meta_path = ZOOM_CACHE / "train_meta.json"
    features_path = ZOOM_CACHE / "train_features.npy"
    masks_path = ZOOM_CACHE / "train_masks.npy"
    for p in (meta_path,features_path,masks_path):
        if not p.is_file():
            raise FileNotFoundError(
                f"{p} 不存在；请先运行 cache_zoom_features.py --mode full"
            )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("transform") != "native_resolution_mask_guided_zoom_v1":
        raise RuntimeError("Zoom缓存生成方式不匹配")
    if meta.get("original_train_meta_sha256") != sha256(
        ORIGINAL_CACHE / "train_meta.json"
    ):
        raise RuntimeError("Zoom缓存与原始训练元数据不匹配")
    if meta.get("train_split_sha256") != sha256(SPLITS / "train.txt"):
        raise RuntimeError("Zoom缓存与train.txt不匹配")
    names = meta.get("names")
    original_indices = meta.get("original_indices")
    if (not isinstance(names,list) or not isinstance(original_indices,list)
            or len(names) == 0 or len(names) != len(original_indices)
            or len(set(names)) != len(names)):
        raise RuntimeError("Zoom缓存中的name/index映射异常")
    for name,original_index in zip(names,original_indices):
        if not isinstance(original_index,int) or not (0<=original_index<len(original_names)):
            raise RuntimeError("Zoom缓存original_index越界")
        if original_names[original_index] != name:
            raise RuntimeError(f"Zoom缓存顺序不匹配: {name}")
        # Zoom is only allowed for TRAIN data with GT ratio < 5%.
        ratio = float(np.asarray(original_mask[original_index,0]).mean())
        if not (0 < ratio < .05):
            raise RuntimeError(f"Zoom缓存样本面积非小区域: {name}")

    n = len(names)
    feat = np.load(features_path,mmap_mode="r")
    mask = np.load(masks_path,mmap_mode="r")
    if feat.shape != (n,4,384,16,16) or feat.dtype != np.float16:
        raise RuntimeError("Zoom特征形状或dtype异常")
    if mask.shape != (n,1,256,256) or mask.dtype != np.uint8:
        raise RuntimeError("Zoom掩码形状或dtype异常")
    mapping = np.full(len(original_names), -1, dtype=np.int32)
    for i, index in enumerate(original_indices):
        mapping[index] = i
    print(f"Zoom已缓存: {n}张 / 全部训练图片: {len(original_names)}张")
    return feat,mask,mapping,meta


def mixed_batch(orig_feat,orig_mask,zoom_feat,zoom_mask,ids,zoom_flags,zoom_map):
    f = np.array(orig_feat[ids],copy=True)
    y = np.array(orig_mask[ids],copy=True)
    if zoom_flags.any():
        zoom_ids = zoom_map[ids[zoom_flags]]
        if (zoom_ids < 0).any():
            raise RuntimeError("Zoom选择了不存在缓存的图片")
        f[zoom_flags] = np.asarray(zoom_feat[zoom_ids])
        y[zoom_flags] = np.asarray(zoom_mask[zoom_ids])
    features = torch.from_numpy(f).to(base.device, dtype=torch.float32)
    masks = torch.from_numpy(y).to(base.device, dtype=torch.float32)
    return [features[:,layer] for layer in range(4)], masks


def smoke(orig_feat,orig_mask,zoom_feat,zoom_mask,zoom_map):
    rng = np.random.default_rng(SEED)
    eligible = np.where(zoom_map >= 0)[0]
    ordinary = np.where(zoom_map < 0)[0]
    if len(eligible)==0:
        raise RuntimeError("未找到Zoom增强样本")
    selected = np.concatenate([eligible[:4],ordinary[:4]])
    if len(selected) < 2:
        raise RuntimeError("Smoke Test样本不足")
    selected = selected[:BATCH_SIZE]
    flags = zoom_map[selected]>=0
    features,masks = mixed_batch(
        orig_feat,orig_mask,zoom_feat,zoom_mask,selected,flags,zoom_map
    )
    model = base.SimpleDecoder().to(base.device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WEIGHT_DECAY)
    model.train()
    logits = model(features)
    loss = base.segmentation_loss(logits,masks)
    if not torch.isfinite(loss):
        raise RuntimeError("SMOKE loss异常")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grads = sum(1 for p in model.parameters() if
                p.grad is not None and torch.count_nonzero(p.grad).item()>0)
    optimizer.step()
    print(
        f"SMOKE通过 | batch={len(selected)} | 裁剪增强={flags.sum()} | "
        f"loss={loss.item():.5f} | 非零梯度参数张量={grads}"
    )
    if grads==0:
        raise RuntimeError("Decoder没有梯度，不能正式训练")
    print("未训练完整epoch；没有保存/覆盖任何权重或日志。")


def final_area_report(model,val_feat,val_mask):
    # Reuse the already validated validation area evaluation procedure.
    import analyze_baseline_hflip as analyzer
    groups = analyzer.get_area_groups(val_mask)
    _, area_rows = analyzer.evaluate_val(model,val_feat,val_mask,groups)
    with AREA_PATH.open("w", newline="", encoding="utf-8-sig") as out:
        writer=csv.writer(out)
        writer.writerow(["area_group","count","micro_f1","micro_iou","macro_f1"])
        for row in area_rows:
            writer.writerow([
                row["group"],row["count"],row["micro_f1"],
                row["micro_iou"],row["macro_f1"]
            ])
    print("最佳模型分面积F1:")
    for row in area_rows:
        print(f'  {row["group"]:>6}: n={row["count"]}, MicroF1={row["micro_f1"]:.4f}')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=("smoke","train"),default="smoke")
    args=parser.parse_args()
    print("设备:",base.device,"| 实验: Mask-Guided Native Zoom")
    if base.device.type != "cuda":
        raise RuntimeError("请使用之前已验证的dinov3_imdl CUDA Python环境")
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    orig_feat,orig_mask,train_names=open_original("train")
    val_feat,val_mask,val_names=open_original("val")
    if set(train_names)&set(val_names):
        raise RuntimeError("训练和验证图片名称重合")
    zoom_feat,zoom_mask,zoom_map,zoom_meta=open_zoom(train_names,orig_mask)
    print(f"Train={len(train_names)} | Val={len(val_names)} | ZoomEligible={(zoom_map>=0).sum()}")
    if args.mode=="smoke":
        smoke(orig_feat,orig_mask,zoom_feat,zoom_mask,zoom_map)
        return

    # Original Baseline/HFlip weight paths remain untouched.
    for p in (BEST_PATH,LOG_PATH,CONFIG_PATH,AREA_PATH):
        if p.exists():
            raise FileExistsError(
                f"新实验结果已存在: {p}。为避免覆盖，请不要重复运行同一实验名称。"
            )
    OUT_CKPT.mkdir(parents=True,exist_ok=True)
    OUT_RESULTS.mkdir(parents=True,exist_ok=True)

    config={
        "experiment":"Baseline + native-resolution mask-guided zoom",
        "seed":SEED,"epochs":EPOCHS,"patience":PATIENCE,
        "batch_size":BATCH_SIZE,"lr":LR,"weight_decay":WEIGHT_DECAY,
        "zoom_probability_for_eligible":ZOOM_PROBABILITY,
        "zoom_eligible":int((zoom_map>=0).sum()),
        "train_count":len(train_names),"val_count":len(val_names),
        "original_cache_meta_sha256":sha256(ORIGINAL_CACHE/"train_meta.json"),
        "zoom_cache_meta_sha256":sha256(ZOOM_CACHE/"train_meta.json"),
        "threshold":THRESHOLD,
        "initial_decoder":"from scratch, same seed as Baseline",
        "validation":"whole images only, no GT-guided crop",
        "limitations":"Potential source overlap candidates in current train/val split",
    }
    CONFIG_PATH.write_text(
        json.dumps(config,ensure_ascii=False,indent=2),encoding="utf-8"
    )

    decoder=base.SimpleDecoder().to(base.device)
    optimizer=torch.optim.AdamW(
        decoder.parameters(),lr=LR,weight_decay=WEIGHT_DECAY
    )
    rng=np.random.default_rng(SEED)
    best_f1,best_epoch,stale=-1.0,0,0

    with LOG_PATH.open("w",newline="",encoding="utf-8-sig") as out:
        writer=csv.writer(out)
        writer.writerow([
            "epoch","train_loss","val_loss","val_micro_f1",
            "val_micro_iou","val_macro_f1","pred_ratio",
            "gt_ratio","zoom_count"
        ])
        for epoch in range(1,EPOCHS+1):
            decoder.train()
            order=rng.permutation(len(train_names))
            # Exactly one training view per original image per epoch.
            zoom_flags=(rng.random(len(order))<ZOOM_PROBABILITY)&(
                zoom_map[order]>=0
            )
            loss_total=0.0
            for start in range(0,len(order),BATCH_SIZE):
                ids=order[start:start+BATCH_SIZE]
                flags=zoom_flags[start:start+BATCH_SIZE]
                x,y=mixed_batch(
                    orig_feat,orig_mask,zoom_feat,zoom_mask,ids,flags,zoom_map
                )
                optimizer.zero_grad(set_to_none=True)
                logits=decoder(x)
                loss=base.segmentation_loss(logits,y)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"第{epoch}轮训练loss出现NaN/Inf")
                loss.backward()
                optimizer.step()
                loss_total+=float(loss.item())*len(ids)
            train_loss=loss_total/len(train_names)
            stats=base.evaluate(decoder,val_feat,val_mask)
            writer.writerow([
                epoch,train_loss,stats["loss"],stats["micro_f1"],
                stats["micro_iou"],stats["macro_f1"],
                stats["pred_ratio"],stats["gt_ratio"],int(zoom_flags.sum())
            ])
            out.flush()
            print(
                f'Epoch {epoch:03d} | TrainLoss={train_loss:.4f} | '
                f'ValLoss={stats["loss"]:.4f} | ValF1={stats["micro_f1"]:.4f} | '
                f'ValIoU={stats["micro_iou"]:.4f} | '
                f'Zoom={int(zoom_flags.sum())}/{len(order)}',
                flush=True
            )
            if stats["micro_f1"]>best_f1+1e-5:
                best_f1,best_epoch,stale=stats["micro_f1"],epoch,0
                torch.save({
                    "decoder":decoder.state_dict(),"epoch":epoch,
                    "val_micro_f1":best_f1,
                    "val_micro_iou":stats["micro_iou"],
                    "image_size":IMAGE_SIZE,
                    "experiment":"baseline_zoom_v1",
                    "config":config
                },BEST_PATH)
            else:
                stale+=1
                if stale>=PATIENCE:
                    print(f"验证F1连续{PATIENCE}轮未提升，提前停止。")
                    break

    saved=torch.load(BEST_PATH,map_location="cpu",weights_only=True)
    decoder.load_state_dict(saved["decoder"],strict=True)
    decoder.eval()
    final_area_report(decoder,val_feat,val_mask)
    print(
        f"训练完成 | Best Epoch={best_epoch} | "
        f"Best ValF1={best_f1:.4f}"
    )
    print("最佳权重:",BEST_PATH)
    print("训练日志:",LOG_PATH)
    print("分面积验证:",AREA_PATH)
    print("Baseline F1@0.5=0.4455; HFlip F1@0.5=0.4489")
    print("不使用测试集，不覆盖任何旧模型。")


if __name__=="__main__":
    main()
