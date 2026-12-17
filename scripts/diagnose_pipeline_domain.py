# -*- coding: utf-8 -*-
r"""
第十二次训练之前的针对性诊断（不训练、不修改既有数据）。

检查：
  (1) Train/Val 缓存名称与划分文件一致；
  (2) 抽样 32+32 张图片：原始 Dataset 掩码与缓存掩码逐像素一致；
  (3) 使用已保存的 Baseline 在 382 张 Val 上复算 TP/FP/FN/Micro-F1；
  (4) 按 文件扩展名/Tp_D或Tp_S标识/文件名中的类别前缀/真实掩码面积，
      分析 Train/Val 数量比例、验证召回、误检与 F1，找出困难域。

本脚本不读取 test 集，不重训或重新提取 DINOv3 特征。
输出目录：results/pipeline_domain_diagnosis_v1/

PowerShell（在项目根目录执行）：
  & "D:\Anaconda\envs\dinov3_imdl\python.exe" "scripts\diagnose_pipeline_domain.py"
"""
from __future__ import annotations

import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import train_baseline as base
from datasets.dataset import CASIA2Dataset

CACHE = ROOT / "data" / "feature_cache"
SPLITS = ROOT / "data" / "splits"
DATA = ROOT / "data" / "CASIA2"
BASELINE = ROOT / "checkpoints" / "baseline_best.pth"
OUT = ROOT / "results" / "pipeline_domain_diagnosis_v1"
BATCH = 8
SEED = 42
REFERENCE_F1 = 0.4455

# 文件名中的示例类别：ani00018、cha00123、txt00045。
# 只是文件名代理标签，不是经验证的来源/语义标注。
CATEGORY_PATTERN = re.compile(r"(?<![a-z0-9])([a-z]{3})\d{5}(?![a-z0-9])")
AREA_GROUPS = ("<1%", "1%-5%", "5%-20%", ">=20%")


def read_cache(split):
    if split not in ("train", "val"):
        raise ValueError("只能读取 train / val")
    n = 4363 if split == "train" else 382
    mp = CACHE / f"{split}_meta.json"
    yp = CACHE / f"{split}_masks.npy"
    fp = CACHE / f"{split}_features.npy"
    sp = SPLITS / f"{split}.txt"
    for p in (mp, yp, fp, sp):
        if not p.is_file():
            raise FileNotFoundError(p)
    meta = json.loads(mp.read_text("utf-8"))
    names = meta.get("names")
    splits = [x.strip() for x in sp.read_text("utf-8-sig").splitlines()
              if x.strip()]
    if (not isinstance(names, list)
        or len(names) != n or len(set(names)) != n
        or len(splits) != n or len(set(splits)) != n
        or set(names) != set(splits)):
        raise RuntimeError(f"{split} names 与划分文件不一致")
    if meta.get("image_size") != 256:
        raise RuntimeError(f"{split} image_size 不是 256")
    masks = np.load(yp, mmap_mode="r")
    features = np.load(fp, mmap_mode="r")
    if masks.shape != (n, 1, 256, 256):
        raise RuntimeError(f"{split} 掩码尺寸错误: {masks.shape}")
    if features.shape != (n, 4, 384, 16, 16):
        raise RuntimeError(f"{split} 特征尺寸错误: {features.shape}")
    if not np.isin(np.unique(np.asarray(masks[:2])), [0,1]).all():
        raise RuntimeError(f"{split} 部分掩码不是二值")
    return features, masks, names


def get_area_label(ratio):
    if ratio < .01: return "<1%"
    if ratio < .05: return "1%-5%"
    if ratio < .20: return "5%-20%"
    return ">=20%"


def name_fields(name):
    lower = name.lower()
    ext = Path(name).suffix.lower().lstrip(".")
    op_match = re.match(r"^tp_([a-z])_", lower)
    operation = op_match.group(1).upper() if op_match else "unknown"
    cat_match = CATEGORY_PATTERN.search(Path(name).stem.lower())
    category = cat_match.group(1) if cat_match else "unknown"
    return ext, operation, category


def sample_mask_check(train_names, train_masks, val_names, val_masks):
    ds = CASIA2Dataset(DATA, image_size=256)
    lookup = {p.name: i for i, (p, _) in enumerate(ds.samples)}
    if len(lookup) != len(ds.samples):
        raise RuntimeError("原始数据集存在同名图像")
    rng = random.Random(SEED)
    checked = []
    for split, names, masks in (
        ("train", train_names, train_masks),
        ("val", val_names, val_masks),
    ):
        chosen = {0, len(names)-1}
        chosen.update(rng.sample(range(len(names)), k=min(30,len(names))))
        for idx in sorted(chosen):
            name = names[idx]
            if name not in lookup:
                raise RuntimeError(f"{split} 找不到图像：{name}")
            sample = ds[lookup[name]]
            if sample["name"] != name:
                raise RuntimeError(f"{split} 样本名字不一致：{name}")
            disk_gt = sample["mask"].detach().cpu().numpy()[0] >= .5
            cache_gt = np.asarray(masks[idx, 0]) >= .5
            if not np.array_equal(disk_gt, cache_gt):
                diff = int(np.count_nonzero(disk_gt ^ cache_gt))
                raise RuntimeError(
                    f"{split} 掩码缓存与数据集处理结果不同：{name} "
                    f"(不一致像素数={diff})"
                )
            checked.append((split,name))
    print(f"掩码一致性：抽样检查 {len(checked)} 张全部通过")
    return checked


@torch.inference_mode()
def get_val_predictions(features, masks, names):
    if not BASELINE.is_file():
        raise FileNotFoundError(BASELINE)
    ckpt = torch.load(BASELINE,map_location="cpu",weights_only=True)
    model = base.SimpleDecoder().to(base.device)
    model.load_state_dict(ckpt["decoder"],strict=True)
    model.eval()
    rows = []
    all_tp = all_fp = all_fn = 0
    for start in range(0, len(names), BATCH):
        ids = np.arange(start, min(start+BATCH, len(names)))
        x, gt_float = base.load_batch(features,masks,ids)
        probs = torch.sigmoid(model(x))
        pred = probs >= .5
        gt = gt_float >= .5
        ti = (pred & gt).sum(dim=(1,2,3)).cpu().numpy()
        pi = (pred & ~gt).sum(dim=(1,2,3)).cpu().numpy()
        ni = (~pred & gt).sum(dim=(1,2,3)).cpu().numpy()
        for j, ix in enumerate(ids):
            tp, fp, fn = int(ti[j]), int(pi[j]), int(ni[j])
            gpx = tp+fn
            ratio = gpx / (256*256)
            ext, op, category = name_fields(names[ix])
            f1 = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.0
            rows.append({
                "name": names[ix], "extension": ext, "filename_type": op,
                "filename_category":category, "area_group":get_area_label(ratio),
                "area_ratio":ratio, "tp":tp, "fp":fp, "fn":fn,
                "precision":tp/(tp+fp) if tp+fp else 0.0,
                "recall":tp/(tp+fn) if tp+fn else 0.0,
                "f1":f1,
                "empty_pred":int(tp+fp==0),
            })
            all_tp+=tp;all_fp+=fp;all_fn+=fn
    overall = 2*all_tp/(2*all_tp+all_fp+all_fn+1e-8)
    if abs(overall-REFERENCE_F1)>.001:
        raise RuntimeError(
            f"Baseline F1={overall:.4f}，不同于预期 {REFERENCE_F1:.4f}；"
            "请先检查权重和缓存来源。"
        )
    print(f"复算 Baseline Val Micro-F1@0.5 = {overall:.4f}（验证通过）")
    return rows


def summarize(rows, train_rows):
    out=[]
    group_keys = {
        "extension":lambda r:r["extension"],
        "filename_type":lambda r:r["filename_type"],
        "filename_category":lambda r:r["filename_category"],
        "area_group":lambda r:r["area_group"],
        "category_x_area":lambda r:r["filename_category"]+" / "+r["area_group"],
        "type_x_area":lambda r:r["filename_type"]+" / "+r["area_group"],
    }
    train_groups=defaultdict(int)
    for row in train_rows:
        for kind, key_fn in group_keys.items():
            train_groups[(kind,key_fn(row))]+=1
    val_groups=defaultdict(list)
    for row in rows:
        for kind,key_fn in group_keys.items():
            val_groups[(kind,key_fn(row))].append(row)

    for group in sorted(set(train_groups)|set(val_groups)):
        kind,key=group
        subset=val_groups.get(group,[])
        n=len(subset)
        tp=sum(x["tp"] for x in subset)
        fp=sum(x["fp"] for x in subset)
        fn=sum(x["fn"] for x in subset)
        f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
        mt = float(np.mean([x["f1"] for x in subset])) if n else float("nan")
        train_count=train_groups.get(group,0)
        out.append({
            "dimension":kind,"group":key,
            "train_count":train_count,"val_count":n,
            "train_share":train_count/4363,"val_share":n/382,
            "val_micro_f1":f1 if n else "",
            "val_macro_f1":mt if n else "",
            "val_micro_precision":tp/(tp+fp) if tp+fp else "",
            "val_micro_recall":tp/(tp+fn) if tp+fn else "",
            "val_empty_predictions":sum(x["empty_pred"] for x in subset),
            "val_area_lt5_share":(
                sum(x["area_ratio"]<.05 for x in subset)/n if n else ""
            ),
            "warning":("small validation group" if 0<n<10 else ""),
        })
    return out


def write_csv(path,rows,fields=None):
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        fieldnames=fields or list(rows[0])
        writer=csv.DictWriter(f,fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    print("只读检查：缓存/掩码/验证评价/文件名域分布")
    print("不训练、不重新提取 DINOv3 特征、不读取测试集")
    train_f,train_m,train_names=read_cache("train")
    val_f,val_m,val_names=read_cache("val")
    if set(train_names)&set(val_names):
        raise RuntimeError("train 和 val 文件名重叠")
    sample_mask_check(train_names,train_m,val_names,val_m)
    val_rows=get_val_predictions(val_f,val_m,val_names)

    train_rows=[]
    for i,name in enumerate(train_names):
        ext,op,cat=name_fields(name)
        area=float(np.asarray(train_m[i,0]).mean())
        train_rows.append({
            "extension":ext,"filename_type":op,
            "filename_category":cat,"area_group":get_area_label(area),
        })
    groups=summarize(val_rows,train_rows)

    OUT.mkdir(parents=True,exist_ok=True)
    write_csv(OUT/"val_per_image.csv",val_rows)
    write_csv(OUT/"domain_comparison.csv",groups)
    lines=[]
    for dimension in ("extension","filename_type","filename_category","area_group","type_x_area"):
        lines.append(f"\n[{dimension}]")
        subset=[r for r in groups if r["dimension"]==dimension]
        subset.sort(key=lambda r:r["val_count"],reverse=True)
        for r in subset:
            if r["val_count"]<10:
                continue
            s=(f" {r['group']:18} Train={r['train_count']:4d} "
               f"Val={r['val_count']:3d} "
               f"ValF1={r['val_micro_f1']:.4f} "
               f"ValRecall={r['val_micro_recall']:.4f}"
               if isinstance(r["val_micro_recall"],float) else
               f" {r['group']:18} Train={r['train_count']:4d} Val={r['val_count']:3d}")
            lines.append(s)
    summary="\n".join(lines)
    (OUT/"summary.txt").write_text(summary,encoding="utf-8")
    print(summary)
    print("\n输出：",OUT)
    print("  summary.txt（终端汇总）")
    print("  domain_comparison.csv（Train/Val 比例与分组性能）")
    print("  val_per_image.csv（验证集逐图结果）")
    print("完成：原始缓存、权重、划分文件均未修改。")


if __name__=="__main__":
    main()
