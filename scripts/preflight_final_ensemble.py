# -*- coding: utf-8 -*-
r"""
正式测试前的只读预检查 + 算法冻结记录。
运行：
& "D:\Anaconda\envs\dinov3_imdl\python.exe" "scripts\preflight_final_ensemble.py"

仅读取：
  data/splits/{train,val,test}.txt (仅文件名，不读测试图像或掩码)
  data/feature_cache/val_meta.json
  checkpoints/baseline_best.pth 和 baseline_hflip_best.pth (仅 SHA256)
  results/baseline_hflip_ensemble_v1/val_per_image.csv
  results/data_audit/cross_split_candidates.csv (若存在)
不训练、不推理、不读取测试图像及测试标签、不覆盖已有结果。
输出独立目录 results/final_ensemble_preflight_v1/。

注意：
  - dHash 相似候选不等于确认泄漏；
  - 但在同场景跨集候选得到来源核实前，不能宣称旧 Test 完全独立；
  - 本脚本不会自动删除、筛选或重划任何测试样本。
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
CACHE_META = ROOT / "data" / "feature_cache" / "val_meta.json"
WEIGHTS = {
    "Baseline": ROOT / "checkpoints" / "baseline_best.pth",
    "HFlip": ROOT / "checkpoints" / "baseline_hflip_best.pth",
}
VAL_CSV = ROOT / "results" / "baseline_hflip_ensemble_v1" / "val_per_image.csv"
AUDIT_CANDIDATES = (
    ROOT / "results" / "data_audit" / "cross_split_candidates.csv",
    ROOT / "results" / "data_audit" / "cross_split_pairs.csv",
)
OUT = ROOT / "results" / "final_ensemble_preflight_v1"
METHODS = ("Baseline", "HFlip", "Ensemble50_50")
EXPECTED_COUNTS = {"train": 4363, "val": 382, "test": 378}
EXPECTED_F1 = {"Baseline": .4455, "HFlip": .4489, "Ensemble50_50": .4737}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_split(split):
    path = SPLITS / f"{split}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"缺少划分文件：{path}")
    names = [
        x.strip() for x in path.read_text(encoding="utf-8-sig").splitlines()
        if x.strip()
    ]
    if len(names) != len(set(names)):
        raise RuntimeError(f"{split}.txt 内部出现重复文件名")
    if len(names) != EXPECTED_COUNTS[split]:
        raise RuntimeError(
            f"{split}.txt 样本数 {len(names)} 与历史固定数据 {EXPECTED_COUNTS[split]} 不符；"
            "请先检查是否更改过划分，不要混用不同划分的结果。"
        )
    return names


def read_val_per_image(val_names):
    if not VAL_CSV.is_file():
        raise FileNotFoundError(f"缺少融合验证结果：{VAL_CSV}")
    tables = {key: {} for key in METHODS}
    with VAL_CSV.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or ())
        required = {"method", "name", "tp", "fp", "fn"}
        if required - cols:
            raise RuntimeError(f"融合结果 CSV 缺列：{required-cols}")
        for r in reader:
            method, name = r["method"].strip(), r["name"].strip()
            if method not in tables:
                raise RuntimeError(f"不认识的 method: {method!r}")
            if name in tables[method]:
                raise RuntimeError(f"重复记录：{method} / {name}")
            triple = tuple(int(r[k]) for k in ("tp", "fp", "fn"))
            if any(x < 0 for x in triple):
                raise RuntimeError("TP/FP/FN 不得为负")
            tables[method][name] = triple
    expected = set(val_names)
    for method, rows in tables.items():
        if set(rows) != expected:
            raise RuntimeError(
                f"{method} 的逐图结果与 val.txt 文件名集合不匹配"
            )
    overall = {}
    for method, rows in tables.items():
        tp = sum(t[0] for t in rows.values())
        fp = sum(t[1] for t in rows.values())
        fn = sum(t[2] for t in rows.values())
        f1 = 2 * tp / (2 * tp + fp + fn)
        if abs(f1 - EXPECTED_F1[method]) > .001:
            raise RuntimeError(
                f"{method} 验证 F1={f1:.4f} 与记录值 "
                f"{EXPECTED_F1[method]:.4f} 不匹配"
            )
        overall[method] = round(f1, 8)
    return overall


def find_field(fields, possibilities):
    lookup = {f.lower().strip(): f for f in fields if f}
    for candidate in possibilities:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def audit_candidates(splits):
    path = next((p for p in AUDIT_CANDIDATES if p.is_file()), None)
    if path is None:
        return {
            "status": "missing",
            "note": "找不到既有跨集合 dHash 候选 CSV。此时不能证明来源独立。",
            "path": None, "pairs": [], "test_names": [],
            "val_names": [], "total_candidates": None,
        }
    pairs = []
    test_names = set()
    val_names = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        name_a = find_field(fields, ("name_a", "filename_a", "image_a", "file_a"))
        name_b = find_field(fields, ("name_b", "filename_b", "image_b", "file_b"))
        split_a = find_field(fields, ("split_a", "set_a", "group_a"))
        split_b = find_field(fields, ("split_b", "set_b", "group_b"))
        distance = find_field(fields, ("dhash_distance", "distance", "hamming_distance"))
        if not all((name_a, name_b)):
            return {
                "status": "unparsed",
                "note": (
                    f"审计 CSV 表头为 {fields}；未识别两端文件名列。"
                    "需要人工核对，不将风险自动标记为不存在。"
                ),
                "path": str(path), "pairs": [], "test_names": [],
                "val_names": [], "total_candidates": None,
            }
        membership = {
            name: split for split, names in splits.items() for name in names
        }
        for r in reader:
            a = Path(r[name_a].strip()).name
            b = Path(r[name_b].strip()).name
            sa = (r[split_a].strip().lower() if split_a else membership.get(a, ""))
            sb = (r[split_b].strip().lower() if split_b else membership.get(b, ""))
            # Use known split files as source of truth when available.
            sa, sb = membership.get(a, sa), membership.get(b, sb)
            if sa != sb and sa in splits and sb in splits:
                info = {
                    "name_a": a, "name_b": b,
                    "split_a": sa, "split_b": sb,
                    "dhash_distance": r[distance] if distance else "",
                }
                pairs.append(info)
                if "test" in (sa, sb):
                    test_names.add(a if sa == "test" else b)
                if "val" in (sa, sb):
                    val_names.add(a if sa == "val" else b)
    return {
        "status": "parsed",
        "path": str(path),
        "note": (
            "该统计只是相似候选；需要对可能同源的候选进行人工确认。"
            "未发现候选也不能证明完全没有同源关系。"
        ),
        "pairs": pairs,
        "test_names": sorted(test_names),
        "val_names": sorted(val_names),
        "total_candidates": len(pairs),
    }


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    print("=== 最终测试前检查：不读取测试图片/掩码，不训练，不推理 ===")
    if OUT.exists():
        raise FileExistsError(
            f"预检查输出目录已存在，不覆盖：{OUT}"
        )
    splits = {name: read_split(name) for name in EXPECTED_COUNTS}
    membership = {key: set(names) for key, names in splits.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = membership[a] & membership[b]
        if overlap:
            raise RuntimeError(
                f"{a}/{b} 出现 {len(overlap)} 个重复文件名；禁止继续测试！"
            )
    print("划分文件数量正确、跨集合无相同文件名：",
          {k: len(v) for k, v in splits.items()})

    if not CACHE_META.is_file():
        raise FileNotFoundError(f"缺少验证缓存元数据：{CACHE_META}")
    cache_meta = json.loads(CACHE_META.read_text(encoding="utf-8"))
    if cache_meta.get("image_size") != 256:
        raise RuntimeError("验证缓存 image_size 不是 256")
    if set(cache_meta.get("names", [])) != membership["val"]:
        raise RuntimeError("验证缓存元数据与 val.txt 名称不一致")

    fingerprints = {}
    for key, path in WEIGHTS.items():
        if not path.is_file():
            raise FileNotFoundError(f"缺少模型权重：{path}")
        fingerprints[key] = sha256(path)
    validation = read_val_per_image(splits["val"])
    print("模型权重 SHA256 已记录；Val 融合 Micro-F1 核对通过：",
          {k: f"{v:.4f}" for k, v in validation.items()})

    audit = audit_candidates(splits)
    if audit["status"] == "parsed":
        print("历史跨集合相似候选：", audit["total_candidates"], "对")
        print("其中涉及 Test 文件：", len(audit["test_names"]), "张")
        print("其中涉及 Val 文件：", len(audit["val_names"]), "张")
    else:
        print("历史相似候选检查待核对：", audit["note"])

    # FAIL CLOSED for strict "independent test" label.
    if audit["status"] != "parsed":
        readiness = "HOLD_AUDIT_UNAVAILABLE"
    elif len(audit["test_names"]) > 0:
        readiness = "HOLD_SOURCE_REVIEW"
    else:
        readiness = "SOURCE_REVIEW_STILL_RECOMMENDED"

    fixed = {
        "algorithm": "frozen DINOv3 ViT-S/16 + Baseline/HFlip decoders",
        "layers": [2, 5, 8, 11],
        "input_size": [256, 256],
        "method": "0.5*sigmoid(Baseline) + 0.5*sigmoid(HFlip)",
        "prediction_threshold": 0.5,
        "weights_sha256": fingerprints,
        "split_sha256": {
            key: sha256(SPLITS / f"{key}.txt") for key in splits
        },
        "val_meta_sha256": sha256(CACHE_META),
        "val_per_image_sha256": sha256(VAL_CSV),
        "reference_val_micro_f1": validation,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "test_evaluation_performed": False,
        "read_test_images_or_masks": False,
        "preflight_readiness": readiness,
        "source_review": {
            k: v for k, v in audit.items()
            if k not in ("pairs", "test_names", "val_names")
        },
        "candidate_test_file_count": len(audit["test_names"]),
        "candidate_val_file_count": len(audit["val_names"]),
        "limitations": [
            "Historical cross-split dHash candidates are not ground-truth same-source annotations.",
            "A nonzero candidate count requires source review before calling test independent.",
            "Even zero identified candidates cannot prove full source independence.",
            "Do not optimize models or threshold based on final test outputs.",
        ],
    }

    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "frozen_protocol.json").write_text(
        json.dumps(fixed, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if audit["status"] == "parsed":
        write_csv(
            OUT / "cross_split_candidates_copy.csv", audit["pairs"],
            ["name_a", "name_b", "split_a", "split_b", "dhash_distance"]
        )
        write_csv(
            OUT / "test_candidate_names.csv",
            [{"name": n} for n in audit["test_names"]],
            ["name"],
        )

    lines = [
        "最终测试前检查及固定方案",
        f"状态: {readiness}",
        "Train/Val/Test: 4363 / 382 / 378；跨集合无相同文件名。",
        "原始验证 F1："
        + "; ".join(f"{k}={v:.4f}" for k,v in validation.items()),
        "算法固定：Baseline/HFlip 概率 50:50；阈值 0.5；输入 256x256。",
        "本次只读取 test.txt 的文件名；没有读取 Test 的图像或 GT。",
        f"历史相似候选 CSV：{audit['path']}",
        f"跨集合候选对：{audit['total_candidates']}",
        f"涉及 Test 文件：{len(audit['test_names'])}",
        audit["note"],
        "",
        "如果状态为 HOLD_SOURCE_REVIEW：",
        "  先核实 Test 涉及的同源候选；不要把当前旧划分称为严格独立测试集。",
        "如果确认同源，需要另建来源可靠的评估划分或独立数据集。",
        "不应依据 Test 的 F1 调整阈值、融合权重或选择样本。",
        "",
        "输出目录: " + str(OUT),
    ]
    (OUT / "summary.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
