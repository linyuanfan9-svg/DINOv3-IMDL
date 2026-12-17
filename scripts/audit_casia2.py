"""
CASIA2 数据质量与划分审计（只读，不训练、不修改 split）。

依赖: 当前项目已有的 datasets/dataset.py、Pillow、numpy、torch。
操作: 将本文件保存为 scripts/audit_casia2.py，在 PyCharm 中运行。

审计项目:
  1. train/val/test 文件名重复、交叉、遗漏。
  2. 原始图片/掩码缺失、无法读取、模型预处理尺寸、空掩码等。
  3. 每个划分的篡改面积分布。
  4. 通过文件哈希、解码像素哈希和 dHash<=3 搜索近重复图片候选。
  5. 生成少量图像+掩码叠加预览，人工核查标注是否对齐。

重要: 感知哈希只用于筛选可疑样本，并不能证明图像具有同一来源。
本程序不能代替已有 split_dataset.py 中的来源组审计。
"""

from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import json
import heapq
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.dataset import CASIA2Dataset

DATA = ROOT / "data" / "CASIA2"
SPLITS = ROOT / "data" / "splits"
OUTPUT = ROOT / "results" / "data_audit"
IMAGE_SIZE = 256

EXPECTED_COUNTS = {"train": 4363, "val": 382, "test": 378}
HAMMING_THRESHOLD = 3            # 64-bit dHash; 宽松候选请人工核查
MAX_RECORDED_CROSS_PAIRS = 500    # 只限制 CSV 记录行数，不限制搜索/计数
MAX_PAIR_PREVIEW = 12
MASK_PREVIEW_PER_GROUP = 2

# 64 位哈希均分成 4 段，每段 16 位：
# 如果 Hamming 距离 <= 3，至少有一个段完全相同，因而不会漏掉阈值内的匹配。
HASH_CHUNK_BITS = 16
HASH_CHUNKS = 4


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def image_hashes(path):
    with Image.open(path) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        width, height = rgb.size
        pixels_sha = hashlib.sha256(
            f"{width}x{height}|".encode("ascii") +
            np.asarray(rgb).tobytes()
        ).hexdigest()
        tiny = ImageOps.grayscale(rgb).resize(
            (9, 8), Image.Resampling.LANCZOS
        )
        a = np.asarray(tiny, dtype=np.uint8)
        bits = (a[:, 1:] > a[:, :-1]).ravel()
        dhash = 0
        for bit in bits:
            dhash = (dhash << 1) | int(bit)
    return pixels_sha, dhash, width, height


def read_split(path):
    if not path.is_file():
        raise FileNotFoundError(f"划分文件不存在: {path}")
    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    return lines


def check_splits(dataset):
    print("一、检查训练/验证/测试划分")
    split_lists = {
        part: read_split(SPLITS / f"{part}.txt")
        for part in ("train", "val", "test")
    }
    image_names = [
        image_path.name for image_path, _ in dataset.samples
    ]
    issues = []
    if len(image_names) != len(set(image_names)):
        issues.append("数据集图像文件名存在重复；无法通过文件名可靠匹配划分。")

    for part, names in split_lists.items():
        duplicates = len(names) - len(set(names))
        print(
            f"  {part}: {len(names)} 张"
            + (f"（内部重复 {duplicates}）" if duplicates else "")
        )
        if len(names) != EXPECTED_COUNTS[part]:
            issues.append(
                f"{part} 数量异常：{len(names)}，预期 {EXPECTED_COUNTS[part]}"
            )
        if duplicates:
            issues.append(f"{part}.txt 存在重复文件名：{duplicates} 个")

    split_sets = {part: set(names) for part, names in split_lists.items()}
    for i, part_a in enumerate(split_sets):
        for part_b in list(split_sets)[i + 1:]:
            common = split_sets[part_a] & split_sets[part_b]
            print(f"  {part_a} ∩ {part_b} 同名图片: {len(common)}")
            if common:
                issues.append(
                    f"{part_a} 和 {part_b} 存在 {len(common)} 张重合图片"
                )
    all_split = set().union(*split_sets.values())
    only_dataset = set(image_names) - all_split
    only_split = all_split - set(image_names)
    print(f"  数据集图片未被划分: {len(only_dataset)}")
    print(f"  划分指向不存在图片: {len(only_split)}")
    if only_dataset:
        issues.append(
            "数据集存在未划分图片，例：" +
            ", ".join(sorted(only_dataset)[:5])
        )
    if only_split:
        issues.append(
            "划分包含不存在的图片，例：" +
            ", ".join(sorted(only_split)[:5])
        )

    if len(image_names) != 5123:
        issues.append(
            f"数据集图片数量为 {len(image_names)}，不是之前预期的 5123"
        )

    assignment = {}
    for part, names in split_lists.items():
        for name in names:
            if name not in assignment:
                assignment[name] = part
    return assignment, split_lists, issues


def image_and_mask_stats(dataset, assignment):
    print("\n二、检查原始图像和掩码，计算面积及哈希")
    rows = []
    issues = []
    total = len(dataset.samples)
    for idx, (img_path, mask_path) in enumerate(dataset.samples):
        name = img_path.name
        part = assignment.get(name, "unassigned")
        entry = {
            "index": idx,
            "name": name,
            "split": part,
            "image_path": str(img_path),
            "mask_path": str(mask_path),
        }
        if not img_path.is_file() or not mask_path.is_file():
            issues.append(
                f"缺失文件: 图片={img_path}, 掩码={mask_path}"
            )
            continue
        try:
            entry["bytes_sha256"] = sha256_file(img_path)
            (entry["pixel_sha256"], entry["dhash"],
             entry["width"], entry["height"]) = image_hashes(img_path)

            sample = dataset[idx]
            image = sample["image"]
            mask = sample["mask"]
            if tuple(image.shape) != (3, IMAGE_SIZE, IMAGE_SIZE):
                raise RuntimeError(
                    f"图片张量尺寸异常: {tuple(image.shape)}"
                )
            if tuple(mask.shape) != (1, IMAGE_SIZE, IMAGE_SIZE):
                raise RuntimeError(
                    f"掩码张量尺寸异常: {tuple(mask.shape)}"
                )
            if sample.get("name") != name:
                raise RuntimeError("dataset[idx]['name'] 与图片文件名不一致")

            mask_np = mask.detach().cpu().numpy().astype(np.float32)
            image_np = image.detach().cpu().numpy().astype(np.float32)
            if not np.isfinite(mask_np).all() or not np.isfinite(image_np).all():
                raise RuntimeError("图像或掩码含 NaN/Inf")
            if (
                mask_np.min() < -1e-5 or mask_np.max() > 1 + 1e-5
                or image_np.min() < -1e-5 or image_np.max() > 1 + 1e-5
            ):
                raise RuntimeError("图像或掩码超出预期的 [0,1] 范围")

            entry["mask_ratio"] = float(np.mean(mask_np >= 0.5))
            entry["mask_positive_pixels"] = int(np.count_nonzero(mask_np >= 0.5))
            if entry["mask_positive_pixels"] == 0:
                issues.append(f"空掩码: {name} [{part}]")
            if entry["mask_ratio"] >= 0.99:
                issues.append(
                    f"几乎全白掩码: {name} [{part}] "
                    f"({entry['mask_ratio']:.2%})"
                )
            rows.append(entry)
        except Exception as exc:
            issues.append(f"读取或处理失败: {name} [{part}]: {exc}")

        if (idx + 1) % 500 == 0 or idx + 1 == total:
            print(f"  已检查: {idx + 1}/{total}", flush=True)
    return rows, issues


def bin_label(ratio):
    if ratio < 0.01:
        return "<1%"
    if ratio < 0.05:
        return "1%-5%"
    if ratio < 0.20:
        return "5%-20%"
    if ratio < 0.60:
        return "20%-60%"
    return ">=60%"


def area_summary(rows):
    report = {}
    print("\n三、各集合篡改面积分布")
    for split in ("train", "val", "test"):
        subset = [r for r in rows if r["split"] == split]
        bins = Counter(bin_label(r["mask_ratio"]) for r in subset)
        ratios = [r["mask_ratio"] for r in subset]
        mean_ratio = float(np.mean(ratios)) if ratios else float("nan")
        median_ratio = float(np.median(ratios)) if ratios else float("nan")
        report[split] = {
            "count": len(subset),
            "mean_area_ratio": mean_ratio,
            "median_area_ratio": median_ratio,
            "groups": dict(bins),
        }
        print(
            f"  {split}: {len(subset)} 张"
            f" | 平均面积={mean_ratio:.2%}"
            f" | 中位面积={median_ratio:.2%}"
        )
        for label in ("<1%", "1%-5%", "5%-20%", "20%-60%", ">=60%"):
            print(f"    {label:>7}: {bins[label]:>4}")
    return report


def find_duplicates(rows):
    """记录跨集合完全/近重复候选，并统计集合内部近重复数量。"""
    print("\n四、搜索完全重复与近重复候选（dHash 距离 <= 3）")
    buckets = defaultdict(list)
    cross_total = 0
    within_total = 0
    # 有界堆：优先保留精确重复，再保留感知哈希距离更小的候选。
    # 即使候选很多，也不会因为文件扫描顺序漏掉后面出现的精确重复。
    best_matches = []
    cross_by_pair = Counter()
    cross_kind = Counter()

    for i, rec in enumerate(rows):
        digest = rec["dhash"]
        candidates = set()
        for chunk_id in range(HASH_CHUNKS):
            piece = (digest >> (HASH_CHUNK_BITS * chunk_id)) & 0xFFFF
            candidates.update(buckets[(chunk_id, piece)])

        for j in candidates:
            other = rows[j]
            distance = (digest ^ other["dhash"]).bit_count()
            if distance > HAMMING_THRESHOLD:
                continue

            if rec["bytes_sha256"] == other["bytes_sha256"]:
                kind = "exact_file"
            elif rec["pixel_sha256"] == other["pixel_sha256"]:
                kind = "exact_pixels"
            else:
                kind = "near_dhash"

            if rec["split"] == other["split"]:
                within_total += 1
                continue

            cross_total += 1
            key = tuple(sorted((other["split"], rec["split"])))
            cross_by_pair["-".join(key)] += 1
            cross_kind[kind] += 1

            pair = {
                "split_a": other["split"],
                "name_a": other["name"],
                "path_a": other["image_path"],
                "split_b": rec["split"],
                "name_b": rec["name"],
                "path_b": rec["image_path"],
                "kind": kind,
                "dhash_distance": distance,
            }
            kind_rank = {
                "exact_file": 0,
                "exact_pixels": 1,
                "near_dhash": 2,
            }[kind]
            heap_key = (-kind_rank, -distance, -cross_total)
            if len(best_matches) < MAX_RECORDED_CROSS_PAIRS:
                heapq.heappush(best_matches, (heap_key, pair))
            elif heap_key > best_matches[0][0]:
                heapq.heapreplace(best_matches, (heap_key, pair))

        for chunk_id in range(HASH_CHUNKS):
            piece = (digest >> (HASH_CHUNK_BITS * chunk_id)) & 0xFFFF
            buckets[(chunk_id, piece)].append(i)

        if (i + 1) % 1000 == 0 or i + 1 == len(rows):
            print(f"  已处理: {i + 1}/{len(rows)}", flush=True)

    matches = [pair for _, pair in best_matches]
    priority = {"exact_file": 0, "exact_pixels": 1, "near_dhash": 2}
    matches.sort(
        key=lambda x: (priority[x["kind"]], x["dhash_distance"],
                       x["split_a"], x["name_a"], x["name_b"])
    )

    print(f"  跨集合可疑图片对: {cross_total}")
    print(f"  集合内部近重复候选图片对: {within_total}")
    for name, count in sorted(cross_by_pair.items()):
        print(f"  {name}: {count} 对")
    for kind, count in sorted(cross_kind.items()):
        print(f"  {kind}: {count} 对")

    return matches, {
        "cross_split_pairs": cross_total,
        "within_split_pairs": within_total,
        "cross_split_by_pair": dict(cross_by_pair),
        "cross_split_by_type": dict(cross_kind),
        "csv_rows_limited_to": MAX_RECORDED_CROSS_PAIRS,
    }


def render_mask_preview(dataset, rows):
    """训练、验证样本的原图/叠加/二值掩码；避免挑选测试集做调参。"""
    chosen = []
    for split in ("train", "val"):
        subset = [r for r in rows if r["split"] == split]
        for bin_name in ("<1%", "1%-5%", "5%-20%", "20%-60%", ">=60%"):
            group = sorted(
                (r for r in subset if bin_label(r["mask_ratio"]) == bin_name),
                key=lambda r: r["name"]
            )
            if not group:
                continue
            k = min(MASK_PREVIEW_PER_GROUP, len(group))
            selected_positions = np.linspace(
                0, len(group) - 1, num=k, dtype=int
            )
            for pos in selected_positions:
                chosen.append(group[int(pos)])
    if not chosen:
        return

    cell = 160
    heading = 27
    row_height = cell + heading
    canvas = Image.new("RGB", (3 * cell, len(chosen) * row_height), "white")
    draw = ImageDraw.Draw(canvas)

    for j, r in enumerate(chosen):
        sample = dataset[r["index"]]
        img = sample["image"].detach().cpu().numpy()
        mask = sample["mask"].detach().cpu().numpy()[0] >= 0.5
        rgb = np.clip(img.transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8)
        red_overlay = rgb.copy()
        red_overlay[mask] = (
            0.55 * red_overlay[mask] + 0.45 * np.array([255, 45, 35])
        ).astype(np.uint8)
        only_mask = np.uint8(mask) * 255

        y = j * row_height
        label = (
            f"{r['split']} | {bin_label(r['mask_ratio'])} | "
            f"{r['name'][:34]}"
        )
        draw.text((4, y + 5), label, fill="black")
        for k, picture in enumerate(
            (Image.fromarray(rgb), Image.fromarray(red_overlay),
             Image.fromarray(only_mask).convert("RGB"))
        ):
            picture = picture.resize((cell, cell), Image.Resampling.NEAREST)
            canvas.paste(picture, (k * cell, y + heading))

    path = OUTPUT / "mask_alignment_preview.png"
    canvas.save(path)
    print("  标注叠加预览:", path)


def render_duplicate_preview(matches):
    if not matches:
        return
    chosen = matches[:MAX_PAIR_PREVIEW]
    cell = 205
    heading = 43
    row_h = cell + heading
    canvas = Image.new("RGB", (cell * 2, row_h * len(chosen)), "white")
    draw = ImageDraw.Draw(canvas)

    for i, pair in enumerate(chosen):
        y = i * row_h
        title = f"{pair['kind']} | d={pair['dhash_distance']}"
        draw.text((5, y + 3), title, fill="black")
        draw.text((5, y + 18),
                  f"{pair['split_a']} / {pair['split_b']}", fill="black")
        for side, path_key in enumerate(("path_a", "path_b")):
            with Image.open(pair[path_key]) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                thumb = ImageOps.pad(
                    image, (cell, cell),
                    method=Image.Resampling.LANCZOS
                )
                canvas.paste(thumb, (side * cell, y + heading))
    path = OUTPUT / "cross_split_candidates_preview.png"
    canvas.save(path)
    print("  跨集合相似图片预览:", path)


def save_csv(path, columns, data):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for item in data:
            writer.writerow([item.get(key, "") for key in columns])


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    print("CASIA2 数据质量与划分审计")
    print("项目目录:", ROOT)
    print("只读检查，不修改图片、掩码、划分文件或模型。")
    ds = CASIA2Dataset(DATA, image_size=IMAGE_SIZE)

    assignments, split_lists, split_issues = check_splits(ds)
    if len(ds.samples) != len(set(p.name for p, _ in ds.samples)):
        raise RuntimeError(
            "发现相同图片文件名，请先修正匹配逻辑后再继续。"
        )
    if any(
        len(set(split_lists[a]) & set(split_lists[b])) > 0
        for a, b in (
            ("train", "val"), ("train", "test"), ("val", "test")
        )
    ):
        raise RuntimeError("划分存在重叠，停止审计，先保留所有文件不修改。")

    rows, data_issues = image_and_mask_stats(ds, assignments)
    if len(rows) != len(ds.samples):
        print("警告：部分图片读取失败；近重复统计仅覆盖可读取的图片。")

    area_stats = area_summary(rows)
    matches, duplicate_stats = find_duplicates(rows)

    records = []
    for r in rows:
        records.append({
            "split": r["split"],
            "name": r["name"],
            "mask_ratio": f"{r['mask_ratio']:.8f}",
            "mask_positive_pixels": r["mask_positive_pixels"],
            "image_width": r["width"],
            "image_height": r["height"],
            "dhash_hex": f"{r['dhash']:016x}",
            "sha256_bytes": r["bytes_sha256"],
            "sha256_pixels": r["pixel_sha256"],
            "image_path": r["image_path"],
            "mask_path": r["mask_path"],
        })
    save_csv(
        OUTPUT / "image_checks.csv",
        [
            "split", "name", "mask_ratio", "mask_positive_pixels",
            "image_width", "image_height", "dhash_hex",
            "sha256_bytes", "sha256_pixels", "image_path", "mask_path"
        ],
        records
    )
    save_csv(
        OUTPUT / "cross_split_candidates.csv",
        [
            "kind", "dhash_distance",
            "split_a", "name_a", "path_a",
            "split_b", "name_b", "path_b"
        ],
        matches
    )

    all_issues = split_issues + data_issues
    (OUTPUT / "issues.txt").write_text(
        "\n".join(all_issues) if all_issues else "未发现自动检查异常。\n",
        encoding="utf-8"
    )
    summary = {
        "dataset_samples": len(ds.samples),
        "readable_images": len(rows),
        "split_counts": {k: len(v) for k, v in split_lists.items()},
        "area_by_split": area_stats,
        "issue_count": len(all_issues),
        "issues_first_30": all_issues[:30],
        "duplicate_candidates": duplicate_stats,
        "limitations": [
            "dHash<=3 是近重复候选，不是同源/泄漏的自动判定。",
            "哈希无法可靠检测裁剪较大、修改较多但同源的图片。",
            "掩码对齐是否合理需要查看标注叠加图。",
            "3020张来源组需结合生成该分组的原始脚本单独检查。",
            "测试集仅做完整性和重复检查，不参与训练或阈值调整。",
        ],
    }
    (OUTPUT / "audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    render_mask_preview(ds, rows)
    render_duplicate_preview(matches)

    print("\n" + "=" * 60)
    print("审计完成！")
    print(f"检查图片: {len(rows)}/{len(ds.samples)}")
    print(f"自动检查异常: {len(all_issues)}")
    print(f"跨集合可疑相似图片对: {duplicate_stats['cross_split_pairs']}")
    print(f"同集合近重复候选图片对: {duplicate_stats['within_split_pairs']}")
    print("结果保存:", OUTPUT)
    print("特别提醒：近重复哈希结果需要人工核实，不能直接当作数据泄漏证据。")
    print("没有修改任何原始文件或已有模型。")
    print("=" * 60)


if __name__ == "__main__":
    main()
