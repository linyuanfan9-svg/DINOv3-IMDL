
from pathlib import Path
from collections import Counter, defaultdict
import csv
import re

# ==========================================
# 1. 路径配置
# ==========================================
ROOT = Path(r"D:\DINOv3-IMDL")

TP = ROOT / "data" / "CASIA2" / "Tp"
SPLITS = ROOT / "data" / "splits"

OUT = ROOT / "results" / "split_audit"
OUT.mkdir(parents=True, exist_ok=True)

EXTS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff"
}

# 与原 split_dataset.py 保持相同规则
PATTERN = re.compile(
    r"(?<![a-z0-9])[a-z]{3}\d{5}(?![a-z0-9])"
)

# ==========================================
# 2. 获取全部篡改图片
# ==========================================
images = sorted(
    p for p in TP.rglob("*")
    if p.is_file()
    and p.suffix.lower() in EXTS
)

if not images:
    raise RuntimeError("没有找到篡改图片")

names = [p.name for p in images]

if len(names) != len(set(names)):
    raise RuntimeError(
        "存在同名图片，按文件名划分可能有歧义"
    )

print("篡改图片总数:", len(images))

# 提取每张图片的来源标识
ids_per_image = [
    set(PATTERN.findall(p.stem.lower()))
    for p in images
]

# ==========================================
# 3. 重新计算来源连通组
# ==========================================
parent = list(range(len(images)))

def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def union(a, b):
    ra = find(a)
    rb = find(b)

    if ra != rb:
        parent[rb] = ra


owner = {}

for i, ids in enumerate(ids_per_image):
    for source_id in ids:
        if source_id in owner:
            union(i, owner[source_id])
        else:
            owner[source_id] = i

groups = defaultdict(list)

for i in range(len(images)):
    groups[find(i)].append(i)

ranked = sorted(
    groups.values(),
    key=len,
    reverse=True
)

largest = ranked[0]

print("\n========== 来源组统计 ==========")
print("来源组总数:", len(ranked))
print("最大来源组:", len(largest))
print(
    "前10个最大组:",
    [len(g) for g in ranked[:10]]
)

# ==========================================
# 4. 统计来源标识频率
# ==========================================
id_frequency = Counter(
    sid
    for ids in ids_per_image
    for sid in ids
)

largest_frequency = Counter(
    sid
    for i in largest
    for sid in ids_per_image[i]
)

print("\n========== 最常见来源标识 ==========")

for sid, count in id_frequency.most_common(20):
    print(f"{sid}: {count} 张")

print("\n最大组涉及的不同标识数:",
      len(largest_frequency))

print("\n========== 最大组高频标识 ==========")

for sid, count in largest_frequency.most_common(20):
    print(f"{sid}: {count} 张")

# ==========================================
# 5. 读取已有 train/val/test.txt
# ==========================================
split_names = {}

for split in ("train", "val", "test"):
    path = SPLITS / f"{split}.txt"

    if not path.is_file():
        raise FileNotFoundError(path)

    entries = [
        line.strip()
        for line in path.read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip()
    ]

    split_names[split] = entries

name_to_splits = defaultdict(set)

for split, entries in split_names.items():
    for name in entries:
        name_to_splits[name].add(split)

# ==========================================
# 6. 检查划分是否有问题
# ==========================================
listed = set(name_to_splits)

missing = set(names) - listed
extra = listed - set(names)

cross_names = [
    name
    for name, ss in name_to_splits.items()
    if len(ss) > 1
]

source_to_splits = defaultdict(set)

for i, path in enumerate(images):
    for sid in ids_per_image[i]:
        source_to_splits[sid].update(
            name_to_splits.get(path.name, set())
        )

cross_ids = {
    sid: ss
    for sid, ss in source_to_splits.items()
    if len(ss) > 1
}

largest_split_distribution = Counter(
    ",".join(sorted(
        name_to_splits.get(
            images[i].name, {"未分配"}
        )
    ))
    for i in largest
)

print("\n========== 数据划分检查 ==========")

for split, entries in split_names.items():
    duplicate_lines = len(entries) - len(set(entries))

    print(
        f"{split}: {len(entries)} 张，"
        f"重复行 {duplicate_lines}"
    )

print("未分配图片:", len(missing))
print("不存在的文件名:", len(extra))
print("跨集合重复文件名:", len(cross_names))
print("跨集合重复来源标识:", len(cross_ids))

print(
    "最大来源组的集合分布:",
    dict(largest_split_distribution)
)

# ==========================================
# 7. 导出最大来源组
# ==========================================
csv_path = OUT / "largest_group.csv"

with csv_path.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "filename",
        "source_ids",
        "split"
    ])

    for i in largest:
        filename = images[i].name

        writer.writerow([
            filename,
            ",".join(sorted(ids_per_image[i])),
            ",".join(sorted(
                name_to_splits.get(
                    filename, {"未分配"}
                )
            ))
        ])

# ==========================================
# 8. 保存检查报告
# ==========================================
report_path = OUT / "audit_report.txt"

lines = [
    f"总图片数: {len(images)}",
    f"来源组总数: {len(ranked)}",
    f"最大来源组: {len(largest)}",
    "",
    "前10个来源组大小:",
    str([len(g) for g in ranked[:10]]),
    "",
    "最大组中的高频来源标识:",
]

lines.extend(
    f"{sid}: {count}"
    for sid, count
    in largest_frequency.most_common(30)
)

lines.extend([
    "",
    "数据划分检查:",
    f"未分配图片: {len(missing)}",
    f"不存在文件名: {len(extra)}",
    f"跨集合重复文件名: {len(cross_names)}",
    f"跨集合重复来源标识: {len(cross_ids)}",
    "最大组分布:",
    str(dict(largest_split_distribution)),
    "",
    "最大组部分文件示例:",
])

lines.extend(
    images[i].name
    for i in largest[:30]
)

report_path.write_text(
    "\n".join(lines),
    encoding="utf-8-sig"
)

print("\n========== 检查完成 ==========")
print("报告:", report_path)
print("最大组清单:", csv_path)
print("原始数据及划分文件未修改")