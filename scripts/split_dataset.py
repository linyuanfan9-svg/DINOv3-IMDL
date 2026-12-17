
from pathlib import Path
from collections import defaultdict
import random
import re

ROOT = Path(r"D:\DINOv3-IMDL")
TP = ROOT / "data" / "CASIA2" / "Tp"
OUT = ROOT / "data" / "splits"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42

extensions = {
    ".jpg", ".jpeg", ".png",
    ".tif", ".tiff", ".bmp"
}

images = sorted(
    p for p in TP.rglob("*")
    if p.is_file()
    and p.suffix.lower() in extensions
)

if not images:
    raise RuntimeError("没有找到篡改图片")

# 从 CASIA 文件名中提取来源标识
# 例如：cha00063、art00014、txt00045
pattern = re.compile(r"(?<![a-z0-9])[a-z]{3}\d{5}(?![a-z0-9])")

# 并查集：将共享来源标识的图像归为一组
parent = list(range(len(images)))

def find(x):
    if parent[x] != x:
        parent[x] = find(parent[x])
    return parent[x]

def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra

owner = {}
unknown = []
image_ids = []

for i, path in enumerate(images):
    ids = set(pattern.findall(path.stem.lower()))
    image_ids.append(ids)

    if not ids:
        unknown.append(path.name)

    for source_id in ids:
        if source_id in owner:
            union(i, owner[source_id])
        else:
            owner[source_id] = i

groups = defaultdict(list)

for i in range(len(images)):
    groups[find(i)].append(i)

group_list = list(groups.values())

if len(group_list) < 3:
    raise RuntimeError("独立图像组不足，无法划分数据集")

random.Random(SEED).shuffle(group_list)

# 按组近似分配 80%、10%、10%
targets = {
    "train": len(images) * 0.8,
    "val": len(images) * 0.1,
    "test": len(images) * 0.1
}

splits = {key: [] for key in targets}

for group in group_list:
    # 优先分配到相对填充比例最低的集合
    choice = min(
        targets,
        key=lambda k: (
            (len(splits[k]) + len(group)) / targets[k]
        )
    )
    splits[choice].extend(group)

# 确认每张图片只分配一次
all_indices = sum(splits.values(), [])

assert len(all_indices) == len(images)
assert len(set(all_indices)) == len(images)

# 检查来源标识是否跨集合重复
split_ids = {}

for name, indices in splits.items():
    ids = set()
    for i in indices:
        ids.update(image_ids[i])
    split_ids[name] = ids

assert not (split_ids["train"] & split_ids["val"])
assert not (split_ids["train"] & split_ids["test"])
assert not (split_ids["val"] & split_ids["test"])

if any(not indices for indices in splits.values()):
    raise RuntimeError(
        "某个子集为空，请检查来源分组是否过大"
    )

# 保存文件名清单，不移动原始图片
for name, indices in splits.items():
    names = sorted(images[i].name for i in indices)
    path = OUT / f"{name}.txt"
    path.write_text(
        "\n".join(names) + "\n",
        encoding="utf-8"
    )

    print(f"{name}: {len(names)} 张")

print("总图片数:", len(images))
print("独立来源组数:", len(group_list))
print("最大来源组大小:", max(map(len, group_list)))
print("无法识别来源标识的图片数:", len(unknown))

if unknown:
    print("未识别示例:", unknown[:5])
    print("注意：这些图片尚未完成来源去重验证")

print("数据划分文件保存在:", OUT)
print("划分完成！")