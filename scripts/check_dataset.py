
from pathlib import Path
import random
from PIL import Image, ImageDraw

# 1. 数据集路径
ROOT = Path(r"D:\DINOv3-IMDL")
DATA = ROOT / "data" / "CASIA2"

AU = DATA / "Au"
TP = DATA / "Tp"
GT = DATA / "Gt"

RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

# 2. 检查文件夹
for folder in [AU, TP, GT]:
    if not folder.is_dir():
        raise FileNotFoundError(
            f"找不到文件夹: {folder}"
        )

# 3. 统计图片数量
extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

def get_images(folder):
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    )

au_files = get_images(AU)
tp_files = get_images(TP)
gt_files = get_images(GT)

print("========== CASIA2 数据集检查 ==========")
print("真实图片 Au:", len(au_files))
print("篡改图片 Tp:", len(tp_files))
print("标注掩码 Gt:", len(gt_files))

# 4. 根据文件名配对
# 例如：xxx.jpg -> xxx_gt.png
gt_dict = {p.stem.lower(): p for p in gt_files}

pairs = []
missing = []

for img_path in tp_files:
    stem = img_path.stem.lower()

    mask_path = (
        gt_dict.get(stem + "_gt")
        or gt_dict.get(stem)
    )

    if mask_path is None:
        missing.append(img_path.name)
    else:
        pairs.append((img_path, mask_path))

print("成功配对:", len(pairs))
print("未找到掩码:", len(missing))

if missing:
    print("未配对示例:", missing[:5])

if not pairs:
    raise RuntimeError("没有找到可配对的数据，请检查文件名")

# 5. 随机抽取4组，生成可视化
samples = random.Random(42).sample(
    pairs, min(4, len(pairs))
)

size = 256
row_height = 290

canvas = Image.new(
    "RGB",
    (size * 3, row_height * len(samples)),
    "white"
)

draw = ImageDraw.Draw(canvas)

for i, (img_path, mask_path) in enumerate(samples):
    with Image.open(img_path) as f:
        img = f.convert("RGB")

    with Image.open(mask_path) as f:
        mask = f.convert("L")

    # 原图和标注必须具有相同尺寸
    if img.size != mask.size:
        print("尺寸不匹配:", img_path.name,
              img.size, mask.size)
        continue

    # 兼容0/1和0/255两种掩码
    max_value = mask.getextrema()[1]
    threshold = 0 if max_value <= 1 else 127

    mask = mask.point(
        lambda v: 255 if v > threshold else 0
    )

    # 生成红色篡改区域叠加图
    red = Image.new("RGB", img.size, (255, 0, 0))
    mixed = Image.blend(img, red, 0.45)
    overlay = Image.composite(mixed, img, mask)

    # 缩放仅用于预览，不修改原始数据
    img = img.resize((size, size))
    mask = mask.resize(
        (size, size), Image.Resampling.NEAREST
    )
    overlay = overlay.resize((size, size))

    y = i * row_height
    draw.text((5, y + 5), img_path.name, fill="black")

    canvas.paste(img, (0, y + 30))
    canvas.paste(mask.convert("RGB"), (size, y + 30))
    canvas.paste(overlay, (size * 2, y + 30))

output = RESULTS / "dataset_preview.png"
canvas.save(output)

print("可视化保存至:", output)
print("========== 检查完成 ==========")