# DINOv3-IMDL

基于 DINOv3 ViT-S/16 的图像篡改定位实验。基线模型将图像缩放到 256 × 256，提取冻结主干网络第 2、5、8、11 层（从 0 开始计数）的特征，再训练卷积解码器预测像素级篡改掩码。仓库还包含水平翻转增强、特征融合和 LoRA 微调实验。

## 准备环境

建议使用 Python 3.11。在项目根目录执行以下命令。使用 NVIDIA GPU 时，先安装与本机 CUDA 环境匹配的 PyTorch 和 torchvision。

```bash
python -m pip install -r requirements.txt
git clone https://github.com/facebookresearch/dinov3.git third_party/dinov3
git -C third_party/dinov3 checkout 6876159a11b4df116f30f667f8c9888617df0751
```

按 [DINOv3 官方说明](https://github.com/facebookresearch/dinov3) 获取 ViT-S/16 的 LVD-1689M 预训练权重。自行准备 CASIA v2.0 篡改图像和对应的二值掩码，按以下路径放置文件。

```text
weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth
third_party/dinov3/hubconf.py
data/CASIA2/Tp/             篡改图像
data/CASIA2/Gt/             与原图同尺寸的掩码
data/splits/                仓库已附训练、验证和测试清单
```

例如，`Tp/example.jpg` 可匹配 `Gt/example_gt.png` 或 `Gt/example.png`。请保留数据集原始文件名。三个清单分别包含 4,363、382 和 378 个文件名。仓库不包含数据集、预训练权重、特征缓存和训练结果。

## 训练与验证

```bash
python datasets/dataset.py
python scripts/train_baseline.py
```

第一条命令检查数据加载。第二条命令自动选择 CUDA 或 CPU，首次运行时将训练和验证特征写入 `data/feature_cache/`，约需 3.8 GiB 磁盘空间。训练脚本按验证集 Micro-F1 保存最佳解码器。

| 文件 | 内容 |
| --- | --- |
| `checkpoints/baseline_best.pth` | 最佳解码器权重与训练信息 |
| `results/baseline_log.csv` | 每轮损失、F1 和 IoU 等指标 |
| `results/baseline_val_preview.png` | 验证图像、真实掩码与预测掩码 |

完成基线训练后，可继续训练水平翻转增强模型并在验证集上评估两个模型的等权概率平均结果。

```bash
python scripts/cache_hflip_features.py
python scripts/train_baseline_hflip.py
python scripts/evaluate_baseline_hflip_ensemble.py
```

## 路径与数据划分

使用仓库附带的划分时无需运行 `scripts/split_dataset.py`。重新运行它会覆盖三个清单，部分实验脚本还会检查样本数量。

`scripts/` 下的 `split_dataset.py`、`check_dataset.py`、`audit_dataset_split.py` 和 `inspect_prediction.py` 默认使用 `D:\DINOv3-IMDL`。若项目位于其他目录，请在运行这些脚本前将其中的 `ROOT` 改为 `Path(__file__).resolve().parents[1]`。`check_dataset.py` 还会检查 `data/CASIA2/Au/` 真实图像目录。
