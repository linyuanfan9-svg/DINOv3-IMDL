
import sys
import torch

print("=" * 50)
print("DINOv3-IMDL GPU 环境检测")
print("=" * 50)

# 1. Python 环境
print("Python 版本:", sys.version)
print("Python 路径:", sys.executable)

# 2. PyTorch 环境
print("PyTorch 版本:", torch.__version__)
print("CUDA 版本:", torch.version.cuda)
print("CUDA 是否可用:", torch.cuda.is_available())

# 3. GPU 测试
if torch.cuda.is_available():

    device = torch.device("cuda:0")

    print("GPU 名称:", torch.cuda.get_device_name(0))

    props = torch.cuda.get_device_properties(0)
    print("GPU 显存:", round(props.total_memory / 1024**3, 2), "GB")

    # 创建两个 GPU 张量
    a = torch.randn(512, 512, device=device)
    b = torch.randn(512, 512, device=device)

    # GPU 矩阵乘法
    c = torch.matmul(a, b)
    torch.cuda.synchronize()

    print("计算结果形状:", c.shape)
    print("GPU 计算测试成功！")

else:
    print("GPU 不可用，请检查 CUDA 环境！")

print("=" * 50)