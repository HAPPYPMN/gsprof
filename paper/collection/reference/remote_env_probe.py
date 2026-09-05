import shutil
import importlib.util

import torch
from torch.utils.cpp_extension import CUDA_HOME

print(f"torch={torch.__version__}")
print(f"torch_cuda={torch.version.cuda}")
print(f"cuda_home={CUDA_HOME}")
print(f"nvcc={shutil.which('nvcc')}")
for package in ("lpips", "torchmetrics", "skimage"):
    print(f"{package}={importlib.util.find_spec(package) is not None}")
