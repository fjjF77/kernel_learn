import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

cuda_src_dir = Path(__file__).parent

elementwise = load(
    name="elementwise",
    sources=[os.path.join(cuda_src_dir, "elementwise.cu")],
    verbose=True,
)
cuda_add = elementwise.cuda_add

reduce = load(
    name="reduce",
    sources=[os.path.join(cuda_src_dir, "reduce.cu")],
    verbose=True,
)
cuda_sum = reduce.cuda_sum

transpose = load(
    name="transpose",
    sources=[os.path.join(cuda_src_dir, "transpose.cu")],
    verbose=True,
)
cuda_transpose = transpose.cuda_transpose

rmsnorm = load(
    name="rmsnorm",
    sources=[os.path.join(cuda_src_dir, "rmsnorm.cu")],
    verbose=True,
)
cuda_rmsnorm = rmsnorm.cuda_rmsnorm
