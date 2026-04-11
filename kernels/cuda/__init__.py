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

rope = load(
    name="rope",
    sources=[os.path.join(cuda_src_dir, "rope.cu")],
    verbose=True,
)
cuda_rope = rope.cuda_rope

swiglu = load(
    name="swiglu",
    sources=[os.path.join(cuda_src_dir, "swiglu.cu")],
    verbose=True,
)
cuda_swiglu = swiglu.cuda_swiglu

softmax = load(
    name="softmax",
    sources=[os.path.join(cuda_src_dir, "softmax.cu")],
    verbose=True,
)
cuda_softmax = softmax.cuda_softmax
