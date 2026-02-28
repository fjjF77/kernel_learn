import pytest

import torch

from kernels.cuda.elementwise import cuda_add

from kernels.torch.elementwise import torch_add

@pytest.mark.parametrize("shape", [30, 128, 1020, 103142])
def test_cuda_add(shape):
    a = torch.randn(shape, dtype=torch.float32, device="cuda")
    b = torch.randn(shape, dtype=torch.float32, device="cuda")

    ans = cuda_add(a, b)
    gt = torch_add(a, b)
    assert torch.allclose(ans, gt)