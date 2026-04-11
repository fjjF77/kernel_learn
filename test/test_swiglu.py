import pytest

import torch

from kernels.cuda import cuda_swiglu

from kernels.torch.swiglu import torch_swiglu


@pytest.mark.parametrize("m,n", [
    (1, 64),
    (4, 128),
    (8, 256),
    (16, 512),
    (32, 1024),
])
def test_cuda_swiglu(m, n):
    input = torch.randn(m, n, dtype=torch.float32, device="cuda")
    gate = torch.randn(m, n, dtype=torch.float32, device="cuda")
    up = torch.randn(m, n, dtype=torch.float32, device="cuda")

    ans = cuda_swiglu(input, gate, up)
    gt = torch_swiglu(input, gate, up)
    
    assert torch.allclose(ans, gt)
