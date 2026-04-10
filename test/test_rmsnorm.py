import pytest

import torch

from kernels.cuda import cuda_rmsnorm

from kernels.torch.rmsnorm import torch_rmsnorm

@pytest.mark.parametrize("m,n", [
    (1, 128),
    (10, 256),
    (32, 512),
    (64, 1024),
    (100, 768),
])
def test_cuda_rmsnorm(m, n):
    input = torch.randn(m, n, dtype=torch.float32, device="cuda")
    weight = torch.randn(n, dtype=torch.float32, device="cuda")

    ans = cuda_rmsnorm(input, weight)
    gt = torch_rmsnorm(input, weight)
    
    assert torch.allclose(ans, gt, rtol=1e-3, atol=1e-5)
