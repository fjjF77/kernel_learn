import pytest

import torch

from kernels.cuda import cuda_sum, cuda_sum_scalar, cuda_sum_vectorized

from kernels.torch.reduce import torch_sum

@pytest.mark.parametrize("shape", [30, 128, 1020, 103142])
def test_cuda_sum(shape):
    x = torch.randn(shape, dtype=torch.float32, device="cuda")

    ans = cuda_sum(x)
    gt = torch_sum(x)
    assert torch.allclose(ans, gt)

@pytest.mark.parametrize("shape", [30, 128, 1020, 103142])
def test_cuda_sum_scalar(shape):
    x = torch.randn(shape, dtype=torch.float32, device="cuda")
    
    ans = cuda_sum(x)
    gt = torch_sum(x)
    assert torch.allclose(ans, gt)

@pytest.mark.parametrize("shape", [30, 128, 1020, 103142])
def test_cuda_sum_vectorized(shape):
    x = torch.randn(shape, dtype=torch.float32, device="cuda")
    
    ans = cuda_sum_vectorized(x)
    gt = torch_sum(x)
    assert torch.allclose(ans, gt)