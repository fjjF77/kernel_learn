import pytest

import torch

from kernels.cuda.reduce import cuda_sum

from kernels.torch.reduce import torch_sum

@pytest.mark.parametrize("shape", [30, 128, 1020, 103142])
def test_cuda_sum(shape):
    x = torch.randn(shape, dtype=torch.float32, device="cuda")

    ans = cuda_sum(x)
    gt = torch_sum(x)
    assert torch.allclose(ans, gt)