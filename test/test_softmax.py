import pytest

import torch

from kernels.cuda import cuda_softmax

from kernels.torch.softmax import torch_softmax


@pytest.mark.parametrize("m,n", [
    (1, 64),
    (4, 128),
    (8, 256),
    (16, 512),
    (32, 1024),
])
def test_cuda_softmax(m, n):
    input = torch.randn(m, n, dtype=torch.float32, device="cuda")

    ans = cuda_softmax(input)
    gt = torch_softmax(input)
    
    assert torch.allclose(ans, gt)