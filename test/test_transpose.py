import pytest

import torch

from kernels.cuda.transpose import cuda_transpose

from kernels.torch.transpose import torch_transpose


@pytest.mark.parametrize("shape", [(28, 32), (128, 128), (156, 916)])
def test_cuda_transpose(shape):
    x = torch.randn(shape, dtype=torch.float32, device="cuda")

    ans = cuda_transpose(x)
    gt = torch_transpose(x)
    assert torch.allclose(ans, gt)