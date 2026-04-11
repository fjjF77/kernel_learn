import pytest

import torch

from kernels.cuda import cuda_rope

from kernels.torch.rope import torch_rope


@pytest.mark.parametrize("batch_size,head_dim", [
    (1, 64),
    (4, 64),
    (8, 128),
    (16, 256),
    (32, 512),
    (10, 768),
    (5, 1024),
])
def test_cuda_rope(batch_size, head_dim):
    input = torch.randn(batch_size, head_dim, dtype=torch.float32, device="cuda")
    max_seq_len = batch_size
    theta_base = 10000.0

    ans = cuda_rope(input, max_seq_len, theta_base)
    gt = torch_rope(input, max_seq_len, theta_base)
    
    assert torch.allclose(ans, gt)