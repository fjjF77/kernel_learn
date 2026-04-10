import torch

from kernels.cuda import cuda_rmsnorm

from kernels.torch.rmsnorm import torch_rmsnorm

from perf.utils import run_with_warmup, print_gbytes

def create_data():
    configs = [
        (1, 128),
        (10, 256),
        (32, 512),
        (64, 1024),
        (100, 768),
        (128, 1024),
    ]
    for m, n in configs:
        input = torch.randn(m, n, dtype=torch.float32, device="cuda")
        weight = torch.randn(n, dtype=torch.float32, device="cuda")
        yield input, weight, (m, n)

def perf():
    for input, weight, (m, n) in create_data():
        # CUDA实现
        cuda_time = run_with_warmup(cuda_rmsnorm, input, weight)
        
        # PyTorch实现
        torch_time = run_with_warmup(torch_rmsnorm, input, weight)
        
        # 计算数据传输量(读input + 读weight + 写output)
        bytes = input.numel() * 4 + weight.numel() * 4 + input.numel() * 4
        
        print_gbytes(f"cuda_rmsnorm, shape: ({m}, {n})", cuda_time, bytes)
        print_gbytes(f"torch_rmsnorm, shape: ({m}, {n})", torch_time, bytes)
        print()

if __name__ == "__main__":
    perf()
