import torch

from kernels.cuda.reduce import cuda_sum

from kernels.torch.reduce import torch_sum

from perf.utils import run_with_warmup, print_gbytes

def create_data():
    shapes = [30, 1024, ,2048, 10312]
    for shape in shapes:
        a = torch.randn(shape, dtype=torch.float32, device="cuda")
        yield a

def perf():
    for a in create_data():
        cuda_time = run_with_warmup(cuda_sum, a)
        torch_time = run_with_warmup(torch_sum, a)
        print_gbytes(f"cuda_sum, shape: {a.shape}", cuda_time, a.numel() * 4 * 2)
        print_gbytes(f"torch_sum, shape: {a.shape}", torch_time, a.numel() * 4 * 2)

if __name__ == "__main__":
    perf()