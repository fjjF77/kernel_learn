import torch

from kernels.cuda.elementwise import cuda_add

from kernels.torch.elementwise import torch_add

from perf.utils import run_with_warmup, print_gbytes

def create_data():
    shapes = [30, 1024, ,2048, 10312]
    for shape in shapes:
        a = torch.randn(shape, dtype=torch.float32, device="cuda")
        b = torch.randn(shape, dtype=torch.float32, device="cuda")
        yield a, b

def perf():
    for a, b in create_data():
        cuda_time = run_with_warmup(cuda_add, a, b)
        torch_time = run_with_warmup(torch_add, a, b)
        print_gbytes(f"cuda_add, shape: {a.shape}", cuda_time, a.numel() * 4 * 2)
        print_gbytes(f"torch_add, shape: {a.shape}", torch_time, a.numel() * 4 * 2)

if __name__ == "__main__":
    perf()