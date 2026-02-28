import torch

from kernels.cuda.transpose import cuda_transpose

from kernels.torch.transpose import torch_transpose

from perf.utils import run_with_warmup, print_gbytes

def create_data():
    shapes = [(128, 128), (128, 1020), (1024, 1024), (1024, 2048), (2048, 1024)]
    for shape in shapes:
        x = torch.randn(shape, dtype=torch.float32, device="cuda")
        yield x

def perf():
    for x in create_data():
        cuda_time = run_with_warmup(cuda_transpose, x)
        torch_time = run_with_warmup(torch_transpose, x)
        print_gbytes(f"cuda_transpose, shape: {x.shape}", cuda_time, x.numel() * 4 * 2)
        print_gbytes(f"torch_transpose, shape: {x.shape}", torch_time, x.numel() * 4 * 2)

if __name__ == "__main__":
    perf()