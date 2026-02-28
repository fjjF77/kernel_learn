import time

import torch

def run_with_warmup(func, warm_up_iters=3, main_iters=10, *args, **kwargs):
    for _ in range(warm_up_iters):
        func(*args, **kwargs)
    
    times_lst = []
    for _ in range(main_iters):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        func(*args, **kwargs)
        end_event.record()
        torch.cuda.synchronize()
        times_lst.append(start_event.elapsed_time(end_event))
    return sum(times_lst) * 1e-3 / main_iters # s


def print_gbytes(name, time, bytes):
    gbytes = bytes / time / 1e9
    print(f"{name} {gbytes:.2f} GB/s")

def print_tflops(name, time, flops):
    tflops = flops / time / 1e12
    print(f"{name} {tflops:.2f} TFLOPS")