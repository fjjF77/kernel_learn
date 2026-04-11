import torch

def torch_swiglu(input, gate, up):
    # SwiGLU: swish(input * gate) * up
    return torch.nn.functional.silu(input * gate) * up
