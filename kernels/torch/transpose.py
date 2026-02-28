import torch

def torch_transpose(x):
    return torch.transpose(x, -2, -1)