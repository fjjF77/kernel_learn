import torch

def torch_softmax(x):
    return torch.softmax(x, dim=-1)
