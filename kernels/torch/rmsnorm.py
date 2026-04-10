import torch

def torch_rmsnorm(input, weight):
    # input: (m, n), weight: (n,)
    # 在最后一维上应用RMSNorm
    
    # 计算平方的均值
    square_sum = torch.sum(input * input, dim=-1, keepdim=True)  # (m, 1)
    mean_square = square_sum / input.size(-1)  # (m, 1)
    
    # 计算RMS
    rms = torch.sqrt(mean_square) + 1e-6  # (m, 1)
    
    # 应用归一化和缩放
    output = (input / rms) * weight  # broadcasting: (m, n) / (m, 1) * (n,)
    
    return output
