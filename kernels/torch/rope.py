import torch

def torch_rope(input, max_seq_len, theta_base=10000.0):
    # input: (batch_size, head_dim)
    batch_size, head_dim = input.shape
    assert head_dim % 2 == 0, "head_dim must be even"
    
    device = input.device
    dtype = input.dtype
    
    # 分成两半
    x1 = input[:, :head_dim//2]
    x2 = input[:, head_dim//2:]
    
    # 位置索引和角度
    positions = torch.arange(batch_size, device=device, dtype=dtype).unsqueeze(1)
    dim_indices = torch.arange(head_dim // 2, device=device, dtype=dtype).unsqueeze(0)
    exponents = -2.0 * dim_indices / head_dim
    thetas = theta_base ** exponents
    angles = positions * thetas
    
    # cos/sin
    cos_vals = torch.cos(angles)
    sin_vals = torch.sin(angles)
    
    # 旋转变换
    y1 = x1 * cos_vals - x2 * sin_vals
    y2 = x1 * sin_vals + x2 * cos_vals
    
    # 拼接回去
    output = torch.cat([y1, y2], dim=1)
    
    return output
