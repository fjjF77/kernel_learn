#include <cuda_runtime.h>
#include <torch/extension.h>

const int THREADS = 256;

#define FLOAT4(x) (reinterpret_cast<float4 *>(&(x))[0])

// warp内求最大值
__device__ float warp_max(float val) {
    float warp_val = val;
    for (int mask = 16; mask > 0; mask >>= 1) {
        warp_val = fmaxf(warp_val, __shfl_xor_sync(0xffffffff, warp_val, mask));
    }
    return warp_val;
}

// warp内求和
__device__ float warp_sum(float val) {
    float warp_val = val;
    for (int mask = 16; mask > 0; mask >>= 1) {
        warp_val += __shfl_xor_sync(0xffffffff, warp_val, mask);
    }
    return warp_val;
}

// 在最后一维上计算softmax
// input: (m, n), output: (m, n)
// grid: (m), block: (THREADS)
__global__ void softmax_kernel(float* input, float* output, int m, int n) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    // 每个block处理一行
    
    if (row >= m) {
        return;
    }
    
    __shared__ float s_max;
    __shared__ float s_sum;
    
    // 第一步：找最大值（数值稳定性）
    float local_max = -1e20f;
    for (int i = tid; i < n; i += THREADS) {
        local_max = fmaxf(local_max, input[row * n + i]);
    }
    
    float warp_max_val = warp_max(local_max);
    
    int lane_id = tid % 32;
    int warp_id = tid / 32;
    
    if (warp_id == 0) {
        if (lane_id == 0) {
            s_max = -1e20f;
        }
        __syncthreads();
        
        if (lane_id == 0) {
            atomicMax(&s_max, warp_max_val);
        }
    }
    
    __syncthreads();
    
    // 第二步：计算exp的和
    float local_sum = 0.0f;
    for (int i = tid; i < n; i += THREADS) {
        local_sum += expf(input[row * n + i] - s_max);
    }
    
    float warp_sum_val = warp_sum(local_sum);
    
    if (warp_id == 0) {
        if (lane_id == 0) {
            s_sum = 0.0f;
        }
        __syncthreads();
        
        if (lane_id == 0) {
            atomicAdd(&s_sum, warp_sum_val);
        }
    }
    
    __syncthreads();
    
    // 第三步：计算softmax
    for (int i = tid; i < n; i += THREADS) {
        output[row * n + i] = expf(input[row * n + i] - s_max) / s_sum;
    }
}

// 向量化版本
__global__ void softmax_kernel_vec(float* input, float* output, int m, int n) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    
    if (row >= m) {
        return;
    }
    
    __shared__ float s_max;
    __shared__ float s_sum;
    
    // 第一步：找最大值
    float local_max = -1e20f;
    int n_aligned = ((n + 3) / 4) * 4;
    
    for (int i = tid * 4; i < n_aligned; i += THREADS * 4) {
        if (i + 3 < n) {
            float4 data = FLOAT4(input[row * n + i]);
            local_max = fmaxf(local_max, data.x);
            local_max = fmaxf(local_max, data.y);
            local_max = fmaxf(local_max, data.z);
            local_max = fmaxf(local_max, data.w);
        } else {
            for (int j = 0; j < 4 && (i + j) < n; j++) {
                local_max = fmaxf(local_max, input[row * n + i + j]);
            }
        }
    }
    
    float warp_max_val = warp_max(local_max);
    
    int lane_id = tid % 32;
    int warp_id = tid / 32;
    
    if (warp_id == 0) {
        if (lane_id == 0) {
            s_max = -1e20f;
        }
        __syncthreads();
        
        if (lane_id == 0) {
            atomicMax(&s_max, warp_max_val);
        }
    }
    
    __syncthreads();
    
    // 第二步：计算exp的和
    float local_sum = 0.0f;
    for (int i = tid * 4; i < n_aligned; i += THREADS * 4) {
        if (i + 3 < n) {
            float4 data = FLOAT4(input[row * n + i]);
            local_sum += expf(data.x - s_max);
            local_sum += expf(data.y - s_max);
            local_sum += expf(data.z - s_max);
            local_sum += expf(data.w - s_max);
        } else {
            for (int j = 0; j < 4 && (i + j) < n; j++) {
                local_sum += expf(input[row * n + i + j] - s_max);
            }
        }
    }
    
    float warp_sum_val = warp_sum(local_sum);
    
    if (warp_id == 0) {
        if (lane_id == 0) {
            s_sum = 0.0f;
        }
        __syncthreads();
        
        if (lane_id == 0) {
            atomicAdd(&s_sum, warp_sum_val);
        }
    }
    
    __syncthreads();
    
    // 第三步：计算softmax
    for (int i = tid * 4; i < n_aligned; i += THREADS * 4) {
        if (i + 3 < n) {
            float4 result;
            float4 data = FLOAT4(input[row * n + i]);
            result.x = expf(data.x - s_max) / s_sum;
            result.y = expf(data.y - s_max) / s_sum;
            result.z = expf(data.z - s_max) / s_sum;
            result.w = expf(data.w - s_max) / s_sum;
            FLOAT4(output[row * n + i]) = result;
        } else {
            for (int j = 0; j < 4 && (i + j) < n; j++) {
                output[row * n + i + j] = expf(input[row * n + i + j] - s_max) / s_sum;
            }
        }
    }
}

// PyTorch接口
torch::Tensor cuda_softmax(torch::Tensor input) {
    TORCH_CHECK(input.dim() == 2, "input must be 2D tensor");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "input must be float32");
    
    int m = input.size(0);
    int n = input.size(1);
    
    auto options = torch::TensorOptions().dtype(input.dtype()).device(input.device());
    torch::Tensor output = torch::empty({m, n}, options);
    
    dim3 grid(m);
    dim3 block(THREADS);
    
    // 使用向量化版本
    if (n % 4 == 0) {
        softmax_kernel_vec<<<grid, block>>>(
            input.data_ptr<float>(),
            output.data_ptr<float>(),
            m, n
        );
    } else {
        softmax_kernel<<<grid, block>>>(
            input.data_ptr<float>(),
            output.data_ptr<float>(),
            m, n
        );
    }
    
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("cuda_softmax", &cuda_softmax, "softmax cuda kernel");
}
