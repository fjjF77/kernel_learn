#include <cuda_runtime.h>
#include <torch/extension.h>

const int THREADS = 256;
const int ILP = 4; // 每个线程处理的元素数量

#define FLOAT4(x) (reinterpret_cast<float4 *>(&(x))[0])

// warp内规约求和
__device__ float warp_sum(float val){
    float warp_val = val;
    for(int mask = 16; mask > 0; mask >>= 1){
        warp_val += __shfl_xor_sync(0xffffffff, warp_val, mask);
    }
    return warp_val;
}

// RMSNorm kernel
// input: (m, n), output: (m, n), weight: (n,)
// 在最后一维(n)上应用RMSNorm
__global__ void rmsnorm_kernel(float* input, float* output, float* weight, int m, int n){
    // 计算当前处理的行
    int row = blockIdx.x;
    
    // 每个block处理一行
    // 使用shared memory存储平方和的中间结果
    __shared__ float s_sum;
    float local_sum = 0.0f;
    
    // 计算该行所有元素的平方和
    // 每个线程处理多个元素以提高性能(ILP)
    int tid = threadIdx.x;
    int n_aligned = ((n + THREADS * ILP - 1) / (THREADS * ILP)) * (THREADS * ILP);
    
    for(int i = tid * ILP; i < n_aligned; i += THREADS * ILP){
        // 边界检查
        if(i + 3 < n){
            // 向量化加载4个float
            float4 data = FLOAT4(input[row * n + i]);
            local_sum += data.x * data.x;
            local_sum += data.y * data.y;
            local_sum += data.z * data.z;
            local_sum += data.w * data.w;
        }
        else{
            // 处理剩余元素
            for(int j = 0; j < ILP && (i + j) < n; j++){
                float val = input[row * n + i + j];
                local_sum += val * val;
            }
        }
    }
    
    // warp-level规约
    float warp_val = warp_sum(local_sum);
    
    // 第一个线程将warp结果写入shared memory
    int lane_id = tid % 32;
    int warp_id = tid / 32;
    
    if(warp_id == 0){
        if(lane_id == 0){
            s_sum = 0.0f;
        }
        __syncthreads();
        
        if(lane_id == 0){
            atomicAdd(&s_sum, warp_val);
        }
    }
    
    __syncthreads();
    
    // 计算RMS值
    float rms = sqrtf(s_sum / n) + 1e-6f; // 添加小量避免除零
    
    // 计算输出: output = input / rms * weight
    for(int i = tid * ILP; i < n_aligned; i += THREADS * ILP){
        if(i + 3 < n){
            // 向量化加载和存储
            float4 data = FLOAT4(input[row * n + i]);
            float4 w_vec;
            
            // 加载对应的weight
            // 注意: weight可能不支持向量化，这里分别加载
            w_vec.x = weight[i + 0];
            w_vec.y = weight[i + 1];
            w_vec.z = weight[i + 2];
            w_vec.w = weight[i + 3];
            
            // 应用RMSNorm: (input / rms) * weight
            float4 result;
            result.x = data.x / rms * w_vec.x;
            result.y = data.y / rms * w_vec.y;
            result.z = data.z / rms * w_vec.z;
            result.w = data.w / rms * w_vec.w;
            
            FLOAT4(output[row * n + i]) = result;
        }
        else{
            // 处理剩余元素
            for(int j = 0; j < ILP && (i + j) < n; j++){
                output[row * n + i + j] = input[row * n + i + j] / rms * weight[i + j];
            }
        }
    }
}

// PyTorch接口函数
torch::Tensor cuda_rmsnorm(torch::Tensor input, torch::Tensor weight){
    TORCH_CHECK(input.dim() == 2, "input must be 2D tensor");
    TORCH_CHECK(weight.dim() == 1, "weight must be 1D tensor");
    TORCH_CHECK(input.size(1) == weight.size(0), "input's second dim must equal weight's size");
    
    int m = input.size(0);
    int n = input.size(1);
    
    auto options = torch::TensorOptions().dtype(input.dtype()).device(input.device());
    torch::Tensor output = torch::empty({m, n}, options);
    
    dim3 grid(m);
    dim3 block(THREADS);
    
    rmsnorm_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        m, n
    );
    
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
    m.def("cuda_rmsnorm", &cuda_rmsnorm, "rmsnorm cuda kernel");
}
