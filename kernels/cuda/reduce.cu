#include <cuda_runtime.h>
#include <torch/extension.h>

const int WARP_SIZE = 32;
const int THREADS_PER_BLOCK = 256;

// Warp内部的线程进行相加
__device__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int mask = WARP_SIZE >> 1; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}


// 蝶式规约，即2进制收缩
__device__ float block_reduce_sum(float val) {
    __shared__ float smem[32]; // 存储32个warp的结果
    
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    
    // Warp内部规约
    val = warp_reduce_sum(val);
    
    // 每个warp的lane 0将结果写入共享内存
    if (lane_id == 0) {
        smem[warp_id] = val;
    }
    __syncthreads();
    
    // 第一个warp进行最终规约
    val = (threadIdx.x < WARP_SIZE) ? smem[threadIdx.x] : 0.0f;
    if (warp_id == 0) {
        val = warp_reduce_sum(val);
    }
    
    return val;
}

// thread <<<32*32>>>
__global__ void reduce_kernel(const float* __restrict__ x, float* __restrict__ y, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    // 标量加载并累加，防止reduce的数组太大
    float sum = 0.0f;
    for (int i = tid; i < n; i += stride) {
        sum += x[i];
    }
    
    // Block级别的规约
    sum = block_reduce_sum(sum);
    
    // 写入结果
    if (threadIdx.x == 0) {
        atomicAdd(y, sum);
    }
}

// 向量访存版本：使用float4的reduce kernel
// thread <<<32*32>>>
__global__ void reduce_kernel_vectorized(const float* __restrict__ x, float* __restrict__ y, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    // 使用float4进行向量加载，每次加载4个float
    float sum = 0.0f;
    int i = tid * 4;
    
    // 向量化加载并累加
    for (; i + 3 < n; i += stride * 4) {
        float4 vec = reinterpret_cast<const float4*>(x)[i / 4];
        sum += vec.x + vec.y + vec.z + vec.w;
    }
    
    // 处理剩余元素
    for (int j = i; j < n; j += stride) {
        sum += x[j];
    }
    
    // Block级别的规约
    sum = block_reduce_sum(sum);
    
    // 写入结果
    if (threadIdx.x == 0) {
        atomicAdd(y, sum);
    }
}



// pytorch接口函数
torch::Tensor cuda_sum(torch::Tensor x){
    x = x.view(-1);
    int n = x.size(0);
    
    // 初始化输出为0
    auto options = torch::TensorOptions().dtype(x.dtype()).device(x.device());
    torch::Tensor y = torch::zeros(1, options);
    
    // 使用多个block以充分利用GPU
    int blocks = min(256, (n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
    
    reduce_kernel_scalar<<<blocks, THREADS_PER_BLOCK>>>(x.data_ptr<float>(), y.data_ptr<float>(), n);
    
    return y;
}

// pytorch接口函数 - 向量访存版本
torch::Tensor cuda_sum_vectorized(torch::Tensor x){
    x = x.view(-1);
    int n = x.size(0);
    
    // 初始化输出为0
    auto options = torch::TensorOptions().dtype(x.dtype()).device(x.device());
    torch::Tensor y = torch::zeros(1, options);
    
    // 使用多个block以充分利用GPU
    int blocks = min(256, (n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
    
    reduce_kernel_vectorized<<<blocks, THREADS_PER_BLOCK>>>(x.data_ptr<float>(), y.data_ptr<float>(), n);
    
    return y;
}

// 保持向后兼容，默认使用向量访存版本
torch::Tensor cuda_sum(torch::Tensor x){
    return cuda_sum_vectorized(x);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
    m.def("cuda_sum", &cuda_sum, "reduce sum kernel (default: vectorized)");
    m.def("cuda_sum_scalar", &cuda_sum_scalar, "reduce sum kernel (scalar memory access)");
    m.def("cuda_sum_vectorized", &cuda_sum_vectorized, "reduce sum kernel (vectorized memory access with float4)");
}