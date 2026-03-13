#include <cuda_runtime.h>
#include <torch/extension.h>

const int BM = 16;
const int BN = 32;

#define FLOAT4(x) (reinterpret_cast<float4 *>(&(x))[0])

// 二维矩阵
// grid<<<m/BM,n/BN>>>, block<<<BM,BN>>>
__global__ void transpose(float* x, float* y, int m, int n){
    // blockDim.x == BM, blockDim.y == BN
    int x_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int y_tid = blockIdx.y * blockDim.y + threadIdx.y;
    if((x_tid > m) || (y_tid > n)){
        return;
    }

    // 读数据
    // 放共享内存里
    __shared__ float smem[BM * BN];
    
    // 共享内存转置
    int idx = x_tid * n + y_tid;
    smem[threadIdx.y * BM + threadIdx.x] = x[idx];
    __syncthreads();

    // 存数据
    // 写不连续了
    // y[(blockIdx.y + threadIdx.y) * blockDim.y + (blockIdx.x + threadIdx.x)] = smem[threadIdx.y * blockDim.y + threadIdx.x]

    // 写连续
    int r_tid = threadIdx.x * BN + threadIdx.y;
    int new_tx = r_tid / BM, new_ty = r_tid % BM;
    int w_tid = new_tx * BM + new_ty;
    int new_x_tid = blockIdx.y * blockDim.y + new_tx;
    int new_y_tid = blockIdx.x * blockDim.x + new_ty;
    y[new_x_tid * m + new_y_tid] = smem[new_tx * BM + new_ty];
}


// 共享内存避免bank conflict
// grid<<<m/BM,n/4/BN>>>, block<<<BM,BN>>>
__global__ void transpose_v2(float* x, float* y, int m, int n){
    // 计算读x坐标
    int x_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int y_tid = blockIdx.y * blockDim.y + threadIdx.y;
    int tid = x_tid * BN + y_tid;

    __shared__ float smem[(BM + 1) * BN]; // avoid bank conflict
    // 计算写smem坐标
    int smem_w_tid = threadIdx.y * (BM + 1) + threadIdx.x;
    // 共享内存不连续读
    smem[smem_w_tid] = x[tid];

    // 计算读smem坐标
    int thread_tid = threadIdx.x * BN + threadIdx.y; 
    int new_tx = thread_tid / BM, new_ty = thread_tid % BM;
    int new_tid = new_tx * (BM + 1) + new_ty;

    // 计算写y坐标
    x_tid = blockIdx.y * blockDim.y + new_tx;
    y_tid = blockIdx.x * blockDim.x + new_ty;
    tid = x_tid * BM + y_tid;
    // 共享内存连续写
    y[tid] = smem[new_tid];
}


// 向量化访存
// grid<<<m/BM,n/4/BN>>>, block<<<BM,BN>>>
__global__ void transpose_v3(float* x, float* y, int m, int n){
    // 读数据，放共享内存里
    int x_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int y_tid = blockIdx.y * blockDim.y + threadIdx.y;

    int smem_r_tid = threadIdx.y * BM + threadIdx.x; 
    __shared__ float smem[4*BN*BM];
    // 这里不考虑矩阵不整除4的情况了，要不会导致代码很繁琐，降低性能
    float4 x4 = FLOAT4(x[x_tid* n  + 4 * y_tid]);
    smem[smem_r_tid + 0 * BM] = x4.x;
    smem[smem_r_tid + 1 * BM] = x4.y;
    smem[smem_r_tid + 2 * BM] = x4.z;
    smem[smem_r_tid + 3 * BM] = x4.w;
    
    // 共享内存连续写
    int tid = threadIdx.x * BN + 4 * threadIdx.y; // 获取真实的idx， e.g. 0,4,8,12,...
    int new_tx = tid / BM, new_ty = tid % BM / 4; // 基于真实的idx计算转置后的idx，注意y方向上需要除以4，x方向上不用管因为计算的还是真实的idx
    int w_x_tid = 4 * blockIdx.y * blockDim.y + new_tx; // ？？？ old (1,1) -> old true (1,4) -> new true (4,1)，那么new true (3,1)怎么覆盖？
    int w_y_tid = blockIdx.x * blockDim.x + 4 * new_ty;
    int w_tid = w_y_tid * m + w_x_tid;
    float4 smem4 = FLOAT4(smem[tid]);
    y[w_tid + 0] = smem4.x;
    y[w_tid + 1] = smem4.y;
    y[w_tid + 2] = smem4.z;
    y[w_tid + 3] = smem4.w;
}



// pytorch接口函数
torch::Tensor cuda_transpose(torch::Tensor x){
    TORCH_CHECK(x.dim() == 2, "transpose input dim not equal to 2");
    
    int m = x.size(-2), n = x.size(-1);
    TORCH_CHECK(m % 4==0 && n % 4 ==0, "vectorize could not be used!");

    auto options = torch::TensorOptions().dtype(x.dtype()).device(x.device());
    torch::Tensor y = torch::empty((n,m), options);

    dim3 blocks = dim3( (m+BM-1)/BM, (n+BN-1)/BN, 1);
    dim3 thhreads = dim3(BM,BN,1);

    transpose<<<blocks, threads>>>(x.data_ptr<float>(), y.data_ptr<float>(), m,n);
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
    m.def("cuda_transpose", &cuda_transpose, "matrix transpose kernel");
}