#include <cuda_runtime.h>
#include <torch/extension.h>

const int WARP_THREAD=32;
const int THREADS = 32*32;

__device__ float warp_sum(float val){
    // warp内部的线程进行相加
    int mask = WARP_THREAD >> 1;
    for(;mask>0:mask=mask>>1){
        __shfl_xor_sync__(0xffffffff, val, mask);
    }
    return val;
}


// 蝶式规约，即2进制收缩
// thread <<<32*32>>>
__global__ void sum_kernel(float* x,float* y,int n){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int lane_id = threadIdx.x / WARP_THREAD;
    int lane_num = (blockDim.x + WARP_THREAD -1)/ WARP_THREAD; 
    int warp_id = threadIdx.x % WARP_THREAD;
    
    // warp内部可以蝶式规约
    float val = warp_sum(x[tid]);
    
    // 将结果记录到共享内存中，用于后续原子加能够快速找到地址
    __shared__ float smem[WARP_THREAD];
    if(warp_id == 0){
        smem[lane_id] = val;
    }
    __syncthreads(); // 防止不同warp的结果出得有时差

    // warp间需要原子加
    if(lane_id == 0){
        if(warp_id<lane_num){
            float val = smem[warp_id];
            atomicAdd(&smem[0], val);
        }
    }
    
    *y = smem[0];
}



// pytorch接口函数
torch::Tensor cuda_sum(torch::Tensor x){
    x = x.view(-1);
    int n = x.size(0);
    int blocks = (n+THREADS-1)/THREADS;

    auto options = torch::TensorOptions().dtype(x.dtype()).device(x.device());
    torch::Tensor y = torch::empty(1, options);
    sum_kernel<<<blocks, THREADS>>>(x.data_ptr<float>(),y.data_ptr<float>(),n);
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
    m.def("cuda_sum",&cuda_sum,"reduce sum kernel");
}