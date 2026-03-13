#include <cuda_runtime.h>
#include <torch/extension.h>

#define FLOAT4(x) (reinterpret_cast<float4 *>(&(x))[0])

__global__ void add(float* a,float* b, float* c, int n){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if(tid<n){
        c[tid] = a[tid] + b[tid];
    }
}

// grid: (n/BN), block: (BN/4)
__global__ void addv1(float* a,float* b, float* c,int n){
    int tid = 4*(blockIdx.x * blockDim.x + threadIdx.x);
    if(tid + 3 < n){
        float4 float4_a = FLOAT4(a[tid]);
        float4 float4_b = FLOAT4(b[tid]);
        float4 reg;
        reg.x = float4_a.x +float4_b.x;
        reg.y = float4_a.y +float4_b.y;
        reg.z = float4_a.z +float4_b.z;
        reg.w = float4_a.w +float4_b.w;
        FLOAT4(c[tid]) = reg;
    }
    else if(tid < n){
        for(int i=tid;i<n;i++){
            c[i] = a[i] + b[i];
        }
    }
}


torch::Tensor cuda_add(torch::Tensor a, torch::Tensor b){
    int num = a.numel();
    TORCH_CHECK(num == b.numel(), "a could not add with b for different numel");

    auto options = torch::TensorOptions().dtype(a.dtype()).device(a.device());
    torch::Tensor c = torch::empty(num, options);

    int THREADS = 256;
    // int grid_x = (num + THREADS -1) / THREADS;
    // add<<<grid_x, THREADS>>>(a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), num);

    int grid_x = (num + THREADS -1) / THREADS;
    addv1<<<grid_x, THREADS/4 >>>(a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), num);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
    m.def("cuda_add", &cuda_add, "add cuda kernel");
}

