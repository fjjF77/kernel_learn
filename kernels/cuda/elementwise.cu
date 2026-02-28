#include<cuda_run_time.h>

#define float4(x) reinterpret_cast<float4*>(&x)[0];

__global__ void add(const float* a,const float* b, float* c, int n){
    int bid = blockIdx.x * blockDim.x + threadIdx.x;
    if(tid<n){
        c[tid] = a[tid] + b[tid];
    }
}

__global__ void addv1(const float* a,const float* b, float* c,int n){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if(tid + 3 < n){
        float4 float4_a = float4(a[tid]);
        float4 float4_b = float4(b[tid]);
        c[tid + 0] = float4_a.x +float4_b.x;
        c[tid + 1] = float4_a.y +float4_b.y;
        c[tid + 2] = float4_a.z +float4_b.z;
        c[tid + 3] = float4_a.w +float4_b.w;
    }
    else if(tid < n){
        for(int i=tid;i<n;i++){
            c[i] = a[i] + b[i];
        }
    }
}


float cuda_add(torch::Torch a, torch::Torch b){
    int num = a.numel();
    TORCH_CHECK(num == b.numel(), "a could not add with b for different numel");

    torch::Torch c = torch::empty(num, dtype=a.dtype,, device=a.device);

    int THREADS = 256;
    int grid_x = (num + THREADS -1) / THREADS;
    add<<<grid_x, THREADS>>>(a, b, c, num);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
    m.def("cuda_add", &add, "add cuda kernel");
}

