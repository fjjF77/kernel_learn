#include <cuda_runtime.h>
#include <torch/extension.h>

#define FLOAT4(x) (reinterpret_cast<float4 *>(&(x))[0])

const int THREADS = 256;

// sigmoid函数
__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// swish函数: x * sigmoid(x)
__device__ float swish(float x) {
    return x * sigmoid(x);
}

// SwiGLU kernel
// input: (m, n), gate: (m, n), up: (m, n)
// output: swish(input * gate) * up
// grid: (m), block: (THREAD)
__global__ void swiglu_kernel(float* input, float* gate, float* up, float* output, int m, int n) 
{    
    int row = blockIdx.x;
    int col = threadIdx.x;
    
    if (row >= m || col >= n) {
        return;
    }
    
    int idx = row * n + col;
    
    // SwiGLU: swish(input * gate) * up
    float gate_val = gate[idx];
    float up_val = up[idx];
    float input_val = input[idx];
    
    float swish_val = swish(input_val * gate_val);
    output[idx] = swish_val * up_val;
}

// 向量化版本
__global__ void swiglu_kernel_vec(float* input, float* gate, float* up, float* output, int m, int n) 
{    
    int row = blockIdx.x;
    int tid = threadIdx.x;
    
    if (row >= m) {
        return;
    }
    
    // 每个线程处理4个元素
    int n_aligned = ((n + 3) / 4) * 4;
    
    for (int i = tid * 4; i < n_aligned; i += THREADS * 4) {
        if (i + 3 < n) {
            int idx = row * n + i;
            
            // 向量化加载
            float4 input4 = FLOAT4(input[idx]);
            float4 gate4 = FLOAT4(gate[idx]);
            float4 up4 = FLOAT4(up[idx]);
            
            // 计算
            float4 result;
            result.x = swish(input4.x * gate4.x) * up4.x;
            result.y = swish(input4.y * gate4.y) * up4.y;
            result.z = swish(input4.z * gate4.z) * up4.z;
            result.w = swish(input4.w * gate4.w) * up4.w;
            
            // 向量化存储
            FLOAT4(output[idx]) = result;
        } else {
            // 处理剩余元素
            for (int j = 0; j < 4 && (i + j) < n; j++) {
                int idx = row * n + i + j;
                float swish_val = swish(input[idx] * gate[idx]);
                output[idx] = swish_val * up[idx];
            }
        }
    }
}

// PyTorch接口
torch::Tensor cuda_swiglu(torch::Tensor input, torch::Tensor gate, torch::Tensor up) {
    TORCH_CHECK(input.dim() == 2, "input must be 2D tensor");
    TORCH_CHECK(gate.dim() == 2, "gate must be 2D tensor");
    TORCH_CHECK(up.dim() == 2, "up must be 2D tensor");
    TORCH_CHECK(input.sizes() == gate.sizes(), "input and gate must have same size");
    TORCH_CHECK(input.sizes() == up.sizes(), "input and up must have same size");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "input must be float32");
    
    int m = input.size(0);
    int n = input.size(1);
    
    auto options = torch::TensorOptions().dtype(input.dtype()).device(input.device());
    torch::Tensor output = torch::empty({m, n}, options);
    
    dim3 grid(m);
    dim3 block(THREADS);
    
    // 使用向量化版本
    if (n % 4 == 0) {
        swiglu_kernel_vec<<<grid, block>>>(
            input.data_ptr<float>(),
            gate.data_ptr<float>(),
            up.data_ptr<float>(),
            output.data_ptr<float>(),
            m, n
        );
    } else {
        swiglu_kernel<<<grid, block>>>(
            input.data_ptr<float>(),
            gate.data_ptr<float>(),
            up.data_ptr<float>(),
            output.data_ptr<float>(),
            m, n
        );
    }
    
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("cuda_swiglu", &cuda_swiglu, "swiglu cuda kernel");
}
