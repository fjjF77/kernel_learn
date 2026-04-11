#include <cuda_runtime.h>
#include <torch/extension.h>
#include <math.h>

const int THREADS = 256;
const int ILP = 4;

#define FLOAT4(x) (reinterpret_cast<float4 *>(&(x))[0])

// grid: (batch_size), block: (THREADS)
__global__ void rope_kernel(
    float* input, 
    float* output, 
    int batch_size, 
    int head_dim, 
    int max_seq_len,
    float theta_base) {
    
    // 每块处理一行
    int seq_pos = blockIdx.x;
    
    if (seq_pos >= batch_size) {
        return;
    }
    
    int tid = threadIdx.x;
    
    // 行内需要处理的对数
    int num_pairs = head_dim / 2;
    
    // 每对通过循环处理，ILP方式
    for (int pair_idx = tid * ILP; pair_idx < num_pairs; pair_idx += THREADS * ILP) {
        for (int j = 0; j < ILP && (pair_idx + j) < num_pairs; j++) {
            int current_pair = pair_idx + j;
            
            int dim1 = current_pair;          // 奇数位置
            int dim2 = current_pair + num_pairs;  // 偶数位置
            
            float x1 = input[seq_pos * head_dim + dim1];
            float x2 = input[seq_pos * head_dim + dim2];
            
            // 准备theta
            // theta_i = theta_base^(-2*i/d) for i in [0, d/2)
            float exponent = -2.0f * current_pair / (float)head_dim;
            float theta = powf(theta_base, exponent) * seq_pos;
            
            float cos_theta = cosf(theta);
            float sin_theta = sinf(theta);
            
            // 变换坐标
            // [x1, x2] -> [x1*cos - x2*sin, x1*sin + x2*cos]
            float y1 = x1 * cos_theta - x2 * sin_theta;
            float y2 = x1 * sin_theta + x2 * cos_theta;

            output[seq_pos * head_dim + dim1] = y1;
            output[seq_pos * head_dim + dim2] = y2;
        }
    }
}

// 向量化读取
// grid: (batch_size), block: (THREADS)
__global__ void rope_kernel_vec(
    float* input, 
    float* output, 
    int batch_size, 
    int head_dim, 
    int max_seq_len,
    float theta_base) {
    
    int seq_pos = blockIdx.x;
    
    if (seq_pos >= batch_size) {
        return;
    }
    
    int tid = threadIdx.x;
    int num_pairs = head_dim / 2;
    int pairs_per_thread = 4;
    
    for (int pair_start = tid * pairs_per_thread; pair_start < num_pairs; pair_start += THREADS * pairs_per_thread) {
        if (pair_start + 3 < num_pairs) {
            float4 x1_vec, x2_vec;
            
            x1_vec = FLOAT4(input[seq_pos * head_dim + pair_start]);
            x2_vec = FLOAT4(input[seq_pos * head_dim + num_pairs + pair_start]);
            
            float theta0 = powf(theta_base, -2.0f * (pair_start + 0) / (float)head_dim) * seq_pos;
            float theta1 = powf(theta_base, -2.0f * (pair_start + 1) / (float)head_dim) * seq_pos;
            float theta2 = powf(theta_base, -2.0f * (pair_start + 2) / (float)head_dim) * seq_pos;
            float theta3 = powf(theta_base, -2.0f * (pair_start + 3) / (float)head_dim) * seq_pos;
            
            float cos0 = cosf(theta0), sin0 = sinf(theta0);
            float cos1 = cosf(theta1), sin1 = sinf(theta1);
            float cos2 = cosf(theta2), sin2 = sinf(theta2);
            float cos3 = cosf(theta3), sin3 = sinf(theta3);
            
            float4 y1_vec, y2_vec;
            y1_vec.x = x1_vec.x * cos0 - x2_vec.x * sin0;
            y2_vec.x = x1_vec.x * sin0 + x2_vec.x * cos0;

            y1_vec.y = x1_vec.y * cos1 - x2_vec.y * sin1;
            y2_vec.y = x1_vec.y * sin1 + x2_vec.y * cos1;
            
            y1_vec.z = x1_vec.z * cos2 - x2_vec.z * sin2;
            y2_vec.z = x1_vec.z * sin2 + x2_vec.z * cos2;
            
            y1_vec.w = x1_vec.w * cos3 - x2_vec.w * sin3;
            y2_vec.w = x1_vec.w * sin3 + x2_vec.w * cos3;
            
            output[seq_pos * head_dim + pair_start + 0] = y1_vec.x;
            output[seq_pos * head_dim + pair_start + 1] = y1_vec.y;
            output[seq_pos * head_dim + pair_start + 2] = y1_vec.z;
            output[seq_pos * head_dim + pair_start + 3] = y1_vec.w;
            
            output[seq_pos * head_dim + num_pairs + pair_start + 0] = y2_vec.x;
            output[seq_pos * head_dim + num_pairs + pair_start + 1] = y2_vec.y;
            output[seq_pos * head_dim + num_pairs + pair_start + 2] = y2_vec.z;
            output[seq_pos * head_dim + num_pairs + pair_start + 3] = y2_vec.w;
        } else {
            // Handle remaining pairs
            for (int j = 0; j < pairs_per_thread && (pair_start + j) < num_pairs; j++) {
                int current_pair = pair_start + j;
                int dim1 = current_pair;
                int dim2 = current_pair + num_pairs;
                
                float x1 = input[seq_pos * head_dim + dim1];
                float x2 = input[seq_pos * head_dim + dim2];
                
                float exponent = -2.0f * current_pair / (float)head_dim;
                float theta = powf(theta_base, exponent) * seq_pos;
                float cos_theta = cosf(theta);
                float sin_theta = sinf(theta);
                
                float y1 = x1 * cos_theta - x2 * sin_theta;
                float y2 = x1 * sin_theta + x2 * cos_theta;
                
                output[seq_pos * head_dim + dim1] = y1;
                output[seq_pos * head_dim + dim2] = y2;
            }
        }
    }
}

torch::Tensor cuda_rope(
    torch::Tensor input,
    int max_seq_len,
    float theta_base) {
    
    TORCH_CHECK(input.dim() == 2, "input must be 2D tensor (batch_size, head_dim)");
    TORCH_CHECK(input.size(1) % 2 == 0, "head_dim must be even for RoPE");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "input must be float32");
    
    int batch_size = input.size(0);
    int head_dim = input.size(1);
    
    auto options = torch::TensorOptions().dtype(input.dtype()).device(input.device());
    torch::Tensor output = torch::empty({batch_size, head_dim}, options);
    
    dim3 grid(batch_size);
    dim3 block(THREADS);
    
    if (head_dim % 8 == 0 && (head_dim / 2) % 4 == 0) {
        rope_kernel_vec<<<grid, block>>>(
            input.data_ptr<float>(),
            output.data_ptr<float>(),
            batch_size,
            head_dim,
            max_seq_len,
            theta_base
        );
    } else {
        rope_kernel<<<grid, block>>>(
            input.data_ptr<float>(),
            output.data_ptr<float>(),
            batch_size,
            head_dim,
            max_seq_len,
            theta_base
        );
    }
    
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("cuda_rope", &cuda_rope, "rope cuda kernel");
}
