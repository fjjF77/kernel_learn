#include <cuda_runtime.h>
#include <torch/extension.h>

const int BM = 128;
const int BN = 128;
const int BK = 8;
const int TM = 8;
const int TN = 8;

#define FLOAT4(x) (reinterpret_cast<float4 *>(&(x))[0])

// A: (m, k), B: (k, n), C: (m, n)
// grid<<<(m+BM-1)/BM, (n+BN-1)/BN>>>, block<<<(BN/TN), (BM/TM)>>>
__global__ void gemm_kernel(float* A, float* B, float* C, int m, int n, int k){
    // 计算当前block在全局矩阵中的位置
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // 每个线程负责计算C矩阵中8x8的小块
    int row = by * BM + ty * TM;
    int col = bx * BN + tx * TN;

    // 分块矩阵相乘: 将K维度切分成BK大小的块
    // 加载到共享内存中
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];

    // 每个线程使用寄存器累积8x8的结果
    float accum[TM][TN] = {0};

    // 沿着K维度进行分块迭代
    int num_k_tiles = (k + BK - 1) / BK;
    for (int k_tile = 0; k_tile < num_k_tiles; k_tile++){
        // 加载A矩阵块到共享内存
        // 使用向量化访存: 每个线程加载4个float
        #pragma unroll
        for (int i = 0; i < TM; i++){
            int a_row = ty * TM + i;
            int a_col = tx * 4;
            int global_a_row = by * BM + a_row;
            int global_a_col = k_tile * BK + a_col;

            if (global_a_row < m && global_a_col + 3 < k){
                float4 a_vec = FLOAT4(A[global_a_row * k + global_a_col]);
                As[a_row * BK + a_col + 0] = a_vec.x;
                As[a_row * BK + a_col + 1] = a_vec.y;
                As[a_row * BK + a_col + 2] = a_vec.z;
                As[a_row * BK + a_col + 3] = a_vec.w;
            }
            else if (global_a_row < m){
                // 处理边界情况
                for (int j = 0; j < 4; j++){
                    if (global_a_col + j < k){
                        As[a_row * BK + a_col + j] = A[global_a_row * k + global_a_col + j];
                    }
                    else{
                        As[a_row * BK + a_col + j] = 0.0f;
                    }
                }
            }
        }

        // 加载B矩阵块到共享内存
        #pragma unroll
        for (int i = 0; i < TN; i++){
            int b_row = ty * 4;
            int b_col = tx * TN + i;
            int global_b_row = k_tile * BK + b_row;
            int global_b_col = bx * BN + b_col;

            if (global_b_row + 3 < k && global_b_col < n){
                float4 b_vec = FLOAT4(B[global_b_row * n + global_b_col]);
                Bs[(b_row + 0) * BN + b_col] = b_vec.x;
                Bs[(b_row + 1) * BN + b_col] = b_vec.y;
                Bs[(b_row + 2) * BN + b_col] = b_vec.z;
                Bs[(b_row + 3) * BN + b_col] = b_vec.w;
            }
            else if (global_b_col < n){
                // 处理边界情况
                for (int j = 0; j < 4; j++){
                    if (global_b_row + j < k){
                        Bs[(b_row + j) * BN + b_col] = B[(global_b_row + j) * n + global_b_col];
                    }
                    else{
                        Bs[(b_row + j) * BN + b_col] = 0.0f;
                    }
                }
            }
        }

        __syncthreads();

        // 计算: 从共享内存读取并累加
        for (int k_inner = 0; k_inner < BK; k_inner++){
            // 从共享内存加载到寄存器
            float a_vec[TM];
            float b_vec[TN];

            #pragma unroll
            for (int i = 0; i < TM; i++){
                a_vec[i] = As[(ty * TM + i) * BK + k_inner];
            }

            #pragma unroll
            for (int j = 0; j < TN; j++){
                b_vec[j] = Bs[k_inner * BN + (tx * TN + j)];
            }

            // 矩阵乘法累加
            #pragma unroll
            for (int i = 0; i < TM; i++){
                #pragma unroll
                for (int j = 0; j < TN; j++){
                    accum[i][j] += a_vec[i] * b_vec[j];
                }
            }
        }

        __syncthreads();
    }

    // 将结果写回全局内存
    #pragma unroll
    for (int i = 0; i < TM; i++){
        #pragma unroll
        for (int j = 0; j < TN; j++){
            int c_row = row + i;
            int c_col = col + j;
            if (c_row < m && c_col < n){
                C[c_row * n + c_col] = accum[i][j];
            }
        }
    }
}

torch::Tensor cuda_gemm(torch::Tensor A, torch::Tensor B){
    TORCH_CHECK(A.dim() == 2, "A must be 2D tensor");
    TORCH_CHECK(B.dim() == 2, "B must be 2D tensor");
    TORCH_CHECK(A.size(1) == B.size(0), "A's second dim must equal B's first dim");

    int m = A.size(0);
    int k = A.size(1);
    int n = B.size(1);

    auto options = torch::TensorOptions().dtype(A.dtype()).device(A.device());
    torch::Tensor C = torch::empty({m, n}, options);

    dim3 grid((m + BM - 1) / BM, (n + BN - 1) / BN);
    dim3 block(BN / TN, BM / TM);

    gemm_kernel<<<grid, block>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), m, n, k);

    return C;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
    m.def("cuda_gemm", &cuda_gemm, "gemm cuda kernel");
}
