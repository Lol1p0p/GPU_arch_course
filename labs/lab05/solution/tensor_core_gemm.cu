/*
 * Lab05 参考答案 (2/2): Tensor Core GEMM (FP16 输入, FP32 累加) —— Ch06
 *
 * 这是 lab05/starter.cu 里 tensor_core_gemm TODO 的完整实现。
 * 用 nvcuda::wmma 调用 Tensor Core, 每个 warp 算 C 的一个 16x16 子块。
 *
 * 编译运行 (本机 RTX 5070, sm_120):
 *     nvcc -arch=sm_120 -o tc_gemm solution/tensor_core_gemm.cu
 *     tc_gemm
 *
 * 注: FP16 输入精度较低, 误差放宽到 0.1 (相对)。详见 Ch06 §6 与 Ch13。
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_fp16.h>
#include <mma.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){ \
    fprintf(stderr,"CUDA err %d: %s\n",__LINE__,cudaGetErrorString(e)); exit(1);} } while(0)

using namespace nvcuda;

#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

// ============ Tensor Core GEMM kernel ============
// 每个 warp 算 C 的一个 16x16 子块。沿 K 维累加多个 16x16x16 乘法。
// 一个 block 含 4 个 warp (128 线程), 排 2x2, 覆盖 32x32 的 C 区域。
__global__ void tensor_core_gemm(const __half* A, const __half* B, float* C,
                                 int M, int N, int K) {
    int linearWarp = threadIdx.x / 32;
    int warpRowIdx = linearWarp / 2;      // 2 列 warp
    int warpColIdx = linearWarp % 2;

    int C_row = blockIdx.y * 32 + warpRowIdx * 16;
    int C_col = blockIdx.x * 32 + warpColIdx * 16;

    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    // 沿 K 维累加
    for (int k = 0; k < K; k += WMMA_K) {
        wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> b_frag;

        if (C_row < M && k < K)
            wmma::load_matrix_sync(a_frag, A + C_row * K + k, K);
        if (k < K && C_col < N)
            wmma::load_matrix_sync(b_frag, B + k * N + C_col, N);

        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);   // C = A*B + C
    }

    if (C_row < M && C_col < N)
        wmma::store_matrix_sync(C + C_row * N + C_col, c_frag, N, wmma::mem_row_major);
}

int main() {
    const int M = 1024, N = 1024, K = 1024;
    const size_t bytesA = (size_t)M*K*sizeof(__half);
    const size_t bytesB = (size_t)K*N*sizeof(__half);
    const size_t bytesC = (size_t)M*N*sizeof(float);

    float *h_Af = (float*)malloc((size_t)M*K*sizeof(float));
    float *h_Bf = (float*)malloc((size_t)K*N*sizeof(float));
    __half *h_A = (__half*)malloc(bytesA);
    __half *h_B = (__half*)malloc(bytesB);
    srand(0);
    for (size_t i = 0; i < (size_t)M*K; ++i) { h_Af[i] = (rand()/(float)RAND_MAX)*2-1; h_A[i] = __float2half(h_Af[i]); }
    for (size_t i = 0; i < (size_t)K*N; ++i) { h_Bf[i] = (rand()/(float)RAND_MAX)*2-1; h_B[i] = __float2half(h_Bf[i]); }

    __half *d_A, *d_B; float *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytesA));
    CUDA_CHECK(cudaMalloc(&d_B, bytesB));
    CUDA_CHECK(cudaMalloc(&d_C, bytesC));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytesB, cudaMemcpyHostToDevice));

    dim3 block(128);
    dim3 grid(N/32, M/32);

    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    tensor_core_gemm<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEventRecord(t0);
    tensor_core_gemm<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms; cudaEventElapsedTime(&ms, t0, t1);

    // 抽样校验 (FP16 精度低, 放宽到相对 0.1)
    float* h_C = (float*)malloc(bytesC);
    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytesC, cudaMemcpyDeviceToHost));
    float max_err = 0.0f, max_val = 0.0f;
    for (int c = 0; c < 10; ++c) {
        int r = rand()%M, col = rand()%N; float s = 0.0f;
        for (int k = 0; k < K; ++k) s += h_Af[r*K+k]*h_Bf[k*N+col];
        max_err = fmaxf(max_err, fabsf(s - h_C[r*N+col]));
        max_val = fmaxf(max_val, fabsf(s));
    }
    double gflops = 2.0*M*N*K/(ms*1e6);
    printf("Lab05 (solution 2/2)  tensor_core_gemm  M=N=K=%d  (FP16 in, FP32 acc)\n\n", M);
    printf("GFLOPS = %.2f   rel_err = %.2e   %s\n", gflops, max_err/fmaxf(max_val,1e-6f),
           (max_err/max_val) < 0.1f ? "PASS ✅" : "FAIL ❌");
    printf("\n💡 TC 版应远快于 tiled 版 —— 硬件矩阵乘单元, 一条指令算 16x16x16。\n");
    printf("   详见 Ch06 §6 (wmma) 与 Ch13 (TC 五代演进)。\n");

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_Af); free(h_Bf); free(h_A); free(h_B); free(h_C);
    return 0;
}
