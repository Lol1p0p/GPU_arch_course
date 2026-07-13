/*
 * 05-tensor-core-gemm.cu — Tensor Core GEMM via wmma (Ch06)
 *
 * C = A * B, A: M*K, B: K*N, C: M*N。用 nvcuda::wmma 调用 Tensor Core,
 * FP16 输入、FP32 累加。每个 warp 负责 C 的一个 16×16 子块。
 *
 * 这是 GPU 上"硬件矩阵乘累加"单元的使用示例 —— 也是 Ch08 脉动阵列的 GPU 对应物。
 *
 * 编译运行 (本机 RTX 5070, sm_120):
 *     nvcc -arch=sm_120 -o tc_gemm 05-tensor-core-gemm.cu
 *     tc_gemm
 *
 * 教学重点: 对比 04-tiled-gemm.cu(FP32), Tensor Core 版(FP16)应快数倍。
 *           注意 FP16 精度较低, 误差容忍放宽到 1e-1。
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_fp16.h>
#include <mma.h>
#include <cuda_runtime.h>
#ifdef _WIN32
#include <windows.h>   /* SetConsoleOutputCP */
#endif

#define CUDA_CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){ \
    fprintf(stderr,"CUDA err %d: %s\n",__LINE__,cudaGetErrorString(e)); exit(1);} } while(0)

using namespace nvcuda;

/* wmma fragment 尺寸: 16×16×16 (M×N×K) */
#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

/* ---------- Tensor Core GEMM kernel ----------
 * 每个 warp 算 C 的一个 16×16 子块。沿 K 维累加多个 16×16×16 乘法。
 * 一个 block 含若干 warp (这里 4 个), 覆盖 32×32 的 C 区域。 */
__global__ void tensor_core_gemm(const __half* A, const __half* B, float* C,
                                 int M, int N, int K) {
    /* block = 4 warps, 排成 2×2, 每个 warp 管 C 的 16×16 -> block 管 32×32 */
    int linearWarp = threadIdx.x / 32;
    int warpRowIdx = linearWarp / 2;      /* 2 列 warp */
    int warpColIdx = linearWarp % 2;

    int C_row = blockIdx.y * 32 + warpRowIdx * 16;
    int C_col = blockIdx.x * 32 + warpColIdx * 16;

    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    /* 沿 K 维累加 */
    for (int k = 0; k < K; k += WMMA_K) {
        wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> b_frag;

        /* 载入 A 的 16×16 子块 (C_row 行, k 列起) 和 B 的 16×16 子块 (k 行, C_col 列起) */
        if (C_row < M && k < K)
            wmma::load_matrix_sync(a_frag, A + C_row * K + k, K);
        if (k < K && C_col < N)
            wmma::load_matrix_sync(b_frag, B + k * N + C_col, N);

        /* C = A * B + C  —— Tensor Core 硬件矩阵乘累加 */
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    /* 写回 C (FP32) */
    if (C_row < M && C_col < N)
        wmma::store_matrix_sync(C + C_row * N + C_col, c_frag, N, wmma::mem_row_major);
}

int main() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);   /* 让 printf 输出 UTF-8, 匹配 PowerShell 默认编码 */
#endif

    /* 尺寸取 16 的倍数, 满足 Tensor Core 对齐要求 */
    const int M = 1024, N = 1024, K = 1024;
    const size_t bytesA = (size_t)M * K * sizeof(__half);
    const size_t bytesB = (size_t)K * N * sizeof(__half);
    const size_t bytesC = (size_t)M * N * sizeof(float);

    /* 主机端用 FP32 生成, 再转 FP16 */
    float *h_Af = (float*)malloc((size_t)M*K*sizeof(float));
    float *h_Bf = (float*)malloc((size_t)K*N*sizeof(float));
    __half *h_A = (__half*)malloc(bytesA);
    __half *h_B = (__half*)malloc(bytesB);
    float *h_C = (float*)malloc(bytesC);
    srand(0);
    for (size_t i = 0; i < (size_t)M*K; ++i) h_Af[i] = (rand()/(float)RAND_MAX)*2-1;
    for (size_t i = 0; i < (size_t)K*N; ++i) h_Bf[i] = (rand()/(float)RAND_MAX)*2-1;
    for (size_t i = 0; i < (size_t)M*K; ++i) h_A[i] = __float2half(h_Af[i]);
    for (size_t i = 0; i < (size_t)K*N; ++i) h_B[i] = __float2half(h_Bf[i]);

    __half *d_A, *d_B; float *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytesA));
    CUDA_CHECK(cudaMalloc(&d_B, bytesB));
    CUDA_CHECK(cudaMalloc(&d_C, bytesC));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytesB, cudaMemcpyHostToDevice));

    /* block = 4 warps = 128 线程, 排 2×2, 每 block 管 32×32 */
    dim3 block(128);
    dim3 grid(N / 32, M / 32);

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);

    tensor_core_gemm<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEventRecord(t0);
    tensor_core_gemm<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms; cudaEventElapsedTime(&ms, t0, t1);
    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytesC, cudaMemcpyDeviceToHost));

    /* 抽样校验 (FP16 精度低, 放宽到 1e-1) */
    float max_err = 0.0f, max_val = 0.0f;
    for (int c = 0; c < 10; ++c) {
        int r = rand() % M, col = rand() % N;
        float s = 0.0f;
        for (int k = 0; k < K; ++k) s += h_Af[r*K+k] * h_Bf[k*N+col];
        max_err = fmaxf(max_err, fabsf(s - h_C[r*N+col]));
        max_val = fmaxf(max_val, fabsf(s));
    }
    double gflops = 2.0 * M * N * K / (ms * 1e6);
    printf("Tensor Core GEMM  M=N=K=%d  (FP16 in, FP32 acc)  block=128\n", M);
    printf("time = %.3f ms   performance = %.2f GFLOPS\n", ms, gflops);
    printf("max sample error = %e (rel %.2e)  %s\n", max_err, max_err/max_val,
           (max_err/max_val) < 0.1f ? "PASS" : "FAIL");
    printf("\n注: 对比 FP32 tiled 版, Tensor Core 版应快数倍 —— 硬件矩阵乘单元。\n");
    printf("    FP16 精度较低故误差放宽; 训练中用 loss scaling 保精度(Ch10)。\n");

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_Af); free(h_Bf); free(h_A); free(h_B); free(h_C);
    return 0;
}
