/*
 * 03-naive-gemm.cu — naive GEMM (Ch05): 每个线程算 C 的一个元素
 *
 * C = A * B, A: M*K, B: K*N, C: M*N (行主序)。
 * 这是 GPU 上 GEMM 的"第 0 级", 揭示全局内存带宽瓶颈, 为 Ch06 分块优化铺垫。
 *
 * 编译运行 (本机 RTX 5070):
 *     nvcc -arch=sm_120 -o naive_gemm 03-naive-gemm.cu
 *     naive_gemm
 *
 * 教学重点: naive 版每线程独立读 A 的整行 + B 的整列, 相邻线程重复搬运,
 * 是 memory bound。Ch06 用 shared memory 分块让线程复用数据。
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#ifdef _WIN32
#include <windows.h>   /* SetConsoleOutputCP */
#endif

#define CUDA_CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){ \
    fprintf(stderr,"CUDA err %d: %s\n",__LINE__,cudaGetErrorString(e)); exit(1);} } while(0)

/* ---------- naive GEMM kernel ----------
 * 每个 thread 负责 C[row][col] 一个元素。
 * grid/block 用二维: block (16,16) = 256 线程。
 */
__global__ void naive_gemm(const float* A, const float* B, float* C,
                           int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float sum = 0.0f;
        /* ★ 每次都从全局内存读 A[row*K+k] 和 B[k*N+col], 无复用 */
        for (int k = 0; k < K; ++k)
            sum += A[row * K + k] * B[k * N + col];
        C[row * N + col] = sum;
    }
}

int main() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);   /* 让 printf 输出 UTF-8, 匹配 PowerShell 默认编码 */
#endif

    const int M = 1024, N = 1024, K = 1024;
    const size_t bytesA = (size_t)M * K * sizeof(float);
    const size_t bytesB = (size_t)K * N * sizeof(float);
    const size_t bytesC = (size_t)M * N * sizeof(float);

    float *h_A = (float*)malloc(bytesA);
    float *h_B = (float*)malloc(bytesB);
    float *h_C = (float*)malloc(bytesC);
    srand(0);
    for (size_t i = 0; i < (size_t)M * K; ++i) h_A[i] = (rand() / (float)RAND_MAX) * 2 - 1;
    for (size_t i = 0; i < (size_t)K * N; ++i) h_B[i] = (rand() / (float)RAND_MAX) * 2 - 1;

    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytesA));
    CUDA_CHECK(cudaMalloc(&d_B, bytesB));
    CUDA_CHECK(cudaMalloc(&d_C, bytesC));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytesB, cudaMemcpyHostToDevice));

    /* grid/block 配置: 16x16 block */
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);

    /* 计时 */
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);

    /* warmup + 计时 */
    naive_gemm<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEventRecord(t0);
    naive_gemm<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms; cudaEventElapsedTime(&ms, t0, t1);

    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytesC, cudaMemcpyDeviceToHost));

    /* 正确性: 抽样校验几个元素 vs CPU */
    float max_err = 0.0f;
    for (int c = 0; c < 5; ++c) {
        int r = rand() % M, col = rand() % N;
        float s = 0.0f;
        for (int k = 0; k < K; ++k) s += h_A[r * K + k] * h_B[k * N + col];
        max_err = fmaxf(max_err, fabsf(s - h_C[r * N + col]));
    }

    double gflops = 2.0 * M * N * K / (ms * 1e6);
    printf("naive GEMM  M=N=K=%d  block(16x16)  grid(%d,%d)\n", M, grid.x, grid.y);
    printf("time = %.3f ms   performance = %.2f GFLOPS\n", ms, gflops);
    printf("max sample error = %e  %s\n", max_err, max_err < 1e-3f ? "PASS" : "FAIL");
    printf("\n注: RTX 5070 FP32 峰值约几十 TFLOPS, naive 版远低于此 —— memory bound。\n");
    printf("    瓶颈: 每线程独立读 A 行 + B 列, 无复用。Ch06 用 shared mem 分块解决。\n");

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C);
    return 0;
}
