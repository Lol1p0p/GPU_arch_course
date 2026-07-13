/*
 * 01-vector-add.cu — 第一个 CUDA kernel: 向量加法 (Ch05)
 *
 * 演示 CUDA 编程全流程: 内存分配、数据搬运、kernel launch、错误检查。
 * C[i] = A[i] + B[i], 每个线程算一个元素。
 *
 * 编译运行 (本机 RTX 5070 + CUDA 13.1):
 *     nvcc -arch=sm_120 -o vecadd 01-vector-add.cu
 *     vecadd
 *
 * 无 GPU: 当阅读材料。
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

/* ---------- 错误检查宏 ---------- */
#define CUDA_CHECK(call) do {                                  \
    cudaError_t e = (call);                                    \
    if (e != cudaSuccess) {                                    \
        fprintf(stderr, "CUDA error %s:%d: %s\n",              \
                __FILE__, __LINE__, cudaGetErrorString(e));    \
        exit(1);                                               \
    }                                                          \
} while (0)

/* ---------- kernel: 每个线程算一个 C[i] ---------- */
__global__ void vec_add(const float* A, const float* B, float* C, int N) {
    /* 全局线程索引 = 块索引 * 块大小 + 块内线程索引 */
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N)                       /* 越界保护: 最后一个 block 可能不满 */
        C[i] = A[i] + B[i];
}

int main() {
    const int N = 1 << 20;           /* 1M 个元素 */
    const size_t bytes = N * sizeof(float);

    /* --- 1. 主机端分配并初始化 --- */
    float *h_A = (float*)malloc(bytes);
    float *h_B = (float*)malloc(bytes);
    float *h_C = (float*)malloc(bytes);
    for (int i = 0; i < N; ++i) {
        h_A[i] = rand() / (float)RAND_MAX;
        h_B[i] = rand() / (float)RAND_MAX;
    }

    /* --- 2. 设备端分配 --- */
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));

    /* --- 3. 拷贝数据: H2D (host to device) --- */
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    /* --- 4. 配置 grid/block 并 launch kernel --- */
    int threads = 256;                              /* 每 block 256 线程 (warp 的倍数) */
    int blocks  = (N + threads - 1) / threads;      /* 向上取整 */
    /* <<<gridDim, blockDim>>> 是 launch 语法 */
    vec_add<<<blocks, threads>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaGetLastError());                 /* 检查 launch 是否成功 */
    CUDA_CHECK(cudaDeviceSynchronize());            /* 等待 kernel 完成 */

    /* --- 5. 拷贝结果: D2H (device to host) --- */
    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost));

    /* --- 6. 正确性校验 --- */
    float max_err = 0.0f;
    for (int i = 0; i < N; ++i)
        max_err = fmaxf(max_err, fabsf(h_C[i] - (h_A[i] + h_B[i])));
    printf("vector-add  N=%d  blocks=%d  threads/block=%d\n", N, blocks, threads);
    printf("max error = %e  %s\n", max_err, max_err < 1e-5f ? "PASS" : "FAIL");

    /* --- 7. 释放 --- */
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C);
    return 0;
}
