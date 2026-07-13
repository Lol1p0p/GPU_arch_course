/*
 * 07-tensor-core-int8.cu — INT8 Tensor Core GEMM via wmma (Ch13)
 *
 * C = A * B, A: M*K, B: K*N, C: M*N。用 nvcuda::wmma 的 INT8 fragment 调用
 * Tensor Core, INT8 输入、INT32 累加。
 *
 * 教学定位: 对照 05-tensor-core-gemm.cu(FP16, Volta 风格), 本文件演示
 *           Turing(2018) 引入的 INT8 Tensor Core —— 精度演进路线的第二站。
 *           同样 1024³, INT8 元素 1 字节(FP16 是 2 字节), 同带宽搬 2× 数据,
 *           且 INT8 乘法器面积约为 FP16 的 1/4 → 吞吐显著高于 FP16。
 *           详见 docs/13-tensor-core.md §3 (Turing) 与 §7 (五代对比表)。
 *
 * 注意: INT8 是整数, 需先把 FP32 数据量化到 [-127,127] 再算, 算完反量化。
 *       本文件用对称量化 (scale = max|x|/127), 与 Ch10 quantization 一致。
 *       累加结果在 INT32, 范围易溢出 → 实际产品用更细的 per-channel/block 量化。
 *
 * 编译运行 (本机 RTX 5070, sm_120):
 *     nvcc -arch=sm_120 -o tc_int8 07-tensor-core-int8.cu
 *     tc_int8
 *
 * 对照命令:
 *     nvcc -arch=sm_120 -o tc_gemm 05-tensor-core-gemm.cu && tc_gemm   # FP16 基线
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#include <mma.h>
#ifdef _WIN32
#include <windows.h>   /* SetConsoleOutputCP */
#endif

#define CUDA_CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){ \
    fprintf(stderr,"CUDA err %d: %s\n",__LINE__,cudaGetErrorString(e)); exit(1);} } while(0)

using namespace nvcuda;

/* INT8 wmma fragment 尺寸: 16×16×16 (M×N×K)
 * 注意 INT8 的 matrix_a/matrix_b 用 signed char (int8_t), 累加器用 int32_t */
#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

/* ---------- INT8 Tensor Core GEMM kernel ----------
 * 结构与 05-tensor-core-gemm.cu 完全对应, 仅精度不同:
 *   - A, B: int8_t (量化后的输入)
 *   - C   : int32_t (累加结果, 之后在 host 端反量化回 FP32)
 * 每个 warp 算 C 的一个 16×16 子块, 沿 K 维累加。 */
__global__ void tensor_core_gemm_int8(const int8_t* A, const int8_t* B, int32_t* C,
                                      int M, int N, int K) {
    int linearWarp = threadIdx.x / 32;
    int warpRowIdx = linearWarp / 2;      /* 2 列 warp */
    int warpColIdx = linearWarp % 2;

    int C_row = blockIdx.y * 32 + warpRowIdx * 16;
    int C_col = blockIdx.x * 32 + warpColIdx * 16;

    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, int32_t> c_frag;
    wmma::fill_fragment(c_frag, 0);

    for (int k = 0; k < K; k += WMMA_K) {
        /* INT8 fragment: 输入矩阵用 int8_t (col_major/row_major 二选一) */
        wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, int8_t, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, int8_t, wmma::col_major> b_frag;

        if (C_row < M && k < K)
            wmma::load_matrix_sync(a_frag, A + C_row * K + k, K);
        if (k < K && C_col < N)
            wmma::load_matrix_sync(b_frag, B + k + C_col * K, K);   /* B 转置存为 col_major */

        /* C = A * B + C —— INT8 Tensor Core 硬件矩阵乘累加 (Turing+) */
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    if (C_row < M && C_col < N)
        wmma::store_matrix_sync(C + C_row * N + C_col, c_frag, N, wmma::mem_row_major);
}

int main() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);   /* 让 printf 输出 UTF-8, 匹配 PowerShell 默认编码 */
#endif

    const int M = 1024, N = 1024, K = 1024;

    /* 1. host 端生成 FP32 数据 */
    float *h_Af = (float*)malloc((size_t)M*K*sizeof(float));
    float *h_Bf = (float*)malloc((size_t)K*N*sizeof(float));
    srand(0);
    for (size_t i = 0; i < (size_t)M*K; ++i) h_Af[i] = (rand()/(float)RAND_MAX)*2-1;
    for (size_t i = 0; i < (size_t)K*N; ++i) h_Bf[i] = (rand()/(float)RAND_MAX)*2-1;

    /* 2. 对称量化到 INT8 (Ch10): q = round(x / scale), scale = max|x|/127
     *    B 转置存储 (col_major) 以匹配 wmma fragment 布局 */
    float maxA = 0.0f, maxB = 0.0f;
    for (size_t i = 0; i < (size_t)M*K; ++i) maxA = fmaxf(maxA, fabsf(h_Af[i]));
    for (size_t i = 0; i < (size_t)K*N; ++i) maxB = fmaxf(maxB, fabsf(h_Bf[i]));
    float scaleA = maxA / 127.0f, scaleB = maxB / 127.0f;
    float scaleC = scaleA * scaleB;   /* 反量化: C_fp32 ≈ C_int32 * scaleA * scaleB */

    int8_t *h_A = (int8_t*)malloc((size_t)M*K);
    int8_t *h_B = (int8_t*)malloc((size_t)K*N);   /* 逻辑上 B[k][j], 物理存为转置 B_T[j][k] */
    for (size_t i = 0; i < (size_t)M*K; ++i) {
        int q = (int)lroundf(h_Af[i] / scaleA);
        h_A[i] = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
    }
    for (int k = 0; k < K; ++k)
        for (int j = 0; j < N; ++j) {
            int q = (int)lroundf(h_Bf[k*N+j] / scaleB);
            h_B[(size_t)j*K + k] = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));  /* 转置 */
        }

    /* 3. 上传 device */
    int8_t *d_A, *d_B; int32_t *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, (size_t)M*K));
    CUDA_CHECK(cudaMalloc(&d_B, (size_t)K*N));
    CUDA_CHECK(cudaMalloc(&d_C, (size_t)M*N*sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, (size_t)M*K, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, (size_t)K*N, cudaMemcpyHostToDevice));

    /* 4. kernel 配置: block = 4 warps = 128 线程, 排 2×2, 每 block 管 32×32 */
    dim3 block(128);
    dim3 grid(N / 32, M / 32);

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);

    tensor_core_gemm_int8<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEventRecord(t0);
    tensor_core_gemm_int8<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms; cudaEventElapsedTime(&ms, t0, t1);

    /* 5. 反量化 + 抽样校验 (INT8 精度低, 容忍较大相对误差 ~0.1) */
    int32_t *h_Ci = (int32_t*)malloc((size_t)M*N*sizeof(int32_t));
    CUDA_CHECK(cudaMemcpy(h_Ci, d_C, (size_t)M*N*sizeof(int32_t), cudaMemcpyDeviceToHost));

    float max_err = 0.0f, max_val = 0.0f;
    for (int c = 0; c < 10; ++c) {
        int r = rand() % M, col = rand() % N;
        float s_fp = 0.0f;
        for (int k = 0; k < K; ++k) s_fp += h_Af[r*K+k] * h_Bf[k*N+col];
        float s_q  = h_Ci[r*N+col] * scaleC;   /* 反量化 */
        max_err = fmaxf(max_err, fabsf(s_fp - s_q));
        max_val = fmaxf(max_val, fabsf(s_fp));
    }

    double gflops = 2.0 * M * N * K / (ms * 1e6);
    printf("INT8 Tensor Core GEMM  M=N=K=%d  (INT8 in, INT32 acc)  block=128\n", M);
    printf("time = %.3f ms   performance = %.2f GFLOPS\n", ms, gflops);
    printf("scaleA=%.4f  scaleB=%.4f  (反量化 scaleC=scaleA*scaleB)\n", scaleA, scaleB);
    printf("max sample error = %e (rel %.2e)  %s\n", max_err, max_err/max_val,
           (max_err/max_val) < 0.15f ? "PASS" : "CHECK");
    printf("\n注: 对照 05-tensor-core-gemm.cu (FP16):\n");
    printf("    - INT8 元素 1 字节 vs FP16 2 字节 → 同带宽搬 2x 数据\n");
    printf("    - INT8 乘法器面积 ~FP16 的 1/4 → 同面积塞更多 → 更高峰值\n");
    printf("    - 代价: 需量化/反量化, 精度损失(此处对称量化误差较大, 产品用 per-channel)\n");
    printf("    精度演进: Volta FP16 → Turing INT8 → Ampere TF32/2:4稀疏 → Hopper FP8 → Blackwell FP4\n");
    printf("    详见 docs/13-tensor-core.md §3 (Turing) 与 §7 (五代对比表)。\n");

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_Af); free(h_Bf); free(h_A); free(h_B); free(h_Ci);
    return 0;
}
