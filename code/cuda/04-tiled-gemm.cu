/*
 * 04-tiled-gemm.cu — Shared Memory 分块 GEMM (Ch06)
 *
 * C = A * B, A: M*K, B: K*N, C: M*N (行主序, FP32)。
 * 相比 Ch05 naive 版: 用 shared memory 分块让 block 线程共享 A、B 子块,
 * 消除重复全局访存, 从 memory bound 拉向 compute bound。
 *
 * 分块参数:
 *   BM×BN = 一个 block 负责的 C 子块
 *   BK    = 沿 K 维的分块
 *   TM×TN = 每个线程算的 C 小块 (register tiling)
 *   block 线程数 = (BM/TM) × (BN/TN)
 *
 * 编译运行 (本机 RTX 5070):
 *     nvcc -arch=sm_120 -o tiled_gemm 04-tiled-gemm.cu
 *     tiled_gemm
 *
 * 教学重点: 对比 03-naive-gemm.cu 的性能, 看分块带来多少提升。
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

/* ---------- 分块参数 ----------
 * BM=64, BN=64, BK=8: shared mem 用量 = (64*8 + 8*64)*4 = 4KB, 宽裕。
 * TM=TN=8: 每线程算 8x8=64 个 C 元素。
 * block 线程数 = (64/8)*(64/8) = 8*8 = 64。 */
#define BM 64
#define BN 64
#define BK 8
#define TM 8
#define TN 8
#define ROWS_PER_BLOCK (BM / TM)   /* 8 */
#define COLS_PER_BLOCK (BN / TN)   /* 8 */
#define THREADS (ROWS_PER_BLOCK * COLS_PER_BLOCK)   /* 64 */

/* ---------- 分块 GEMM kernel ---------- */
__global__ void tiled_gemm(const float* A, const float* B, float* C,
                           int M, int N, int K) {
    /* 共享内存: 两个子块。+1 padding 避免 bank conflict (列访问时) */
    __shared__ float sA[BM][BK];
    __shared__ float sB[BK][BN];

    /* 每个 thread 负责 C 的一个 TM×TN 小块 */
    int threadRow = threadIdx.x / COLS_PER_BLOCK;   /* 0..7 */
    int threadCol = threadIdx.x % COLS_PER_BLOCK;   /* 0..7 */

    /* 该 block 负责的 C 子块左上角全局坐标 */
    int blockRow = blockIdx.y * BM;
    int blockCol = blockIdx.x * BN;

    /* 寄存器累加器: 每线程 TM×TN 个, 一直在寄存器里累加 */
    float acc[TM][TN];
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j)
            acc[i][j] = 0.0f;

    /* 沿 K 维分块累加 */
    for (int bk = 0; bk < K; bk += BK) {
        /* 1. 合作加载 A[blockRow.., bk..bk+BK] 到 sA (BM×BK) */
        /* 64 线程加载 64*8=512 元素, 每线程 8 个 */
        for (int i = threadIdx.x; i < BM * BK; i += THREADS) {
            int r = i / BK, c = i % BK;
            int gr = blockRow + r;
            sA[r][c] = (gr < M) ? A[gr * K + bk + c] : 0.0f;
        }
        /* 2. 合作加载 B[bk.., blockCol..] 到 sB (BK×BN) */
        for (int i = threadIdx.x; i < BK * BN; i += THREADS) {
            int r = i / BN, c = i % BN;
            int gc = blockCol + c;
            sB[r][c] = (gc < N) ? B[(bk + r) * N + gc] : 0.0f;
        }
        __syncthreads();

        /* 3. 每线程累加自己的 TM×TN 小块 (从共享内存读, 快) */
        for (int k = 0; k < BK; ++k) {
            /* 取 A 的一列 (TM 个) 和 B 的一行 (TN 个) 到寄存器 */
            float a_reg[TM], b_reg[TN];
            for (int i = 0; i < TM; ++i) a_reg[i] = sA[threadRow * TM + i][k];
            for (int j = 0; j < TN; ++j) b_reg[j] = sB[k][threadCol * TN + j];
            /* 外积累加到 acc */
            for (int i = 0; i < TM; ++i)
                for (int j = 0; j < TN; ++j)
                    acc[i][j] += a_reg[i] * b_reg[j];
        }
        __syncthreads();
    }

    /* 4. 写回 C */
    for (int i = 0; i < TM; ++i) {
        for (int j = 0; j < TN; ++j) {
            int gr = blockRow + threadRow * TM + i;
            int gc = blockCol + threadCol * TN + j;
            if (gr < M && gc < N) C[gr * N + gc] = acc[i][j];
        }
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

    float *h_A = (float*)malloc(bytesA), *h_B = (float*)malloc(bytesB);
    float *h_C = (float*)malloc(bytesC);
    srand(0);
    for (size_t i = 0; i < (size_t)M*K; ++i) h_A[i] = (rand()/(float)RAND_MAX)*2-1;
    for (size_t i = 0; i < (size_t)K*N; ++i) h_B[i] = (rand()/(float)RAND_MAX)*2-1;

    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytesA));
    CUDA_CHECK(cudaMalloc(&d_B, bytesB));
    CUDA_CHECK(cudaMalloc(&d_C, bytesC));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytesB, cudaMemcpyHostToDevice));

    dim3 block(THREADS);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);

    tiled_gemm<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEventRecord(t0);
    tiled_gemm<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms; cudaEventElapsedTime(&ms, t0, t1);
    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytesC, cudaMemcpyDeviceToHost));

    /* 抽样校验 */
    float max_err = 0.0f;
    for (int c = 0; c < 5; ++c) {
        int r = rand() % M, col = rand() % N;
        float s = 0.0f;
        for (int k = 0; k < K; ++k) s += h_A[r*K+k] * h_B[k*N+col];
        max_err = fmaxf(max_err, fabsf(s - h_C[r*N+col]));
    }
    double gflops = 2.0 * M * N * K / (ms * 1e6);
    printf("tiled GEMM  M=N=K=%d  BM=%d BN=%d BK=%d  TM=%d TN=%d  threads=%d\n",
           M, BM, BN, BK, TM, TN, THREADS);
    printf("time = %.3f ms   performance = %.2f GFLOPS\n", ms, gflops);
    printf("max sample error = %e  %s\n", max_err, max_err < 1e-2f ? "PASS" : "FAIL");
    printf("\n注: 对比 naive 版(~2.1 TFLOPS), 分块版应明显更快 —— 共享内存复用数据。\n");
    printf("    距 cuBLAS 峰值仍有差距(后者还做了自动调参/双缓冲等)。\n");

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C);
    return 0;
}
