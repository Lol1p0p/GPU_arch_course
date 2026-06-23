/*
 * Lab05 参考答案 (1/2): naive + tiled GEMM (FP32) —— Ch06
 *
 * 这是 lab05/starter.cu 里 naive_gemm / tiled_gemm 两个 TODO 的完整实现。
 * 文件名按 lab05/README.md 的 solution 结构命名。
 *
 *   naive_gemm  — 每线程算 C 一个元素, 全局内存反复读 (memory bound 基线)
 *   tiled_gemm  — shared memory 分块 + register tiling, 线程复用 A/B 子块
 *
 * 编译运行 (本机 RTX 5070, sm_120):
 *     nvcc -arch=sm_120 -o tiled_gemm solution/tiled_gemm.cu
 *     tiled_gemm
 *
 * 注: 完整三版对照 (含 Tensor Core) 见 starter.cu / tensor_core_gemm.cu。
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

#define CUDA_CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){ \
    fprintf(stderr,"CUDA err %d: %s\n",__LINE__,cudaGetErrorString(e)); exit(1);} } while(0)

// ============ (a) naive GEMM ============
__global__ void naive_gemm(const float* A, const float* B, float* C,
                           int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k)
            sum += A[row * K + k] * B[k * N + col];
        C[row * N + col] = sum;
    }
}

// ============ (b) tiled GEMM ============
#define BM 64
#define BN 64
#define BK 8
#define TM 8
#define TN 8
#define ROWS_PER_BLOCK (BM / TM)
#define COLS_PER_BLOCK (BN / TN)
#define TILED_THREADS (ROWS_PER_BLOCK * COLS_PER_BLOCK)

__global__ void tiled_gemm(const float* A, const float* B, float* C,
                           int M, int N, int K) {
    __shared__ float sA[BM][BK];
    __shared__ float sB[BK][BN];

    int threadRow = threadIdx.x / COLS_PER_BLOCK;
    int threadCol = threadIdx.x % COLS_PER_BLOCK;
    int blockRow = blockIdx.y * BM;
    int blockCol = blockIdx.x * BN;

    float acc[TM][TN];
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j)
            acc[i][j] = 0.0f;

    for (int bk = 0; bk < K; bk += BK) {
        // 合作加载 A 子块 (BM×BK)
        for (int i = threadIdx.x; i < BM * BK; i += TILED_THREADS) {
            int r = i / BK, c = i % BK;
            int gr = blockRow + r;
            sA[r][c] = (gr < M) ? A[gr * K + bk + c] : 0.0f;
        }
        // 合作加载 B 子块 (BK×BN)
        for (int i = threadIdx.x; i < BK * BN; i += TILED_THREADS) {
            int r = i / BN, c = i % BN;
            int gc = blockCol + c;
            sB[r][c] = (gc < N) ? B[(bk + r) * N + gc] : 0.0f;
        }
        __syncthreads();

        // 每线程累加自己的 TM×TN 小块
        for (int k = 0; k < BK; ++k) {
            float a_reg[TM], b_reg[TN];
            for (int i = 0; i < TM; ++i) a_reg[i] = sA[threadRow * TM + i][k];
            for (int j = 0; j < TN; ++j) b_reg[j] = sB[k][threadCol * TN + j];
            for (int i = 0; i < TM; ++i)
                for (int j = 0; j < TN; ++j)
                    acc[i][j] += a_reg[i] * b_reg[j];
        }
        __syncthreads();
    }

    // 写回 C
    for (int i = 0; i < TM; ++i) {
        for (int j = 0; j < TN; ++j) {
            int gr = blockRow + threadRow * TM + i;
            int gc = blockCol + threadCol * TN + j;
            if (gr < M && gc < N) C[gr * N + gc] = acc[i][j];
        }
    }
}

// ============ 主程序: 跑两版并对比 ============
int main() {
    const int M = 1024, N = 1024, K = 1024;
    const size_t bytesA = (size_t)M*K*sizeof(float);
    const size_t bytesB = (size_t)K*N*sizeof(float);
    const size_t bytesC = (size_t)M*N*sizeof(float);

    float *h_A = (float*)malloc(bytesA), *h_B = (float*)malloc(bytesB);
    srand(0);
    for (size_t i = 0; i < (size_t)M*K; ++i) h_A[i] = (rand()/(float)RAND_MAX)*2-1;
    for (size_t i = 0; i < (size_t)K*N; ++i) h_B[i] = (rand()/(float)RAND_MAX)*2-1;

    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytesA));
    CUDA_CHECK(cudaMalloc(&d_B, bytesB));
    CUDA_CHECK(cudaMalloc(&d_C, bytesC));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytesB, cudaMemcpyHostToDevice));

    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    printf("Lab05 (solution 1/2)  naive + tiled GEMM  M=N=K=%d\n\n", M);

    // naive
    {
        dim3 block(16,16); dim3 grid(N/16, M/16);
        naive_gemm<<<grid,block>>>(d_A,d_B,d_C,M,N,K);
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaEventRecord(t0);
        naive_gemm<<<grid,block>>>(d_A,d_B,d_C,M,N,K);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms,t0,t1);
        printf("naive_gemm   %8.2f GFLOPS\n", 2.0*M*N*K/(ms*1e6));
    }
    // tiled
    {
        dim3 block(TILED_THREADS); dim3 grid(N/BN, M/BM);
        tiled_gemm<<<grid,block>>>(d_A,d_B,d_C,M,N,K);
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaEventRecord(t0);
        tiled_gemm<<<grid,block>>>(d_A,d_B,d_C,M,N,K);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms,t0,t1);
        printf("tiled_gemm   %8.2f GFLOPS\n", 2.0*M*N*K/(ms*1e6));
    }
    printf("\n💡 tiled 应明显快于 naive —— 共享内存复用 A/B 子块, 消除重复全局访存。\n");

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B);
    return 0;
}
