/*
 * Lab05 起手代码: GPU GEMM 三级跳 —— CUDA
 * 对应章节: Ch06
 * 目标: 把同一个 C = A*B (M=N=K=1024) 写成三个版本, 逐级优化:
 *   (a) naive_gemm          — 每线程算 C 的一个元素, 全局内存反复读 A/B
 *   (b) tiled_gemm          — shared memory 分块, block 线程共享 A/B 子块
 *   (c) tensor_core_gemm    — 用 nvcuda::wmma 做 16x16x16 矩阵乘累加
 * 三版结果都应与 CPU 参考一致 (naive/tiled FP32 < 1e-3, TC FP16 < 1e-1)。
 *
 * 说明:
 *   - 下方 TODO 处填代码, 不要改 main() 里的测试框架。
 *   - 可参考:
 *       code/cuda/03-naive-gemm.cu     (a 的答案)
 *       code/cuda/04-tiled-gemm.cu     (b 的答案)
 *       code/cuda/05-tensor-core-gemm.cu (c 的答案, FP16)
 *
 * 编译运行 (本机 RTX 5070, sm_120):
 *     nvcc -arch=sm_120 -o gemm starter.cu
 *     gemm
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

#define CUDA_CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){ \
    fprintf(stderr,"CUDA err %d: %s\n",__LINE__,cudaGetErrorString(e)); exit(1);} } while(0)

using namespace nvcuda;

// ===========================================================================
// TODO 1: naive GEMM (FP32)
// ===========================================================================
// 每个 thread 算 C[row][col] 一个元素。grid/block 用二维 (16,16)=256 线程。
// 提示: row = blockIdx.y*blockDim.y + threadIdx.y;
//       col = blockIdx.x*blockDim.x + threadIdx.x;
//       循环 k 累加 A[row*K+k] * B[k*N+col], 写回 C[row*N+col]。
__global__ void naive_gemm(const float* A, const float* B, float* C,
                           int M, int N, int K) {
    // TODO: 实现
}

// ===========================================================================
// TODO 2: tiled GEMM (FP32, shared memory 分块)
// ===========================================================================
// 用 __shared__ 数组装载 A/B 子块, block 线程合作加载 + __syncthreads + 复用。
// 分块参数已在下方宏定义。每线程算 TM×TN 个 C 元素 (register tiling)。
// 提示: 参考 code/cuda/04-tiled-gemm.cu 的结构:
//   for (bk = 0; bk < K; bk += BK) { 合作加载 sA/sB; syncthreads;
//                                    累加到 acc[TM][TN]; syncthreads; }
//   最后写回 C。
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
    // TODO: 实现
}

// ===========================================================================
// TODO 3: Tensor Core GEMM (FP16 输入, FP32 累加)
// ===========================================================================
// 用 wmma fragment (16x16x16) 做矩阵乘累加。每个 warp 算 C 的一个 16x16 子块。
// 提示: 参考 code/cuda/05-tensor-core-gemm.cu。
//   wmma::fragment<wmma::matrix_a, 16,16,16, __half, row_major> a_frag;
//   load_matrix_sync / mma_sync / store_matrix_sync 三步。
//   输入 A,B 是 __half*, 累加器 c_frag 是 float。
#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16
__global__ void tensor_core_gemm(const __half* A, const __half* B, float* C,
                                 int M, int N, int K) {
    // TODO: 实现
}

// ===========================================================================
// 测试框架 (无需修改)
// ===========================================================================

// 跑 FP32 kernel (naive/tiled), 计时 + 抽样校验, 返回 GFLOPS。
typedef void (*Gemmf32)(const float*, const float*, float*, int, int, int);
typedef void (*Gemmf16)(const __half*, const __half*, float*, int, int, int);

float run_fp32(Gemmf32 kernel, const float* d_A, const float* d_B, float* d_C,
               const float* h_A, const float* h_B, int M, int N, int K,
               dim3 grid, dim3 block, float err_tol, float* out_maxerr) {
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEventRecord(t0);
    kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms; cudaEventElapsedTime(&ms, t0, t1);

    float* h_C = (float*)malloc((size_t)M*N*sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_C, d_C, (size_t)M*N*sizeof(float), cudaMemcpyDeviceToHost));
    float max_err = 0.0f;
    for (int c = 0; c < 5; ++c) {
        int r = rand()%M, col = rand()%N; float s = 0.0f;
        for (int k = 0; k < K; ++k) s += h_A[r*K+k]*h_B[k*N+col];
        max_err = fmaxf(max_err, fabsf(s - h_C[r*N+col]));
    }
    free(h_C);
    *out_maxerr = max_err;
    return 2.0*M*N*K / (ms*1e6);
}

float run_fp16(Gemmf16 kernel, const __half* d_A, const __half* d_B, float* d_C,
               const float* h_Af, const float* h_Bf, int M, int N, int K,
               dim3 grid, dim3 block, float err_tol, float* out_maxerr) {
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEventRecord(t0);
    kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms; cudaEventElapsedTime(&ms, t0, t1);

    float* h_C = (float*)malloc((size_t)M*N*sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_C, d_C, (size_t)M*N*sizeof(float), cudaMemcpyDeviceToHost));
    float max_err = 0.0f, max_val = 0.0f;
    for (int c = 0; c < 5; ++c) {
        int r = rand()%M, col = rand()%N; float s = 0.0f;
        for (int k = 0; k < K; ++k) s += h_Af[r*K+k]*h_Bf[k*N+col];
        max_err = fmaxf(max_err, fabsf(s - h_C[r*N+col]));
        max_val = fmaxf(max_val, fabsf(s));
    }
    free(h_C);
    *out_maxerr = max_err / fmaxf(max_val, 1e-6f);   // 相对误差
    return 2.0*M*N*K / (ms*1e6);
}

int main() {
    const int M = 1024, N = 1024, K = 1024;
    const size_t bytesA = (size_t)M*K*sizeof(float);
    const size_t bytesB = (size_t)K*N*sizeof(float);
    const size_t bytesC = (size_t)M*N*sizeof(float);

    float *h_A = (float*)malloc(bytesA), *h_B = (float*)malloc(bytesB);
    __half *h_Ah = (__half*)malloc((size_t)M*K*sizeof(__half));
    __half *h_Bh = (__half*)malloc((size_t)K*N*sizeof(__half));
    srand(0);
    for (size_t i = 0; i < (size_t)M*K; ++i) { h_A[i] = (rand()/(float)RAND_MAX)*2-1; h_Ah[i] = __float2half(h_A[i]); }
    for (size_t i = 0; i < (size_t)K*N; ++i) { h_B[i] = (rand()/(float)RAND_MAX)*2-1; h_Bh[i] = __float2half(h_B[i]); }

    float *d_A, *d_B, *d_C; __half *d_Ah, *d_Bh;
    CUDA_CHECK(cudaMalloc(&d_A, bytesA));  CUDA_CHECK(cudaMalloc(&d_B, bytesB)); CUDA_CHECK(cudaMalloc(&d_C, bytesC));
    CUDA_CHECK(cudaMalloc(&d_Ah, (size_t)M*K*sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_Bh, (size_t)K*N*sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytesB, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Ah, h_Ah, (size_t)M*K*sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Bh, h_Bh, (size_t)K*N*sizeof(__half), cudaMemcpyHostToDevice));

    printf("Lab05 自测  GEMM M=N=K=%d\n\n", M);

    // naive
    {
        dim3 block(16,16); dim3 grid(N/16, M/16);
        float err; float gf = run_fp32(naive_gemm, d_A, d_B, d_C, h_A, h_B, M,N,K, grid,block, 1e-3f,&err);
        printf("naive_gemm       %8.2f GFLOPS   err=%e   %s\n", gf, err, err<1e-3f?"PASS ✅":"FAIL ❌");
    }
    // tiled
    {
        dim3 block(TILED_THREADS); dim3 grid(N/BN, M/BM);
        float err; float gf = run_fp32(tiled_gemm, d_A, d_B, d_C, h_A, h_B, M,N,K, grid,block, 1e-2f,&err);
        printf("tiled_gemm       %8.2f GFLOPS   err=%e   %s\n", gf, err, err<1e-2f?"PASS ✅":"FAIL ❌");
    }
    // tensor core (FP16)
    {
        dim3 block(128); dim3 grid(N/32, M/32);
        float err; float gf = run_fp16(tensor_core_gemm, d_Ah, d_Bh, d_C, h_A, h_B, M,N,K, grid,block, 0.1f,&err);
        printf("tensor_core_gemm %8.2f GFLOPS   relerr=%e   %s\n", gf, err, err<0.1f?"PASS ✅":"FAIL ❌");
    }

    printf("\n💡 评分: naive<tiled<TC (GFLOPS 升序), 三版误差达标。\n");
    printf("   TC 版输入是 FP16 故误差放宽; 详见 code/cuda/05-tensor-core-gemm.cu。\n");

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C); cudaFree(d_Ah); cudaFree(d_Bh);
    free(h_A); free(h_B); free(h_Ah); free(h_Bh);
    return 0;
}
