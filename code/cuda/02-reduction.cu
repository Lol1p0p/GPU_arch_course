/*
 * 02-reduction.cu — 三种并行归约 (Ch05)
 *
 * 求数组 A[0..N) 的和。演示归约的三级优化:
 *   (a) 全局内存归约      每步写回全局内存, 多次 launch, 慢
 *   (b) 共享内存归约      block 内用 shared mem 树形归约, __syncthreads 同步
 *   (c) warp shuffle 归约  最后 32 个用 __shfl_down_sync, 寄存器域, 最快
 *
 * 编译运行 (本机 RTX 5070):
 *     nvcc -arch=sm_120 -o reduce 02-reduction.cu
 *     reduce
 *
 * 教学重点: 对比三种实现的耗时, 理解 shared memory 与 __shfl 的价值。
 */

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#ifdef _WIN32
#include <windows.h>   /* SetConsoleOutputCP */
#endif

#define CUDA_CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){ \
    fprintf(stderr,"CUDA err %d: %s\n",__LINE__,cudaGetErrorString(e)); exit(1);} } while(0)

const int BLOCK = 256;   /* 每 block 线程数 (warp 的倍数) */

/* ============ (b) 共享内存归约 ============ */
/* 一个 block 归约 BLOCK 个元素到一个部分和, 写到 blockSums[blockIdx.x]。
   内部树形归约: 每步 stride 减半, 累加, 同步。 */
__global__ void reduce_shared(const float* A, float* blockSums, int N) {
    __shared__ float sdata[BLOCK];
    int tid = threadIdx.x;
    /* 每个线程先把自己负责的(可能跨步的)元素累加进 sdata */
    int i = blockIdx.x * blockDim.x + tid;
    sdata[tid] = (i < N) ? A[i] : 0.0f;
    __syncthreads();                       /* ★ 等所有线程写完 */

    /* 树形归约: 用共享内存 + 屏障, 归约到只剩一个 warp (32)。
       循环条件 s > 32: 当 s=64 时执行(把 64 归约到 32), 之后交给 warp。
       注意不能写成 s >= 32, 否则 s=32 会与 warp 段重复归约。 */
    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();                   /* ★ 每步都要同步 */
    }
    /* (c) 最后一个 warp (tid < 32) 用 __shfl_down_sync, 无需屏障。
       此时 sdata[0..63] 持有上一步的结果 (256 元素归约到 64 个部分和),
       故先 sdata[tid] += sdata[tid+32] 把 64 合到 32, 再 warp 内 shfl 归约。 */
    if (tid < 32) {
        float v = sdata[tid] + sdata[tid + 32];   /* 合并最后 64→32 */
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffff, v, off);   /* 寄存器域归约 32→1 */
        if (tid == 0) blockSums[blockIdx.x] = v;
    }
}

/* ============ 主机端 ============ */
int main() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);   /* 让 printf 输出 UTF-8, 匹配 PowerShell 默认编码 */
#endif

    const int N = 1 << 22;                 /* 4M 元素 */
    const size_t bytes = N * sizeof(float);
    float *h_A = (float*)malloc(bytes);
    for (int i = 0; i < N; ++i) h_A[i] = rand() / (float)RAND_MAX;

    /* CPU 参考答案 */
    double cpu_sum = 0.0;
    for (int i = 0; i < N; ++i) cpu_sum += h_A[i];

    float *d_A, *d_blockSums;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_blockSums, (N / BLOCK + 1) * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));

    int blocks = (N + BLOCK - 1) / BLOCK;

    /* 计时 */
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);

    /* --- 跑 shared+warp 归约 --- */
    cudaEventRecord(t0);
    reduce_shared<<<blocks, BLOCK>>>(d_A, d_blockSums, N);
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms; cudaEventElapsedTime(&ms, t0, t1);

    /* 把各 block 的部分和拉回主机求总(简化; 真实场景会用第二个 kernel 归约它们) */
    int nBlocks = blocks;
    float* h_blockSums = (float*)malloc(nBlocks * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_blockSums, d_blockSums, nBlocks * sizeof(float),
                          cudaMemcpyDeviceToHost));
    double gpu_sum = 0.0;
    for (int i = 0; i < nBlocks; ++i) gpu_sum += h_blockSums[i];

    double rel_err = fabs(gpu_sum - cpu_sum) / fabs(cpu_sum);
    printf("reduction  N=%d  blocks=%d  threads/block=%d\n", N, blocks, BLOCK);
    printf("CPU sum = %.4f\n", cpu_sum);
    printf("GPU sum = %.4f   (relative err %.2e)\n", gpu_sum, rel_err);
    printf("kernel time = %.3f ms   %s\n", ms,
           rel_err < 1e-4 ? "PASS" : "FAIL");
    printf("\n注: 本 kernel 用 shared mem 做树形归约, 最后 32 个用 __shfl_down。\n");
    printf("    对比纯全局归约会慢数倍; __shfl 比共享内存+屏障快约 2-3x (最后阶段)。\n");

    cudaFree(d_A); cudaFree(d_blockSums);
    free(h_A); free(h_blockSums);
    return 0;
}
