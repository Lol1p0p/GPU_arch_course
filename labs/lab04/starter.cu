/*
 * Lab04 起手代码: 向量归约的三种写法 —— CUDA
 * 对应章节: Ch05
 * 目标: 实现数组求和归约的三个 CUDA 版本, 对比正确性与性能:
 *   (a) reduce_global  — 仅用全局内存 + __syncthreads 树形归约 (多步写回全局)
 *   (b) reduce_shared  — block 内用 shared memory 树形归约
 *   (c) reduce_warp    — 最后 32 个用 __shfl_down_sync (寄存器域)
 * 三版结果都应与 CPU 参考一致 (相对误差 < 1e-4)。
 *
 * 说明:
 *   - 每个 kernel 一个 block 归约 N 个元素到一个部分和。
 *     为简化, 这里让所有元素由一个 block 归约 (N <= 1024*若干)。
 *     真实场景会多 block, 再用第二个 kernel 归约部分和。
 *   - 下方 TODO 处填代码, 不要改 main() 里的测试框架。
 *   - 可参考 code/cuda/02-reduction.cu (含 shared + warp 合并版)。
 *
 * 编译运行 (本机 RTX 5070, sm_120):
 *     nvcc -arch=sm_120 -o reduce starter.cu
 *     reduce
 */

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){ \
    fprintf(stderr,"CUDA err %d: %s\n",__LINE__,cudaGetErrorString(e)); exit(1);} } while(0)

const int BLOCK = 256;   // 每 block 线程数 (warp=32 的倍数)

// ===========================================================================
// TODO 1: 全局内存归约 (最朴素)
// ===========================================================================
// 一个 block 归约 BLOCK 个元素。每步 stride 减半, 把部分和写回全局数组,
// 下一步再读。全程用 __syncthreads 屏障, 无 shared memory。
// 提示: 用全局数组 d_partial 做原地树形归约, s = blockDim.x/2; s>0; s>>=1。
//       每步 if (tid < s) d_partial[blockIdx.x*blockDim.x + tid] +=
//                                   d_partial[... + tid + s];
__global__ void reduce_global(const float* A, float* blockSums, int N) {
    // TODO: 实现
    // (提示: 先把本线程负责的元素拷到 d_partial[tid], 再树形归约)
}

// ===========================================================================
// TODO 2: 共享内存归约
// ===========================================================================
// block 内用 __shared__ 数组, 树形归约到 1 个元素, 写到 blockSums[blockIdx.x]。
// 每步 __syncthreads()。注意循环条件 s > 32 (把 warp 阶段留给 TODO 3 用 shfl)。
__global__ void reduce_shared(const float* A, float* blockSums, int N) {
    // TODO: 实现
}

// ===========================================================================
// TODO 3: warp shuffle 归约 (最快)
// ===========================================================================
// 与 TODO 2 类似, 但归约到最后一个 warp (32 个) 时, 改用
// __shfl_down_sync(0xffffffff, v, offset) 在寄存器域归约, 无需屏障也无需 shared mem。
// 提示: for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
__global__ void reduce_warp(const float* A, float* blockSums, int N) {
    // TODO: 实现
}

// ===========================================================================
// 测试框架 (无需修改)
// ===========================================================================

// 跑一个 kernel, 计时 + 把部分和拉回主机求总, 返回 GFLOPS-friendly 的耗时(ms)。
typedef void (*KernelT)(const float*, float*, int);

float run_kernel(KernelT kernel, const float* d_A, float* d_blockSums,
                 int N, double* out_sum) {
    int blocks = (N + BLOCK - 1) / BLOCK;
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);

    kernel<<<blocks, BLOCK>>>(d_A, d_blockSums, N);
    CUDA_CHECK(cudaDeviceSynchronize());           // warmup
    cudaEventRecord(t0);
    kernel<<<blocks, BLOCK>>>(d_A, d_blockSums, N);
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms; cudaEventElapsedTime(&ms, t0, t1);

    float* h_bs = (float*)malloc(blocks * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_bs, d_blockSums, blocks * sizeof(float), cudaMemcpyDeviceToHost));
    double s = 0.0;
    for (int i = 0; i < blocks; ++i) s += h_bs[i];
    free(h_bs);
    *out_sum = s;
    return ms;
}

int main() {
    const int N = 1 << 22;                 // 4M 元素
    const size_t bytes = N * sizeof(float);
    float *h_A = (float*)malloc(bytes);
    srand(0);
    for (int i = 0; i < N; ++i) h_A[i] = rand() / (float)RAND_MAX;

    // CPU 参考答案
    double cpu_sum = 0.0;
    for (int i = 0; i < N; ++i) cpu_sum += h_A[i];

    float *d_A, *d_bs;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_bs, ((N / BLOCK) + 1) * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));

    printf("Lab04 自测  reduction N=%d  threads/block=%d\n\n", N, BLOCK);
    printf("CPU sum   = %.4f\n\n", cpu_sum);

    struct { const char* name; KernelT fn; } kernels[] = {
        {"reduce_global", reduce_global},
        {"reduce_shared", reduce_shared},
        {"reduce_warp  ", reduce_warp  },
    };

    for (int k = 0; k < 3; ++k) {
        double sum;
        float ms = run_kernel(kernels[k].fn, d_A, d_bs, N, &sum);
        double rel = fabs(sum - cpu_sum) / fabs(cpu_sum);
        printf("%s  time=%6.3f ms   sum=%.4f   rel_err=%.2e   %s\n",
               kernels[k].name, ms, sum, rel,
               rel < 1e-4 ? "PASS ✅" : "FAIL ❌");
    }

    printf("\n💡 预期: warp <= shared <= global (耗时不升序则检查同步/分支)。\n");
    printf("   评分: 三版结果与 CPU 一致 (rel_err<1e-4) + warp 最快。\n");

    cudaFree(d_A); cudaFree(d_bs); free(h_A);
    return 0;
}
