/*
 * Lab04 起手代码: 向量归约的两种写法 —— CUDA
 * 对应章节: Ch05
 * 目标: 实现数组求和归约的两个 CUDA 版本, 对比正确性与性能:
 *   (a) reduce_shared — block 内用 shared memory 完整树形归约 (基线)
 *   (b) reduce_warp   — 最后 32 个用 __shfl_down_sync 在寄存器域收尾 (最快)
 * 两版结果都应与 CPU 参考一致 (相对误差 < 1e-4)。
 *
 * 说明:
 *   - 真正的"全局内存归约"需要多次 kernel launch 逐级归约, 单 kernel 内
 *     block 间无法同步, 线程间数据交换离不开 shared memory, 故不再单独列出。
 *   - 下方 TODO 处填代码, 不要改 main() 里的测试框架。
 *   - 可参考 code/cuda/02-reduction.cu (含 shared + warp 合并版)。
 *
 * 编译运行 (本机 RTX 5070, sm_120):
 *     nvcc -Xcompiler=-utf-8 -arch=sm_120 -o reduce starter.cu
 *     reduce
 */

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){ \
    fprintf(stderr,"CUDA err %d: %s\n",__LINE__,cudaGetErrorString(e)); exit(1);} } while(0)

const int BLOCK = 256;   // 每 block 线程数 (warp=32 的倍数)

// ===========================================================================
// TODO 1: 共享内存归约 (基线)
// ===========================================================================
// block 内用 __shared__ 数组做完整的树形归约, 归约到 1 个元素后写到
// blockSums[blockIdx.x]。每步 __syncthreads(), 从 s = BLOCK/2 做到 s = 1。
//
// 步骤提示:
//   1. tid=threadIdx.x, 全局索引 i = blockIdx.x*blockDim.x + tid
//   2. 从 A[i] 加载到 sdata[tid] (越界填 0), __syncthreads()
//   3. for (s = blockDim.x/2; s > 0; s >>= 1) { ... __syncthreads() }
//   4. tid==0 时把 sdata[0] 写入 blockSums[blockIdx.x]
__global__ void reduce_shared(const float* A, float* blockSums, int N) {
    // TODO: 实现
}

// ===========================================================================
// TODO 2: warp shuffle 归约 (最快)
// ===========================================================================
// 前期与 TODO 1 相同, 但树形归约只做到 s > 32 (即剩 64 个部分和在 sdata[0..63])。
// 之后利用 warp 内线程天然同步的特性, 分两步收尾:
//
//   Step A (64 -> 32): tid<32 的线程做 v = sdata[tid] + sdata[tid+32]
//                      此时 32 个线程各持一个 v, 覆盖全部 64 个部分和
//   Step B (32 -> 1):  warp shuffle 在寄存器域归约, 无需 __syncthreads
//                      for (off = 16; off > 0; off >>= 1)
//                          v += __shfl_down_sync(0xffffffff, v, off);
//
// 提示: 只有 tid<32 的线程参与 Step A 和 B; tid==0 最后写入 blockSums。
__global__ void reduce_warp(const float* A, float* blockSums, int N) {
    // TODO: 实现
}

// ===========================================================================
// 测试框架 (无需修改)
// ===========================================================================

// 跑一个 kernel, 计时 + 把部分和拉回主机求总, 返回耗时(ms)。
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

    printf("Lab04  reduction N=%d  threads/block=%d\n\n", N, BLOCK);
    printf("CPU sum   = %.4f\n\n", cpu_sum);

    struct { const char* name; KernelT fn; } kernels[] = {
        {"reduce_shared", reduce_shared},
        {"reduce_warp  ", reduce_warp  },
    };

    for (int k = 0; k < 2; ++k) {
        double sum;
        float ms = run_kernel(kernels[k].fn, d_A, d_bs, N, &sum);
        double rel = fabs(sum - cpu_sum) / fabs(cpu_sum);
        printf("%s  time=%6.3f ms   sum=%.4f   rel_err=%.2e   %s\n",
               kernels[k].name, ms, sum, rel,
               rel < 1e-4 ? "[PASS]" : "[FAIL]");
    }

    printf("\nExpect: warp <= shared (warp uses shfl in register domain, no barrier).\n");
    printf("  If shared is faster than warp, check __shfl_down_sync usage.\n");

    cudaFree(d_A); cudaFree(d_bs); free(h_A);
    return 0;
}
