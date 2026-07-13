/*
 * Lab04 参考答案: 向量归约的两种写法 (Ch05)
 *
 * 数组求和归约 (reduction) 的两个 CUDA 版本, 对比正确性与性能。
 * 这是 lab04/starter.cu 的完整实现版。
 *
 *   (a) reduce_shared — shared memory + __syncthreads 树形归约
 *   (b) reduce_warp   — 最后 32 个用 __shfl_down_sync (寄存器域, 最快)
 *
 * 说明: 真正的"全局内存归约"需要多次 kernel launch 逐级归约部分和,
 *       单 kernel 内 block 间无法同步, 线程间数据交换离不开 shared memory。
 *       所谓"单 kernel 全局内存归约"只是把 shared 换成全局内存做中转,
 *       徒增延迟而无教学价值, 故不再单独列出。
 *
 * 编译运行 (本机 RTX 5070, sm_120):
 *     nvcc -Xcompiler=-utf-8 -arch=sm_120 -o reduce solution/reduction.cu
 *     reduce
 */

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){ \
    fprintf(stderr,"CUDA err %d: %s\n",__LINE__,cudaGetErrorString(e)); exit(1);} } while(0)

const int BLOCK = 256;

// ============ (a) 共享内存归约 ============
// block 内用 shared memory 做完整的树形归约, 每步 __syncthreads()。
// 从 256 归约到 1, 共 8 轮同步。这是基线实现, 正确但未充分利用 warp 内同步特性。
__global__ void reduce_shared(const float* A, float* blockSums, int N) {
    __shared__ float sdata[BLOCK];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    sdata[tid] = (i < N) ? A[i] : 0.0f;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) blockSums[blockIdx.x] = sdata[0];
}

// ============ (b) warp shuffle 归约 (最快) ============
// 前期与 (a) 相同, 但归约到只剩一个 warp (32) 时改用
// __shfl_down_sync 在寄存器域完成 32->1 的归约, 无需 __syncthreads。
__global__ void reduce_warp(const float* A, float* blockSums, int N) {
    __shared__ float sdata[BLOCK];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    sdata[tid] = (i < N) ? A[i] : 0.0f;
    __syncthreads();

    // 树形归约到只剩一个 warp (sdata[0..63] 各有 4 元素的部分和)
    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    // 64 -> 32: 每个 warp 内线程合并自己与纵向邻居, 覆盖全部 64 个部分和
    // 32 -> 1: warp shuffle 在寄存器域归约, 无屏障, 无 shared memory 访问
    if (tid < 32) {
        float v = sdata[tid] + sdata[tid + 32];
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffff, v, off);
        if (tid == 0) blockSums[blockIdx.x] = v;
    }
}

// ============ 测试框架 (与 starter.cu 一致) ============
typedef void (*KernelT)(const float*, float*, int);

float run_kernel(KernelT kernel, const float* d_A, float* d_bs,
                 int N, double* out_sum) {
    int blocks = (N + BLOCK - 1) / BLOCK;
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);

    kernel<<<blocks, BLOCK>>>(d_A, d_bs, N);
    CUDA_CHECK(cudaDeviceSynchronize());           // warmup
    cudaEventRecord(t0);
    kernel<<<blocks, BLOCK>>>(d_A, d_bs, N);
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms; cudaEventElapsedTime(&ms, t0, t1);

    float* h_bs = (float*)malloc(blocks * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_bs, d_bs, blocks * sizeof(float), cudaMemcpyDeviceToHost));
    double s = 0.0;
    for (int i = 0; i < blocks; ++i) s += h_bs[i];
    free(h_bs);
    *out_sum = s;
    return ms;
}

int main() {
    const int N = 1 << 22;
    const size_t bytes = N * sizeof(float);
    float *h_A = (float*)malloc(bytes);
    srand(0);
    for (int i = 0; i < N; ++i) h_A[i] = rand() / (float)RAND_MAX;

    double cpu_sum = 0.0;
    for (int i = 0; i < N; ++i) cpu_sum += h_A[i];

    float *d_A, *d_bs;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_bs, ((N / BLOCK) + 1) * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));

    printf("Lab04 (solution)  reduction N=%d  threads/block=%d\n\n", N, BLOCK);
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
    printf("  If shared is much faster than warp, check __shfl_down_sync usage.\n");

    cudaFree(d_A); cudaFree(d_bs); free(h_A);
    return 0;
}
