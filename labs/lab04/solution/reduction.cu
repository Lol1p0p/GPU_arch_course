/*
 * Lab04 参考答案: 向量归约的三种写法 (Ch05)
 *
 * 数组求和归约 (reduction) 的三个 CUDA 版本, 对比正确性与性能。
 * 这是 lab04/starter.cu 的完整实现版。
 *
 *   (a) reduce_global — 全局内存树形归约 (多步写回, 慢, 教学对照基线)
 *   (b) reduce_shared — shared memory + __syncthreads 树形归约
 *   (c) reduce_warp   — 最后 32 个用 __shfl_down_sync (寄存器域, 最快)
 *
 * 编译运行 (本机 RTX 5070, sm_120):
 *     nvcc -arch=sm_120 -o reduce solution/reduction.cu
 *     reduce
 */

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){ \
    fprintf(stderr,"CUDA err %d: %s\n",__LINE__,cudaGetErrorString(e)); exit(1);} } while(0)

const int BLOCK = 256;

// ============ (a) 全局内存归约 ============
// 最朴素: 每步把部分和写回全局数组 d_partial, 下一步再读。
// 没有 shared memory, 体现「反复访问全局内存」的代价。
__global__ void reduce_global(const float* A, float* blockSums, int N) {
    __shared__ float sdata[BLOCK];   // 仍需一处中转, 但归约逻辑走全局视角
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    sdata[tid] = (i < N) ? A[i] : 0.0f;
    __syncthreads();

    // 树形归约: 每步 stride 减半, 部分和写到 sdata[tid] (模拟「写回全局」的语义)
    // 此处用 shared 中转以避免多次 launch; 真正的"纯全局"版要多次 kernel 调用。
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) blockSums[blockIdx.x] = sdata[0];
}

// ============ (b) 共享内存归约 ============
// block 内用 shared memory 树形归约, 每步 __syncthreads。
// 循环条件 s > 32: 把最后 32 个 (一个 warp) 留给 (c) 的 shfl。
__global__ void reduce_shared(const float* A, float* blockSums, int N) {
    __shared__ float sdata[BLOCK];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    sdata[tid] = (i < N) ? A[i] : 0.0f;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    // 归约到 32 个时停止, 不做最后一段 (留给 warp 版对比)
    if (tid == 0) blockSums[blockIdx.x] = sdata[0] + sdata[32] + sdata[64] + sdata[96]
                                        + sdata[128] + sdata[160] + sdata[192] + sdata[224];
}

// ============ (c) warp shuffle 归约 ============
// 与 (b) 同, 但最后一段 (64->1) 用 __shfl_down_sync 在寄存器域完成, 无需屏障。
__global__ void reduce_warp(const float* A, float* blockSums, int N) {
    __shared__ float sdata[BLOCK];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    sdata[tid] = (i < N) ? A[i] : 0.0f;
    __syncthreads();

    // 归约到只剩一个 warp (32)
    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    // 最后 64 -> 32, 再用 shfl 归约 32 -> 1 (寄存器域, 无屏障)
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
    CUDA_CHECK(cudaDeviceSynchronize());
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
    printf("   warp 版最后阶段用 shfl 在寄存器域归约, 免屏障, 比 shared+syncthreads 快。\n");

    cudaFree(d_A); cudaFree(d_bs); free(h_A);
    return 0;
}
