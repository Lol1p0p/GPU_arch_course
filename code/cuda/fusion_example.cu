/*
 * fusion_example.cu — 算子融合对比: 未融合 vs 融合 (Ch03 配套)
 *
 * Y = ReLU(X @ W + b), X:M×K, W:K×N, b:N (行主序, FP32)。
 * 用两种方式实现:
 *   (a) forward_unfused — 三个独立 kernel: matmul / add_bias / relu,
 *       中间张量 T1(M×N) 和 T2(M×N) 写入全局内存再读回
 *   (b) forward_fused   — 一个 kernel 完成 matmul + bias + ReLU,
 *       T1/T2 只驻留寄存器/共享内存, 不落全局内存
 * 对比两版的耗时与 GFLOPS, 亲眼看到「融合省下的是中间张量的访存, 不是计算量」。
 *
 * 与 Python 版对照:
 *   code/software/graph_fusion_demo.py  (CPU/NumPy, 同样逻辑)
 *
 * 编译运行 (本机 RTX 5070, sm_120):
 *     nvcc -arch=sm_120 -o fusion fusion_example.cu
 *     fusion
 *
 * 教学重点: 融合版计算量不变, 但全局访存大幅减少 —— 算术强度提高,
 *           在 Ch01 Roofline 上从 memory bound 拉向 compute bound。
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

/* ============ (a) 未融合: 三个独立 kernel ============ */

/* (a1) 朴素 matmul: 每个线程算 C 的一个元素 */
__global__ void kernel_matmul(const float* A, const float* B, float* C,
                              int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k)
            sum += A[row * K + k] * B[k * N + col];
        C[row * N + col] = sum;               // T1 = X@W, 写全局
    }
}

/* (a2) 逐元素 add bias: T1 + b → T2 */
__global__ void kernel_add_bias(float* T1, const float* b, int M, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M * N) {
        int col = idx % N;
        T1[idx] = T1[idx] + b[col];           // T2 = T1+b, 原地覆盖
    }
}

/* (a3) 逐元素 ReLU: T2 → Y (原地) */
__global__ void kernel_relu(float* T, int len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len && T[idx] < 0.0f)
        T[idx] = 0.0f;
}

/* ============ (b) 融合: 一个 kernel ============ */
/* 一个线程算 Y[row][col], matmul + bias + ReLU 全部在寄存器完成,
   不写任何中间张量到全局内存。 */
__global__ void kernel_fused(const float* A, const float* B, const float* b,
                             float* Y, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k)
            acc += A[row * K + k] * B[k * N + col];    // matmul (寄存器)
        acc += b[col];                                   // add bias (寄存器)
        if (acc < 0.0f) acc = 0.0f;                      // ReLU   (寄存器)
        Y[row * N + col] = acc;                          // 只写一次最终结果
    }
}

/* ============ 测试框架 ============ */

int main() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);   /* 让 printf 输出 UTF-8, 匹配 PowerShell 默认编码 */
#endif

    const int M = 1024, N = 1024, K = 1024;
    const size_t bytesAB = (size_t)M * K * sizeof(float);
    const size_t bytesB  = (size_t)K * N * sizeof(float);
    const size_t bytesC  = (size_t)M * N * sizeof(float);
    const size_t bytes_b = N * sizeof(float);

    /* 主机数据 */
    float *h_X = (float*)malloc(bytesAB);
    float *h_W = (float*)malloc(bytesB);
    float *h_b = (float*)malloc(bytes_b);
    float *h_Yu = (float*)malloc(bytesC);   // unfused 结果
    float *h_Yf = (float*)malloc(bytesC);   // fused   结果

    srand(0);
    for (size_t i = 0; i < (size_t)M*K; ++i) h_X[i] = (rand()/(float)RAND_MAX)*2-1;
    for (size_t i = 0; i < (size_t)K*N; ++i) h_W[i] = (rand()/(float)RAND_MAX)*2-1;
    for (int i = 0; i < N; ++i)             h_b[i] = (rand()/(float)RAND_MAX)*0.5f;

    /* 设备分配 */
    float *d_X, *d_W, *d_b, *d_Y;
    CUDA_CHECK(cudaMalloc(&d_X, bytesAB));
    CUDA_CHECK(cudaMalloc(&d_W, bytesB));
    CUDA_CHECK(cudaMalloc(&d_b, bytes_b));
    CUDA_CHECK(cudaMalloc(&d_Y, bytesC));
    CUDA_CHECK(cudaMemcpy(d_X, h_X, bytesAB, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W, h_W, bytesB,  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes_b, cudaMemcpyHostToDevice));

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);

    printf("算子融合对比  Y = ReLU(X @ W + b)  M=N=K=%d  (FP32)\n\n", M);

    /* ====== 未融合 ====== */
    {
        dim3 block_mm(16, 16);
        dim3 grid_mm((N+15)/16, (M+15)/16);
        int th_el = 256;
        int bl_el = (M*N + th_el - 1) / th_el;

        /* 联合 warmup: 三个 kernel 依次执行, 预热 GPU 并建立缓存 */
        kernel_matmul<<<grid_mm, block_mm>>>(d_X, d_W, d_Y, M, N, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        kernel_add_bias<<<bl_el, th_el>>>(d_Y, d_b, M, N);
        CUDA_CHECK(cudaDeviceSynchronize());
        kernel_relu<<<bl_el, th_el>>>(d_Y, M*N);
        CUDA_CHECK(cudaDeviceSynchronize());

        /* 每个 timed run 都在 fresh 数据上操作:
           前一个 timed kernel 的输出就是下一个 timed kernel 的输入,
           warmup 不会污染 timing 数据。 */
        float ms_mm, ms_ab, ms_relu;

        cudaEventRecord(t0);
        kernel_matmul<<<grid_mm, block_mm>>>(d_X, d_W, d_Y, M, N, K);
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        CUDA_CHECK(cudaEventElapsedTime(&ms_mm, t0, t1));

        cudaEventRecord(t0);
        kernel_add_bias<<<bl_el, th_el>>>(d_Y, d_b, M, N);
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        CUDA_CHECK(cudaEventElapsedTime(&ms_ab, t0, t1));

        cudaEventRecord(t0);
        kernel_relu<<<bl_el, th_el>>>(d_Y, M*N);
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        CUDA_CHECK(cudaEventElapsedTime(&ms_relu, t0, t1));

        float total_ms = ms_mm + ms_ab + ms_relu;
        double gflops_unfused = 2.0 * M * N * K / (total_ms * 1e6);
        CUDA_CHECK(cudaMemcpy(h_Yu, d_Y, bytesC, cudaMemcpyDeviceToHost));

        printf("未融合:  matmul %6.3f ms  +  bias %5.3f ms  +  relu %5.3f ms  =  %6.3f ms  (%6.2f GFLOPS)\n",
               ms_mm, ms_ab, ms_relu, total_ms, gflops_unfused);
    }

    /* ====== 融合 ====== */
    {
        dim3 block_mm(16, 16);
        dim3 grid_mm((N+15)/16, (M+15)/16);

        kernel_fused<<<grid_mm, block_mm>>>(d_X, d_W, d_b, d_Y, M, N, K);
        CUDA_CHECK(cudaDeviceSynchronize());  // warmup

        cudaEventRecord(t0);
        kernel_fused<<<grid_mm, block_mm>>>(d_X, d_W, d_b, d_Y, M, N, K);
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        float ms_fused; CUDA_CHECK(cudaEventElapsedTime(&ms_fused, t0, t1));

        double gflops_fused = 2.0 * M * N * K / (ms_fused * 1e6);
        CUDA_CHECK(cudaMemcpy(h_Yf, d_Y, bytesC, cudaMemcpyDeviceToHost));

        printf("融合版:  单 kernel                                    %6.3f ms  (%6.2f GFLOPS)\n",
               ms_fused, gflops_fused);
    }

    /* ====== 正确性校验 ====== */
    float max_err = 0.0f;
    for (size_t i = 0; i < (size_t)M*N; ++i)
        max_err = fmaxf(max_err, fabsf(h_Yu[i] - h_Yf[i]));
    printf("\n正确性: 两版最大误差 = %e  %s\n", max_err,
           max_err < 1e-4f ? "PASS" : "FAIL");

    /* ====== 访存量分析 ====== */
    double bytes_unfused = 0.0;
    /* 未融合中间张量:
       matmul: 读 X(MK)+W(KN) = 2*1024^3*4 = 8 GB, 写 T1(MN)=4 MB
       bias:   读 T1(4MB)+b(4KB), 写 T2(4MB)
       relu:   读 T2(4MB), 写 Y(4MB)
       中间张量 T1/T2 各被"写一次+读一次" = 4 次 MN 大小的搬运 = 4*1024^2*4 = 16 MB
       总计: ≈ 8.0 GB (matmul 数据) + 16 MB (中间搬运)
       融合版: 中间张量 0 (全在寄存器), 只读写 X/W/b 和最终 Y。
       这里只算中间张量部分 (显式计入/不计入 matmul 本身的 A/B/C): */
    bytes_unfused = 4.0 * M * N * sizeof(float);  // T1 写+T1 读+T2 写+T2 读
    printf("\n访存分析:\n");
    printf("  未融合中间张量搬运: %.1f MB   (T1/T2 各写一次+读一次)\n",
           bytes_unfused / 1e6);
    printf("  融合后中间张量搬运: 0.0 MB   (中间结果在寄存器, 不落全局内存)\n");
    printf("  → 融合省下 %.1f MB 的全局访存\n", bytes_unfused / 1e6);

    /* 净计算量: matmul 2*M*N*K FLOP, bias/reLU 各忽略不计 */
    printf("\n>> 融合版计算量不变 (都是 %.3g FLOP), 但中间访存归零 ——\n",
           2.0 * M * N * K);
    printf("   算术强度提高, 在 Ch01 Roofline 上从 memory bound 拉向 compute bound。\n");
    printf("   对照: Python 版见 code/software/graph_fusion_demo.py (同样 matmul+bias+ReLU)。\n");

    cudaFree(d_X); cudaFree(d_W); cudaFree(d_b); cudaFree(d_Y);
    free(h_X); free(h_W); free(h_b); free(h_Yu); free(h_Yf);
    return 0;
}
