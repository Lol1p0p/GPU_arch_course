/*
 * device_query.cu — 查询 GPU 设备属性（Ch04 配套）
 *
 * 编译运行（本机 RTX 5070 + CUDA 13.1）:
 *     nvcc -arch=sm_120 -o device_query device_query.cu
 *     device_query
 *
 * 无 GPU 时: 当阅读材料, 理解每个属性的含义即可。
 * 这些数字是 Ch06 GEMM 分块参数 (BM/BN/BK) 选择的依据。
 */

#include <cstdio>
#include <cuda_runtime.h>
#ifdef _WIN32
#include <windows.h>   /* SetConsoleOutputCP */
#endif

int main() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);   /* 让 printf 输出 UTF-8, 匹配 PowerShell 默认编码 */
#endif

    int dev_count = 0;
    cudaGetDeviceCount(&dev_count);
    if (dev_count == 0) {
        printf("未检测到 CUDA 设备。本章可作阅读材料。\n");
        return 0;
    }

    for (int d = 0; d < dev_count; ++d) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, d);

        printf("================================================================\n");
        printf(" 设备 %d: %s\n", d, prop.name);
        printf("================================================================\n");

        /* --- 计算能力与 SM --- */
        printf("\n[架构与 SM]\n");
        printf("  计算能力             : %d.%d\n", prop.major, prop.minor);
        printf("  SM 数量              : %d\n", prop.multiProcessorCount);
        printf("  每 SM 最大 warp 数    : %d\n", prop.maxThreadsPerMultiProcessor / 32);
        printf("  每 SM 最大线程数      : %d\n", prop.maxThreadsPerMultiProcessor);

        /* --- 线程与 block --- */
        printf("\n[线程与 block]\n");
        printf("  每 block 最大线程数   : %d\n", prop.maxThreadsPerBlock);
        printf("  block 维度上限        : (%d, %d, %d)\n",
               prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);
        printf("  grid 维度上限         : (%d, %d, %d)\n",
               prop.maxGridSize[0], prop.maxGridSize[1], prop.maxGridSize[2]);

        /* --- 存储层次（GEMM 分块参数的依据）--- */
        printf("\n[存储层次]\n");
        printf("  全局内存总量         : %zu MB\n", (size_t)prop.totalGlobalMem / (1 << 20));
        printf("  共享内存/block(最大) : %zu KB\n", (size_t)prop.sharedMemPerBlock / (1 << 10));
        printf("  共享内存/SM(最大)    : %zu KB\n", (size_t)prop.sharedMemPerMultiprocessor / (1 << 10));
        printf("  寄存器数/block       : %d\n", prop.regsPerBlock);
        printf("  寄存器数/SM          : %d\n", prop.regsPerMultiprocessor);
        printf("  L2 缓存大小          : %d KB\n", prop.l2CacheSize / (1 << 10));
        printf("  共享内存 bank 数     : 32 (固定)\n");

        /* --- 带宽与时钟（Roofline 参数）---
         * CUDA 13 起 cudaDeviceProp 不再含 clockRate/memoryClockRate 字段,
         * 改用 cudaDeviceGetAttribute() 查询。 */
        int smClockKHz = 0, memClockKHz = 0;
        cudaDeviceGetAttribute(&smClockKHz, cudaDevAttrClockRate, d);
        cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, d);
        printf("\n[带宽与时钟 — Roofline 参数]\n");
        printf("  内存时钟频率         : %d kHz\n", memClockKHz);
        printf("  内存总线宽度         : %d bit\n", prop.memoryBusWidth);
        // 理论带宽 = 2 * clock * width / 8 (DDR, 2 边沿)
        double bw_gbs = 2.0 * memClockKHz * 1e3 * (prop.memoryBusWidth / 8.0) / 1e9;
        printf("  理论内存带宽(估算)   : %.0f GB/s\n", bw_gbs);
        printf("  SM 主频              : %d kHz\n", smClockKHz);

        /* --- warp --- */
        printf("\n[Warp]\n");
        printf("  warp 大小            : %d\n", prop.warpSize);

        printf("\nTips:\n");
        printf("   - SM_count * warps_per_SM = max concurrent warps (occupancy ceiling)\n");
        printf("   - sharedMemPerBlock caps the Ch06 tile sizes BM/BN/BK\n");
        printf("   - the bandwidth above feeds benchmarks/roofline.py\n");
    }
    return 0;
}
