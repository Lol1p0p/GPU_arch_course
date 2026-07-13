# Ch05 · CUDA 编程模型：从 kernel 到 warp 级原语

> **阶段**：阶段二·GPU架构 ｜ **预计学时**：5h ｜ **先修**：[Ch04](04-gpu-architecture.md)
>
> **章节状态**：✅ 已填充

---

## 本章概要

动手写 CUDA。从最简单的向量加法 kernel 出发，逐步引入 thread / block / grid 概念、共享内存与同步（`__syncthreads`）、warp 级原语（`__shfl`, warp reduce），最后写一个 naive 的 GEMM kernel。每个 kernel 都配有性能测量。本机（RTX 5070 + CUDA 13.1）所有 `.cu` 均可实机编译运行。

## 学习目标

学完本章后，你应当能够：

1. 写出第一个 CUDA kernel（向量加法），正确配置 grid/block 维度。
2. 用共享内存 + `__syncthreads` 实现 block 内归约，理解屏障的必要性。
3. 用 `__shfl_down_sync` 实现 warp 级归约，说清它比共享内存快的理由。
4. 写出 naive GEMM kernel（每线程算一个输出元素），并指出其性能瓶颈（为 Ch06 铺垫）。
5. 用 `cudaEvent` 测量 kernel 耗时，换算 GFLOPS。

---

## 1. 第一个 kernel：向量加法

### 1.1 三层线程模型：thread / block / grid

CUDA 把并行工作组织成三层：

```
grid（网格）         ← 一次 kernel launch 的全部工作
  ├─ block 0         ← 一个线程块, 可内部同步、共享内存
  │    ├─ thread 0..1023
  ├─ block 1
  │    ├─ thread 0..1023
  └─ ...
```

- **thread**：最小执行单元，有唯一索引。
- **block**：一组线程，可**内部同步**（`__syncthreads`）、共享**共享内存**。同一 block 跑在同一 SM。
- **grid**：所有 block 的集合，跨 SM 调度。block 之间**不能同步**。

每个线程用内置变量定位自己：`threadIdx`（块内）、`blockIdx`（网格内）、`blockDim`（块大小）、`gridDim`（网格大小）。

### 1.2 向量加法 kernel

```c
// C[i] = A[i] + B[i], 每个线程算一个元素
__global__ void vec_add(const float* A, const float* B, float* C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // 全局线程索引
    if (i < N) C[i] = A[i] + B[i];
}
```

### 1.3 launch kernel

```c
int N = 1 << 20;
int threads = 256;                          // 每 block 256 线程
int blocks  = (N + threads - 1) / threads;  // 向上取整
vec_add<<<blocks, threads>>>(d_A, d_B, d_C, N);   // <<<grid, block>>>
```

`<<<...>>>` 是 CUDA 的 kernel launch 语法。完整代码见 `code/cuda/01-vector-add.cu`，含主机端内存分配（`cudaMalloc`）、数据搬运（`cudaMemcpy`）、错误检查。

> **关键**：`blockDim` 通常是 256 或 128（warp 的倍数）。block 太小浪费 SM 资源，太大受每 block 1024 线程上限约束。

---

## 2. 共享内存与 `__syncthreads` 屏障

### 2.1 为什么需要共享内存

向量加法每个线程独立，不需要合作。但很多算法（归约、GEMM 分块）需要 block 内线程**合作**：先各自把数据载入共享内存，再一起读。这就需要：
1. **共享内存**：block 内所有线程可见的快速 SRAM。
2. **屏障**：保证所有线程都写完共享内存后，才一起读。

### 2.2 `__syncthreads()`

`__syncthreads()` 是 block 级屏障：调用后，block 内所有线程必须都到达此处，才能继续。**没有它会有数据竞争**：

```c
__shared__ float sdata[256];
sdata[threadIdx.x] = A[threadIdx.x];   // 各线程写共享内存
__syncthreads();                        // ★ 等所有人写完
float v = sdata[255 - threadIdx.x];    // 安全地读别人的数据
```

> 忘记 `__syncthreads` 是 CUDA 最常见的 bug——结果时对时错。永远在「写共享内存后、跨线程读之前」加屏障。

---

## 3. 归约（Reduction）：从全局到 warp 级

### 3.1 问题

求数组 `A[0..N)` 的和。串行是一个 `for` 循环；并行用**树形归约**：每步成对相加，元素数减半，$\log N$ 步完成。

### 3.2 三级实现（本项目 `02-reduction.cu`）

**① 全局内存归约**：所有中间结果写回全局内存，每步一个 kernel launch。慢（频繁全局读写 + 多次 launch）。

**② 共享内存归约**：一个 block 内用共享内存做树形归约，`__syncthreads` 同步。一个 block 算出一个部分和。快得多。

```
block 内树形归约（共享内存）:
  sdata[0..255] → 归约到 sdata[0]    (log2(256)=8 步)
  每步: sdata[i] += sdata[i + stride];  __syncthreads();
```

**③ warp 级归约**：当归约到只剩一个 warp（32 线程）时，**不再需要 `__syncthreads`**（warp 内本就锁步），改用 `__shfl_down_sync` 直接在寄存器间传递。

### 3.3 为什么最后 32 个用 `__shfl`

- 共享内存归约每步都要 `__syncthreads`（屏障开销）+ 访问共享内存（~20 cycle）。
- `__shfl_down_sync` 在**寄存器之间**直接搬数据，无屏障、无访存（~1 cycle）。
- 且 warp 内指令天然同步，省掉屏障。

```c
// warp 内归约: val 是每个线程的寄存器值
for (int off = 16; off > 0; off >>= 1)
    val += __shfl_down_sync(0xffffffff, val, off);
// 现在 lane 0 的 val 就是这个 warp 的和
```

`__shfl_down_sync(mask, val, offset)`：把 lane `i+offset` 的 `val` 取到 lane `i`。`0xffffffff` 是活跃线程掩码。

---

## 4. warp 级原语：`__shfl` 家族

| 原语 | 作用 |
|------|------|
| `__shfl_sync(mask, val, src_lane)` | 把指定 lane 的 `val` 广播给当前 lane |
| `__shfl_up_sync(mask, val, delta)` | 从 lane `i-delta` 取值 |
| `__shfl_down_sync(mask, val, delta)` | 从 lane `i+delta` 取值 |
| `__shfl_xor_sync(mask, val, laneMask)` | 从 lane `i^laneMask` 取值（蝴蝶交换） |

`__shfl_xor_sync` 常做蝴蝶归约（无冲突、对称）。它们都在**寄存器域**操作，是 warp 内通信的最快手段。

> Lab04 让你亲手实现这三种归约并对比。本机 RTX 5070 上，warp 版应明显快于共享内存版。

---

## 5. naive GEMM kernel

### 5.1 最直白的并行 GEMM

$C = A \times B$（$A$:$M\times K$, $B$:$K\times N$）。让**每个线程算 $C$ 的一个元素**：

```c
__global__ void naive_gemm(const float* A, const float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k)
            sum += A[row * K + k] * B[k * N + col];   // ★ 每次都从全局内存读
        C[row * N + col] = sum;
    }
}
```

### 5.2 为什么 naive 慢（为 Ch06 铺垫）

用 Ch01 的算术强度看：每个线程算一个 $C_{ij}$，要读 $A$ 的一整行 + $B$ 的一整列（共 $2K$ 次全局内存读）。这些读**没有复用**——相邻线程（算相邻的 $C_{ij}$）本可以共享 $A$ 的同一行，但 naive 版各自独立读，重复搬运。

> **瓶颈**：全局内存带宽。naive GEMM 是 memory bound，算力严重闲置。Ch06 用 shared memory 分块解决：让一个 block 的线程**共享** $A$、$B$ 的子块，从全局内存只载入一次。

### 5.3 性能测量

```c
cudaEvent_t start, stop;
cudaEventCreate(&start); cudaEventCreate(&stop);
cudaEventRecord(start);
naive_gemm<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
cudaEventRecord(stop);
cudaEventSynchronize(stop);
float ms; cudaEventElapsedTime(&ms, start, stop);
float gflops = 2.0 * M * N * K / (ms * 1e6);
```

本机 RTX 5070 上，naive GEMM（1024×1024×1024, FP32）通常只能跑到几个 GFLOPS——远低于 Ch01 Roofline 的峰值。Ch06 会把它优化到接近峰值。

---

## 配套代码（三层索引）

| 层 | 文件 | 说明 |
|----|------|------|
| ⚡ CUDA | `code/cuda/01-vector-add.cu` | 第一个 kernel：向量加法 + grid/block 配置 |
| ⚡ CUDA | `code/cuda/02-reduction.cu` | 三种归约：全局 / 共享内存 / warp shuffle |
| ⚡ CUDA | `code/cuda/03-naive-gemm.cu` | naive GEMM：每线程一元素，含性能测量 |

编译运行（本机）：
```bash
nvcc -arch=sm_120 -Xcompiler "/utf-8" -o vecadd ./code/cuda/01-vector-add.cu && ./vecadd.exe
nvcc -arch=sm_120 -Xcompiler "/utf-8" -o reduce ./code/cuda/02-reduction.cu && ./reduce.exe
nvcc -arch=sm_120 -Xcompiler "/utf-8" -o naive_gemm ./code/cuda/03-naive-gemm.cu && ./naive_gemm.exe
```

> `-Xcompiler "/utf-8"`：源文件存为 UTF-8（无 BOM），需显式告诉 MSVC 按 UTF-8 解析源码与字符串字面量，否则会触发 C4819 警告且中文输出乱码。Windows 程序内还需 `SetConsoleOutputCP(CP_UTF8)` 让 `printf` 输出 UTF-8 字节流匹配 PowerShell 默认编码。

> 无 GPU 时：把 `.cu` 当阅读材料，注释即讲义。

## 推荐阅读

- Kirk & Hwu, *Programming Massively Parallel Processors*（第 2-5 章）—— CUDA 入门圣经。
- NVIDIA *CUDA C++ Programming Guide*，「Programming Model」与「Hardware Implementation」。
- Mark Harris, *Optimizing Parallel Reduction in CUDA*（经典 reduction 优化七步）。

## 思考题

1. **为什么归约树最后一层要用 `__shfl` 而不是共享内存+屏障？**
   *答：warp 内指令锁步，无需 `__syncthreads` 屏障；`__shfl` 在寄存器域操作，无共享内存访存开销（~1 vs ~20 cycle）。*

2. **naive GEMM kernel 性能为什么远低于 cuBLAS？瓶颈在哪？**
   *答：每线程独立读 A 的一整行 + B 的一整列，相邻线程重复搬运相同数据，全局内存带宽是瓶颈（memory bound）。cuBLAS 用共享内存分块让线程复用数据。详见 Ch06。*

3. *进阶*：`__syncthreads()` 为什么不能放在 `if` 分支里？（提示：会导致死锁——部分线程永远到不了屏障。）

4. *进阶*：向量加法的 grid 配置为什么用向上取整 `(N+threads-1)/threads`？kernel 里那个 `if (i < N)` 是做什么的？

---

## 本章小结

- CUDA 三层线程模型：thread / block（可同步、共享内存）/ grid（跨 SM）。
- **共享内存 + `__syncthreads`** 实现 block 内合作，是 GEMM 分块的基础。
- **归约**有三级：全局（慢）→ 共享内存（快）→ warp `__shfl`（最快）。
- **`__shfl` 家族**在寄存器域做 warp 内通信，无屏障无访存。
- **naive GEMM** 揭示了全局内存带宽瓶颈，为 Ch06 的共享内存分块优化埋下伏笔。

下一章 [Ch06](06-gpu-matmul.md)，我们把 naive GEMM 一路优化：shared memory 分块 → register tiling → Tensor Core，逼近 cuBLAS。

---

> 📌 **导航**：[返回总览](../README.md) ｜ [学习路线图](../ROADMAP.md) ｜ [← Ch04](04-gpu-architecture.md) ｜ [下一章 Ch06 →](06-gpu-matmul.md)
