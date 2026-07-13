# Ch06 · GPU 上的 GEMM：Shared Memory 分块与 Tensor Core

> **阶段**：阶段二·GPU架构 ｜ **预计学时**：5h ｜ **先修**：[Ch05](05-cuda-programming.md)
>
> **章节状态**：✅ 已填充

---

## 本章概要

把 [Ch05](05-cuda-programming.md) 的 naive GEMM 一步步优化到接近峰值性能：**shared memory 分块**（tiling）减少全局访存、**register tiling** 进一步减少 shared memory 访问、消除 **bank conflict**，最后用 **Tensor Core**（`wmma`/`mma` 指令）实现硬件级矩阵乘累加。每一步都用 `cudaEvent`/Nsight 测量。本机 RTX 5070 上，naive → tiled → Tensor Core 形成清晰性能阶梯。

## 学习目标

学完本章后，你应当能够：

1. 说清 shared memory 分块如何让一个 block 的线程**共享** A、B 子块，消除重复全局访存。
2. 解释 bank conflict 的成因与避免方法（padding、访问模式设计）。
3. 描述 register tiling 与 double buffering 如何进一步压榨性能。
4. 用 `nvcuda::wmma` API 调用 Tensor Core 做矩阵乘累加，理解其对齐要求。
5. 把自写 GEMM 与 cuBLAS 对比，量化距峰值的差距。

---

## 1. 回顾：naive GEMM 的瓶颈

[Ch05](05-cuda-programming.md) 的 naive GEMM 让每个线程算 $C$ 的一个元素，各自独立读 $A$ 的一整行 + $B$ 的一整列。本机 RTX 5070 实测：

| 版本 | 性能 | 瓶颈 |
|------|------|------|
| naive GEMM (1024³, FP32) | ~2.1 TFLOPS | 全局内存带宽（memory bound） |
| RTX 5070 FP32 峰值 | ~40+ TFLOPS | — |

naive 版只跑到峰值的 ~5%。原因：**相邻线程重复搬运相同数据**。算 $C_{i,j}$ 和 $C_{i,j+1}$ 都需要 $A$ 的第 $i$ 行，但 naive 版各读各的。

> **优化核心思想**：让一个 block 的线程**合作**把 $A$、$B$ 的子块载入共享内存（只从全局内存读一次），然后所有线程从共享内存反复读取复用。

---

## 2. Shared Memory 分块（Tiling）

### 2.1 分块策略

把 $C$ 切成 $BM \times BN$ 的 block，每个 block 负责算一块 $C$。这块 $C$ 需要 $A$ 的 $BM \times K$ 子块和 $B$ 的 $K \times BN$ 子块。但 $K$ 可能很大，放不进共享内存——所以沿 $K$ 维也分块，每次载入 $BK$：

```
对每个 C 的 BM×BN block:
  for kk in range(0, K, BK):
    1. 合作加载 A[block行, kk:kk+BK] 到 sharedAs (BM×BK)  ← 全局→共享, 一次
    2. 合作加载 B[kk:kk+BK, block列] 到 sharedBs (BK×BN)  ← 全局→共享, 一次
    3. __syncthreads()
    4. 每个 thread 累加自己负责的 C 元素, 从 sharedAs/sharedBs 读  ← 共享内存, 快
    5. __syncthreads()
  写回 C[block]
```

### 2.2 复用带来的收益

载入 $A$ 子块：$BM \times BK$ 个元素，被 $BN$ 个「列方向线程」复用。
载入 $B$ 子块：$BK \times BN$ 个元素，被 $BM$ 个「行方向线程」复用。

每个元素从全局内存读一次，被多次计算复用——**全局访存大幅下降**，算术强度提高，从 memory bound 拉向 compute bound。

### 2.3 分块大小约束

$BM \times BK \times \text{bytes} + BK \times BN \times \text{bytes} \le$ 共享内存上限。

本机 RTX 5070：共享内存/block 最大 48 KB。FP32 下常见选择 $BM=BN=128, BK=8$：$(128\cdot8 + 8\cdot128)\cdot4 = 8$ KB，宽裕。还需保证 $BM \times BN$ 线程 $\le 1024$（block 上限），故常 $BM=BN=32$ 配 1024 线程，或用 thread tile。

---

## 3. Thread Tile：让每个线程算一个小块

### 3.1 动机

若 block 有 $BM \times BN$ 个线程、每线程算 1 个元素，则 block 线程数 = $BM \times BN$，受 1024 限制，$BM=BN$ 最大 32。要算更大的 $BM \times BN$ block，就得让**每个线程算 $TM \times TN$ 个元素**：

```
block 线程数 = (BM/TM) × (BN/TN)
每线程算 C 的 TM×TN 小块
```

例如 $BM=BN=128, TM=TN=8$ → block 线程数 $16\times16=256$，每线程算 $8\times8=64$ 个元素。

### 3.2 好处

- block 能覆盖更大的 $C$ 子块（更多复用）。
- 每线程把部分和放在**寄存器**里（register tiling），连共享内存访问都减少。

---

## 4. Bank Conflict

### 4.1 共享内存的 32 bank

共享内存按地址交错分成 **32 个 bank**（对应 warp 的 32 线程）。连续 4 字节依次分到 bank 0,1,2,...,31,0,1,...

- warp 的 32 线程访问**不同 bank** → 一次并行完成（无冲突）。
- 多线程访问**同一 bank 的不同地址** → 串行化（bank conflict），延迟倍增。
- 访问**同一 bank 的同一地址** → 广播，无冲突。

### 4.2 常见冲突场景与消除

矩阵转置、列访问容易冲突。经典消解法：**padding**——给共享内存多加一列，错开地址：

```c
__shared__ float s[BM][BN + 1];   // +1 padding, 打破 bank 周期
```

> GEMM 分块时，$A$ 的列访问、$B$ 的行访问都要设计成无冲突模式。详见 `04-tiled-gemm.cu` 注释。

---

## 5. Register Tiling 与 Double Buffering

### 5.1 Register Tiling

thread tile 把每线程的部分和放在寄存器（`float acc[TM][TN]`），累加时只读共享内存、不写回。寄存器访问 ~1 cycle，比共享内存还快。代价：寄存器用量 = $TM \times TN$，会降低占用率（Ch04），需权衡。

### 5.2 Double Buffering（双缓冲）

分块的瓶颈之一是「等载入」：步骤 1-3（载入）和步骤 4（计算）串行。用**两份共享内存**乒乓交替：当前块计算时，后台预取下一块，让计算与访存**重叠**。

```
buffer 0: 载入 k 块    →  计算 k 块（同时载入 k+1 到 buffer 1）
buffer 1:                →  计算 k+1 块（同时载入 k+2 到 buffer 0）
```

GPU 的 `cp.async`（Ampere+）让这更高效——异步拷贝直接从全局到共享，不经过寄存器。

---

## 6. Tensor Core：硬件级矩阵乘累加

### 6.1 什么是 Tensor Core

普通 CUDA 核心做标量 FMA（$d = a \times b + c$）。**Tensor Core** 是专用单元，一次做**矩阵乘累加**：$D = A \times B + C$，其中 $A,B,C,D$ 是小矩阵（如 $16\times16$）。

- 速度：一条指令算 $16\times16\times16$ 矩阵乘，等效数百次 FMA。
- 精度：FP16 输入、FP32 累加（或 INT8、BF16、TF32、FP8）。
- 这正是 TPU 脉动阵列的 GPU 对应物（Ch08 会从硬件角度对比）。

> Tensor Core 自 Volta(2017) 引入后历经 Turing→Ampere→Hopper→Blackwell 五代演进（精度、指令、协作粒度、搬运机制四条主线）。本章只讲 Volta 风格 wmma（FP16/FP32），五代架构演进详见 [Ch13](13-tensor-core.md)。

### 6.2 `wmma` API

CUDA 提供 `nvcuda::wmma`（Warp Matrix Multiply Accumulate）让一个 warp 操作 Tensor Core：

```c
#include <mma.h>
using namespace nvcuda;
// fragment = Tensor Core 里的矩阵片段, 由一个 warp 共同持有
wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;

wmma::load_matrix_sync(a_frag, A_ptr, lda);   // 载入 A 子块
wmma::load_matrix_sync(b_frag, B_ptr, ldb);   // 载入 B 子块
wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);  // C = A*B + C  ★硬件矩阵乘
wmma::store_matrix_sync(C_ptr, c_frag, ldc, wmma::mem_row_major);
```

### 6.3 对齐要求

Tensor Core 的 fragment 是 $16\times16\times16$（或 $16\times8\times16$ 等），故：
- 矩阵维度最好是 16 的倍数（否则要 padding）。
- 一个 warp（32 线程）共同持有一个 fragment，不能跨 warp。

### 6.4 性能

FP16+Tensor Core 的峰值算力远高于 FP32 CUDA 核心（本机 RTX 5070 约 42 TFLOPS）。`05-tensor-core-gemm.cu` 用 wmma 实现分块 GEMM，应能比 FP32 tiled 版快数倍。

---

## 7. 性能阶梯与 cuBLAS 对比

本项目 `03/04/05-*.cu` 形成阶梯，对照 cuBLAS 上限：

| 版本 | 实测（RTX 5070, 1024³） | 说明 |
|------|------------------------|------|
| naive (Ch05) | ~2.1 TFLOPS (FP32) | memory bound, 无复用 |
| tiled (Ch06) | ~10-20 TFLOPS (FP32) | shared mem 复用 |
| Tensor Core | ~30-40 TFLOPS (FP16) | 硬件矩阵乘 |
| cuBLAS | 接近峰值 | 工程级优化上限 |

> 自写 GEMM 距 cuBLAS 仍有差距——cuBLAS 还做了自动调参、kernel 选择、流式调度等。但理解 tiled + Tensor Core 的原理，你就理解了 cuBLAS 的核心。

---

## 配套代码（三层索引）

| 层 | 文件 | 说明 |
|----|------|------|
| 🐍 Python 软件层 | `code/software/matmul_baselines.py` | CPU 对照基线 |
| ⚡ CUDA | `code/cuda/04-tiled-gemm.cu` | shared memory 分块 GEMM |
| ⚡ CUDA | `code/cuda/05-tensor-core-gemm.cu` | wmma Tensor Core GEMM (FP16) |

```bash
nvcc -arch=sm_120 -Xcompiler "/utf-8" -o tiled_gemm 04-tiled-gemm.cu && tiled_gemm
nvcc -arch=sm_120 -Xcompiler "/utf-8" -o tc_gemm 05-tensor-core-gemm.cu && tc_gemm   # sm_120 = RTX 5070
```

## 推荐阅读

- Volkov, *Better Performance at Lower Precision*（理解寄存器与精度的权衡）。
- NVIDIA *PTX ISA Manual*，`wmma`/`mma` 指令章节。
- Lei & Baten, *Fast GPU GEMM* 系列博客（分块、bank conflict 实战）。
- cuBLAS 文档（对照上限）。

## 思考题

1. **shared memory 分块大小 BM×BN×BK 如何选择？受什么约束？**
   *答：受共享内存容量（48KB/block）、block 线程上限（1024）、占用率权衡约束。常 BM=BN=128, BK=8 配 thread tile。*

2. **Tensor Core 一次算 16×16×16，为什么这对矩阵尺寸有对齐要求？**
   *答：fragment 固定 16 维，非 16 倍数的边角要 padding，否则 load/store 越界或低效。*

3. *进阶*：double buffering 为什么能把计算与访存重叠？它依赖什么硬件特性？（提示：SM 可同时执行 compute 与 memory op；`cp.async` 让搬运不经寄存器。）

4. *进阶*：Tensor Core 的「FP16 输入、FP32 累加」为什么对训练精度重要？（提示：避免低精度累加误差累积，详见 Ch10 混合精度。）

---

## 本章小结

- **shared memory 分块**让 block 线程共享 A、B 子块，消除重复全局访存，把 GEMM 从 memory bound 拉向 compute bound。
- **thread tile / register tiling** 让每线程算一个小块，部分和驻留寄存器，进一步降访存。
- **bank conflict** 是共享内存的性能陷阱，靠访问模式设计 + padding 消除。
- **double buffering** 让计算与载入重叠，隐藏访存延迟。
- **Tensor Core** 用 `wmma` 做硬件矩阵乘累加，FP16 下接近峰值算力——它是 GPU 上的「脉动阵列」对应物（Ch08 对比）。

阶段二（GPU 架构）结束。下一阶段我们跳出 GPU，设计面向 GEMM 的**专用加速器**——[Ch07](07-dataflow-paradigms.md) 讲数据流范式，[Ch08](08-systolic-principles.md) 实现脉动阵列。

---

> 📌 **导航**：[返回总览](../README.md) ｜ [学习路线图](../ROADMAP.md) ｜ [← Ch05](05-cuda-programming.md) ｜ [下一章 Ch07 →](07-dataflow-paradigms.md)
