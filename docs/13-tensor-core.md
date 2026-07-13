# Ch13 · Tensor Core：从 Volta 到 Blackwell 的矩阵乘单元演进

> **阶段**：阶段五·进阶专题 ｜ **预计学时**：4h ｜ **先修**：[Ch06](06-gpu-matmul.md), [Ch08](08-systolic-principles.md), [Ch10](10-quantization.md), [Ch11](11-sparsity.md)
>
> **章节状态**：✅ 已填充

---

## 本章概要

[Ch06](06-gpu-matmul.md) 我们用 `wmma` 调用了一次 Tensor Core，把它当作「FP16 进、FP32 出的黑盒」。本章把黑盒打开：从 **Volta（2017）第一代 Tensor Core** 讲起，逐代追踪 NVIDIA 的矩阵乘单元在**精度谱系、指令形态、协作粒度、搬运机制**四个维度上的技术演进——Turing 引入 INT8、Ampere 引入 TF32 与 2:4 稀疏、Hopper 用 WGMMA+TMA 重写数据通路、Blackwell 把精度推到 FP4。最后用 [Ch08](08-systolic-principles.md) 的脉动阵列视角统一它：**Tensor Core 本质是一颗可编程、参数化的微型脉动阵列**。

## 学习目标

学完本章后，你应当能够：

1. 复述 Volta → Turing → Ampere → Hopper → Blackwell 五代 Tensor Core 各自的关键创新。
2. 说清 `wmma` → `mma.sync` → WGMMA 三代指令形态解决了什么瓶颈（发射开销 / 协作粒度 / 访存解耦）。
3. 解释 TF32 为何对训练「零代码改动」友好，BF16 为何取代 FP16。
4. 用 [Ch08](08-systolic-principles.md) 的 PE 与 wavefront 语言描述一条 `mma` 指令在硬件内部发生了什么。
5. 把 Tensor Core 与 TPU 脉动阵列放进同一张对比表，讲清「可编程参数化小块」vs「固定大阵列」的取舍。

---

## 1. 回顾：为什么 CUDA Core 不够

[Ch06](06-gpu-matmul.md) 开篇给出过性能阶梯：naive FP32 GEMM 只跑到 ~2 TFLOPS，tiled ~10–20 TFLOPS，而 RTX 5070 的 FP32 峰值约 40+ TFLOPS。即使用尽 shared memory 分块与 register tiling，**FP32 CUDA Core 的标量 FMA** 仍是天花板——因为每个 CUDA Core 一拍只算一个 $d=a\cdot b+c$。

要进一步跃迁，只有一条路：**让一个执行单元一拍算多个乘加**。把 GEMM 的「规整小矩阵乘累加」做成专用硬件——这就是 Tensor Core 的设计动机。它不是更快的 CUDA Core，而是**一种全新的、面向矩阵的执行单元**。

> 这与 [Ch08](08-systolic-principles.md) TPU 的思路同源：通用标量核不适合 GEMM，必须为它造专用结构。区别在于 TPU 选择「焊死大阵列」，Tensor Core 选择「可编程小块」（见 §9）。

---

## 2. Volta（V100, 2017）：第一代 Tensor Core

### 2.1 设计动机

2017 年深度学习训练全面转向 FP16（Micikevicius 混合精度训练同年发表，见 [Ch10](10-quantization.md) §3）。FP16 乘法器面积约为 FP32 的 1/4，同样芯片面积能塞 4 倍算力——但通用 CUDA Core 仍按 FP32 配置，浪费了这 4 倍潜力。Volta 的回答：**专门加一组 FP16 矩阵乘单元**。

### 2.2 实现

- 每个 SM 含 **8 个 Tensor Core**（与 64 个 FP32 CUDA Core 并存，详见 [Ch04](04-gpu-architecture.md) §3.1）。
- 每个 TC 一拍执行 $D = A \times B + C$，其中 $A,B$ 是 $16\times16$ 的 **FP16** 矩阵，$C,D$ 是 $16\times16$ 的 **FP32** 矩阵（FP16 输入、FP32 累加，正是混合精度训练要的）。
- 一个 **warp（32 线程）协作**完成一次 $16\times16\times16$ 乘累加——fragment 的数据分布在 32 个线程间。

### 2.3 wmma API

CUDA 暴露的高层接口 `nvcuda::wmma`，[Ch06](06-gpu-matmul.md) §6.2 已用过：

```c
wmma::fragment<wmma::matrix_a, 16,16,16, __half, row_major> a_frag;
wmma::load_matrix_sync(a_frag, A_ptr, lda);   // 整个 warp 协作载入
wmma::mma_sync(c_frag, a_frag, b_frag, c_frag); // 硬件矩阵乘
```

> wmma 是「warp 级、形状固定、自动分发」的抽象。它隐藏了 fragment 在 32 线程间的具体分布，方便但**形状被锁死**在 16×16×16 等少数几种。这个限制正是 Turing/Ampere 要松绑的。

---

## 3. Turing（T4 / RTX 20, 2018）：推理与 INT8

### 3.1 推理成为新战场

训练用 FP16/BF16，但**推理**（部署）对精度更宽容（[Ch10](10-quantization.md) §2）：权重固定、不更新，INT8 甚至 INT4 即可。Turing 首次为推理引入 **INT8/INT4 Tensor Core**。

### 3.2 关键变化

| 维度 | Volta | Turing 新增 |
|------|-------|------------|
| 精度 | FP16 | + **INT8 / INT4**（INT8 输入、INT32 累加） |
| 形状 | 16×16×16 | + 非方阵 m16n8k16 等 |
| 定位 | 训练 | 训练 + **推理** |

INT8 TC 一拍能算的元素数是 FP16 的 2 倍（位宽减半）→ **同等面积算力翻倍**。这正是 [Ch10](10-quantization.md) §1.2 算力阶梯里 INT8 ~32× 的来源之一。

> **配套代码**：`code/cuda/07-tensor-core-int8.cu` 用 wmma 的 INT8 fragment 实现 INT8 GEMM，结构与 `05-tensor-core-gemm.cu`（FP16）一一对应，便于对比精度演进带来的吞吐差。

### 3.3 与 CUDA Core 的再平衡

Turing 起，SM 内 FP32 Core / INT Core / Tensor Core 是**三套独立单元**，可同拍发射。这意味着一个 SM 里既能源源不断做标量整数（地址计算、控制流），又能同时跑 Tensor Core 矩阵乘——**指令级并行被硬件白送**。

---

## 4. Ampere（A100, 2020）：TF32、BF16 与结构化稀疏

Ampere 是 Tensor Core 演进的**分水岭**——三项创新都直击训练痛点。

### 4.1 TF32：训练零代码改动

问题：训练代码写的是 FP32，但 FP32 Tensor Core 不存在（太贵）。Ampere 的解法是 **TF32（Tensor Float 32）**：

```
FP32:  1 | 8 指数 | 23 尾数
TF32:  1 | 8 指数 | 10 尾数   ← 与 FP16 同尾数, 但保留 FP32 的指数(动态范围)
```

TF32 在 Tensor Core 内部把 FP32 输入**截断尾数**到 10 位再相乘，对外仍呈现 FP32 接口。**训练代码不改一行**，FP32 矩阵乘自动走 TF32 路径，拿到接近 FP16 的吞吐（[Ch10](10-quantization.md) 算力阶梯里 TF32 ~8×）。

> TF32 是「精度换吞吐」最优雅的设计：用户无感，因为指数位没动（动态范围 = FP32），只是尾数少了几位——对 SGD 类更新几乎无损。

### 4.2 BF16

Ampere TC 也支持 BF16（[Ch10](10-quantization.md) §4）。BF16 指数位 8 = FP32 动态范围，**无需 loss scaling** 即可训练，逐渐取代 FP16 成训练主力精度。

### 4.3 2:4 结构化稀疏 Tensor Core

Ampere TC 支持 **2:4 稀疏**：权重矩阵按每 4 个元素恰好 2 个非零压缩存储，硬件解码后**同样周期算 2 倍有效元素 → 2× 吞吐**。详见 [Ch11](11-sparsity.md) §4–5（稀疏 TC 正是自 Ampere 引入）。

### 4.4 mma.sync：把 wmma 的「黑盒」打开

wmma 形状固定、分布隐藏。Ampere 起，PTX 暴露了更底层的 **`mma.sync`** 指令：

```ptx
mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {d0,...,d3}, {a0,a1,...}, {b0,b1}, {c0,...,c3};
```

- 形状参数化（m16n8k8 等多种），程序员可显式选。
- 操作数分布**显式**写在寄存器列表里，程序员能精细控制哪些数据放哪个线程的哪个寄存器。
- 代价：要手算 fragment 分布，编程负担大——但它解锁了 wmma 做不到的形状与精度组合（TF32、BF16、稀疏都要靠它）。

> wmma 仍是「方便的高层 API」，mma.sync 是「灵活的底层指令」。现代高性能库（cuBLAS、CUTLASS）底层多走 mma.sync 或更低的 SASS。

---

## 5. Hopper（H100, 2022）：WGMMA 与 TMA

Hopper 对 GEMM 数据通路的改造，是五代里**最深刻的一次**。

### 5.1 瓶颈：mma.sync 的发射开销

mma.sync 虽灵活，但每次发射都是「warp 内 32 线程同步 + 显式载入操作数到寄存器 + 发射 mma」。当块变大（Transformer 的 $d_\text{model}$ = 4096+），**指令发射与寄存器搬运本身成为瓶颈**——TC 算得快，但喂不饱。

### 5.2 WGMMA：warp group 协作

Hopper 引入 **WGMMA（Warp Group MMA）**：把协作单位从 1 个 warp（32 线程）扩大到 **1 个 warp group（4 个 warp = 128 线程）**，一次算 $m64\times n128\times k16$ 这样的大块。

- 大块摊薄了「每元素发射开销」——同样的同步成本算 8 倍数据。
- 操作数**直接从共享内存消费**，不必先搬到寄存器再喂 TC（省一轮搬运）。

### 5.3 TMA：搬运与计算解耦

配合 WGMMA 的是 **TMA（Tensor Memory Accelerator）**：一条异步指令把多维张量块从全局内存**直接搬到共享内存**，不经寄存器（回链 [Ch09](09-memory-system.md) §双缓冲，TMA 是其硬件级实现）。

```
旧管线 (Ampere):  全局 → 寄存器(ldg) → 共享(sts) → 寄存器(lds) → mma
新管线 (Hopper):  全局 →[TMA]→ 共享 ─────────────────[WGMMA]──→ TC
```

搬运（TMA）与计算（WGMMA）彻底解耦，可以**真正重叠**——这正是 [Ch06](06-gpu-matmul.md) §5.2 double buffering 想要的极致形态。

### 5.4 FP8 与 Transformer Engine

Hopper 首次引入 **FP8**（1 符号 + 4/5 指数 + 3/2 尾数，见 [Ch10](10-quantization.md) §1.3），算力再翻倍。并配套 **Transformer Engine** 软件栈，自动在 FP8/FP16/BF16 间按层切换——大模型训练吞吐的关键。

---

## 6. Blackwell（B200 / RTX 50, 2024）：FP4 与第二代 TE

### 6.1 精度下探到 FP4

Blackwell 把 Tensor Core 精度推到 **FP4**（4 位浮点）和**第二代 FP8**（E4M3/E5M2 微调）。同样面积下，FP4 算力是 FP8 的 2 倍、FP16 的 8 倍——前提是量化算法能保住精度（block-scaled FP4 等）。

### 6.2 本机即 Blackwell

> 本项目 `tools/check_env.py` 检测到的 **RTX 5070 就是 Blackwell 架构（sm_120）**。你跑 `05-tensor-core-gemm.cu` 和本章的 `07-tensor-core-int8.cu` 时，背后正是 Blackwell Tensor Core——它兼容从 Volta wmma 到 Hopper WGMMA 的全部指令形态（向下兼容是 NVIDIA 演进的一贯原则）。

### 6.3 第二代 Transformer Engine + NVLink

Blackwell 配第二代 TE，支持 per-block 缩放因子（blockwise scaling）让 FP4 精度可用；并通过 **NVLink** 把两颗 B200 互连成一个逻辑 GPU——这已超出单 TC 范畴，进入 [Ch12](12-frontiers.md) 的 chiplet/互连话题。

---

## 7. 五代技术路线对比表

| 架构 | 年份 | 代表卡 | 新增精度 | 指令形态 | 关键创新 | 相对算力(FP16基准) |
|------|:---:|------|---------|---------|---------|:---:|
| **Volta** | 2017 | V100 | FP16 | `wmma` | 首代 TC，FP16×FP16+FP32 累加 | 1× |
| **Turing** | 2018 | T4/RTX20 | INT8/INT4 | `wmma` | 推理专用，三套独立单元 | ~2×(INT8) |
| **Ampere** | 2020 | A100 | TF32/BF16 | `mma.sync` | TF32 零代码改动、2:4 稀疏 | ~8×(TF32) |
| **Hopper** | 2022 | H100 | FP8 | WGMMA | warp group 协作、TMA 解耦 | ~16×(FP8) |
| **Blackwell** | 2024 | B200/RTX50 | FP4 | WGMMA+ | block-scaled FP4、二代 TE | ~32×(FP4) |

**四条演进主线**（贯穿全表）：
1. **精度谱系**：FP16 → +INT8 → +TF32/BF16 → +FP8 → +FP4。
2. **指令形态**：wmma（固定高层）→ mma.sync（灵活底层）→ WGMMA（大块协作）。
3. **协作粒度**：warp(32) → warp(32) → warp group(128)。
4. **搬运机制**：寄存器中转 → 寄存器中转 → **TMA 直达共享内存**。

---

## 8. 微观：一条 mma 在硬件里发生了什么

把镜头拉近到单条 `mma` 指令的执行。一个 warp 的 32 线程**并不是各自独立算**，而是协作完成一个小矩阵乘——这与 [Ch08](08-systolic-principles.md) 的脉动阵列惊人地相似。

```
warp 持有的 fragment (以 16×16 FP16 为例):
  A 的 16×16 = 256 个元素, 分布在 32 线程, 每线程 8 个
  B 的 16×16 = 256 个元素, 分布在 32 线程, 每线程 8 个
  C 的 16×16 = 256 个 FP32 累加器, 分布在 32 线程, 每线程 8 个

一条 mma_sync 执行时:
  TC 内部把 A、B 的元素按固定数据通路送入乘法器阵列
  部分和在 TC 内部累加(不落寄存器堆/不落 DRAM)
  结果按分布规则写回各线程的累加器寄存器
```

关键洞察：
- **数据复用靠硬件通路**：A 的一行被该行所有列的乘法复用、B 的一列被该列所有行的乘法复用——这正是 [Ch07](07-dataflow-paradigms.md) OS 数据流「A 行流、B 列流」的微缩版。
- **累加在 TC 内部**：部分和不落 DRAM、甚至不落 warp 可见的寄存器堆，只在 TC 内部累加——对应 [Ch08](08-systolic-principles.md) PE 本地累加器。
- **规整波形**：TC 内部乘法器阵列按固定节拍工作，类似 wavefront 对角线扫过。

> 一条 mma，就是 [Ch08](08-systolic-principles.md) 一个 $16\times16$ 脉动子阵列在**一拍内**的快照。

---

## 9. 与脉动阵列的统一视角

把三代 GEMM 硬件放进同一张表（扩展 [Ch08](08-systolic-principles.md) §6 的对比）：

| 维度 | TPU v1 脉动阵列 | Volta Tensor Core | Hopper Tensor Core |
|------|----------------|------------------|-------------------|
| 阵列规模 | 固定 256×256 | 参数化 16×16×16 | 参数化 64×128×16 |
| 数据流 | Output Stationary（焊死） | OS 微缩（可编程触发） | OS 微缩 + TMA 喂数据 |
| 可编程性 | 几乎不可编程（只能灌 GEMM） | wmma / mma.sync 指令 | WGMMA 指令 + 异步 TMA |
| 协作单位 | 整个阵列 | 1 warp (32 线程) | 1 warp group (128 线程) |
| 灵活度 | 低（专为 GEMM） | 高（形状/精度可选） | 极高（大块 + 异步） |
| 算力密度 | 极高 | 高 | 极高 |

**统一视角**：

> Tensor Core 本质是一颗**可编程、参数化、warp 协作的微型脉动阵列**。TPU 把阵列做大做死（256×256 固定，换极致密度），Tensor Core 把阵列做小做活（16×16 起步，形状精度可选，嵌入可编程 GPU 流水线）。两者是「GEMM 专用结构」光谱的两端——[Ch08](08-systolic-principles.md) 讲透了固定端，本章补全了可编程端。

这条统一线索，把本项目从 [Ch00](00-introduction.md)「为什么 GEMM 是核心」、[Ch06](06-gpu-matmul.md)「GPU 怎么算 GEMM」、[Ch08](08-systolic-principles.md)「脉动阵列怎么算 GEMM」，一直延伸到「这两条路为何殊途同归」。

---

## 配套代码

| 层 | 文件 | 说明 |
|----|------|------|
| ⚡ CUDA | [code/cuda/05-tensor-core-gemm.cu](../code/cuda/05-tensor-core-gemm.cu) | Volta 风格 wmma，FP16 输入/FP32 累加（[Ch06](06-gpu-matmul.md)） |
| ⚡ CUDA | [code/cuda/07-tensor-core-int8.cu](../code/cuda/07-tensor-core-int8.cu) | **本章新增**：Turing 风格 INT8 TC，对照 05 看精度演进 |

```bash
# 对照运行: 同样 1024³, INT8 应比 FP16 更快(位宽减半)
nvcc -arch=sm_120 -Xcompiler "/utf-8" -o tc_gemm  05-tensor-core-gemm.cu && tc_gemm
nvcc -arch=sm_120 -Xcompiler "/utf-8" -o tc_int8  07-tensor-core-int8.cu && tc_int8   # sm_120 = RTX 5070 (Blackwell)
```

> 没有 Tensor Core 的卡（compute capability < 7.0）跑不了——把它当阅读材料，对照 §3–§5 的精度/指令演进理解即可。

## 推荐阅读

- NVIDIA *Volta Architecture Whitepaper*（2017）—— 第一代 TC 设计。
- NVIDIA *Ampere Architecture Whitepaper*（2020）—— TF32 / 2:4 稀疏。
- NVIDIA *Hopper Architecture Whitepaper* + *PTX ISA* 的 `wgmma` / `cp.async.bulk`（TMA）章节。
- NVIDIA *Blackwell Architecture Whitepaper*（2024）—— FP4 / block-scaled。
- Krishnadev N. 等，*Dissecting the NVIDIA Turing/Turing/Hopper Tensor Core* 系列博客（AnandTech / Chipwick）—— 微观结构图。
- CUTLASS 库文档 —— 工业级 wmma/mma.sync/WGMMA 用法对照。

## 思考题

1. **wmma → mma.sync → WGMMA，三代指令形态分别解决了什么瓶颈？**
   *答：wmma 形状固定、分布隐藏（易用但不灵活）；mma.sync 形状参数化、分布显式（灵活但要手算分布，解锁 TF32/BF16/稀疏）；WGMMA 扩大到 warp group(128 线程)、操作数直接从共享内存消费（摊薄发射开销、解开搬运瓶颈）。*

2. **TF32 为什么对训练「零代码改动」友好？**
   *答：TF32 保留 FP32 的 8 位指数（动态范围一致），只截断尾数到 10 位；对外仍是 FP32 接口，FP32 代码不改一行即自动走 TF32 路径。尾数精度损失对 SGD 更新几乎无感。*

3. *进阶*：TMA + WGMMA 为什么能把搬运与计算真正重叠？它依赖什么前提？（提示：TMA 异步、不经寄存器；WGMMA 直接从共享内存消费。前提是共享内存有双缓冲、且编译器/程序员能排好 async 序列。）

4. *进阶*：若把 TPU v1 的 256×256 阵列「拆成 256 个 16×16 子阵列、做成可编程 Tensor Core」，会得到什么、失去什么？（提示：得到灵活度（形状/精度/稀疏可选、可嵌入 GPU 流水线）；失去固定大阵列的极致算力密度与控制极简——这正是 TPU 与 GPU 路线分叉的根源。）

---

## 本章小结

- **Volta**（2017）首代 TC：FP16×FP16+FP32 累加，warma API，warp 协作，$16\times16\times16$。
- **Turing**（2018）加 INT8/INT4 推理精度，三套独立单元同拍发射。
- **Ampere**（2020）分水岭：TF32（零代码改动）、BF16、2:4 稀疏、mma.sync 暴露底层。
- **Hopper**（2022）重写数据通路：WGMMA（warp group 大块）+ TMA（异步直达共享内存）+ FP8。
- **Blackwell**（2024）精度到 FP4、二代 TE；本机 RTX 5070 即此代。
- 四条主线：精度谱系扩展、指令形态下沉、协作粒度扩大、搬运与计算解耦。
- **统一视角**：Tensor Core = 可编程、参数化、warp 协作的微型脉动阵列；与 TPU 固定大阵列是「GEMM 专用结构」光谱的两端。

本章是全项目的「收官延伸」——把 [Ch06](06-gpu-matmul.md) 的黑盒 TC、[Ch08](08-systolic-principles.md) 的脉动阵列、[Ch10](10-quantization.md) 的精度谱、[Ch11](11-sparsity.md) 的稀疏硬件，统一进「围绕 GEMM 的硬件演进」这一条主线。

---

> 📌 **导航**：[返回总览](../README.md) ｜ [学习路线图](../ROADMAP.md) ｜ [← Ch12](12-frontiers.md)
