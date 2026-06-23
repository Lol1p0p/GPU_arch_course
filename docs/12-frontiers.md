# Ch12 · 前沿话题：Transformer 专用结构、MoE 与片上网络

> **阶段**：阶段四·前沿 ｜ **预计学时**：3h ｜ **先修**：[Ch06](06-gpu-matmul.md), [Ch08](08-systolic-principles.md)
>
> **章节状态**：✅ 已填充

---

## 本章概要

展望方向。讨论面向 Transformer 的专用硬件结构、**FlashAttention** 的软硬件协同、**Mixture-of-Experts (MoE)** 的稀疏激活对加速器的影响、以及大规模 **chiplet** 架构中的**片上网络（NoC）**如何连接多个加速器 die。本章是综述与方向指引，把前 11 章的基础延伸到当前研究前沿。

## 学习目标

学完本章后，你应当能够：

1. 说清 Attention 为何「对 GEMM 友好又不完全友好」，瓶颈在哪。
2. 解释 FlashAttention 优化的是访存量而非计算量，理解分块化 softmax 的思想。
3. 描述 MoE 的稀疏激活如何改变加速器的负载均衡问题。
4. 说明 chiplet + NoC 为何成为大算力芯片的趋势。
5. 把握领域专用架构（DSA）的研究方向。

---

## 1. Attention 的计算结构：对 GEMM 友好又不完全友好

### 1.1 友好部分

[Ch00](00-introduction.md) 指出 Attention 的 $Q=XW_Q$ 等线性投影是 GEMM——这部分完美适合 [Ch06](06-gpu-matmul.md) 的 GPU GEMM 与 [Ch08](08-systolic-principles.md) 的脉动阵列。

### 1.2 不友好部分：softmax + 中间矩阵

$S = QK^\top$（GEMM），但接着 $\mathrm{softmax}(S)$（逐行归约，memory bound），再 $\times V$（又一 GEMM）。问题在 $S$：它是 $N \times N$（序列长度的平方），**随上下文增长爆炸**，要写回 HBM 再读——巨大的中间张量搬运。

> 标准 Attention 是 $O(N^2)$ 访存与计算，长序列下 $S$ 矩阵成为瓶颈。这正是 FlashAttention 要解决的。

---

## 2. FlashAttention：分块化 softmax 的软硬件协同

### 2.1 核心思想

Dao (2022) 的 FlashAttention 不减少 Attention 的**计算量**（仍是 $O(N^2)$ FLOP），而是**大幅减少访存**——把 $S$、softmax 中间结果留在 SRAM/共享内存里，**不落 HBM**。

### 2.2 分块 softmax 的难点

softmax 需要先求每行最大值（归约）、再指数、再归一化——这要**两遍扫描**整行。分块时，后面的块可能改变前面的最大值，需要「在线」更新（rescaling）。

FlashAttention 用**分块 + 在线 softmax**：逐块计算 $Q_i K_j^\top$，在共享内存里维护运行最大值与归一化因子，块间增量更新，最终结果与标准 Attention 数学等价，但中间 $S$ 从不落 HBM。

### 2.3 收益

- HBM 访存从 $O(N^2)$ 降到 $O(N^2 d / M)$（$M$ 为 SRAM 大小）→ 大幅 memory bound 缓解。
- 这正是 [Ch01](01-complexity-roofline.md) Roofline 的应用：把 Attention 从「带宽受限」拉向「计算受限」。

> FlashAttention 是「软硬件协同」的典范：不改硬件，靠算法适配存储层次，把 GPU 用满。体现了 [Ch03](03-compute-graph.md) 算子融合到极致——把多个算子融进一个 kernel，中间结果不出共享内存。

---

## 3. Mixture-of-Experts (MoE)：稀疏激活与动态路由

### 3.1 思想

MoE 把一个大 FFN 拆成多个「专家（expert）」子网络，每个 token 只激活其中 1-2 个专家。总参数量大（容量大），但每次前向只算一小部分 → **稀疏激活**。

### 3.2 对加速器的新挑战：负载均衡

- **动态路由**：每个 token 去哪个专家是运行时决定的，不规则 → [Ch08](08-systolic-principles.md) 规整脉动阵列不擅长（类似 [Ch11](11-sparsity.md) 非结构化稀疏的困境）。
- **负载不均**：若某专家被大量 token 选中、其他空闲，硬件利用率骤降。需要负载均衡策略（如容量因子、专家选择算法）。
- **通信开销**：多专家分布在不同 GPU/die 上，token 路由引入大量 all-to-all 通信。

> MoE 把「计算密集的 GEMM」变成「稀疏、动态、通信密集」的工作负载，对加速器设计提出新要求：更灵活的路由、更快的片间互连。

---

## 4. Chiplet 与片上网络（NoC）

### 4.1 为什么走向 chiplet

单 die 越做越大，良率下降、成本飙升、光刻面积受限。**Chiplet** 把大芯片拆成多个小 die 封装在一起（如多计算 die + I/O die），提升良率与可扩展性。

### 4.2 片上网络（NoC）

多 die / 多加速器 tile 间需要高速互连。**NoC（Network-on-Chip）** 用路由器网格代替总线，让数据在 die 间灵活路由。对 GEMM：
- 大 GEMM 分块到多 die 并行，NoC 传递边界数据（类似 [Ch06](06-gpu-matmul.md) 的分块，但跨 die）。
- 互连带宽成为新瓶颈——若 NoC 带宽不够，多 die 并行度受限。

> NoC 带宽与路由效率，是 chiplet 时代 GEMM 加速器的新设计维度，与 [Ch09](09-memory-system.md) 的「喂饱阵列」一脉相承——只不过现在是「喂饱多个 die」。

---

## 5. 领域专用架构（DSA）的未来

### 5.1 趋势

- **专用化**：从通用 GPU 到 Transformer 专用单元、MoE 路由硬件、稀疏专用通路。
- **异构集成**：CPU + GPU + NPU + 加速器 chiplet 通过 NoC 协同。
- **精度谱系**：FP8/INT4/MXINT 等更低精度格式持续涌现（[Ch10](10-quantization.md)）。
- **稀疏硬件**：从 2:4 权重稀疏（[Ch11](11-sparsity.md)）到动态激活稀疏、MoE 稀疏路由。

### 5.2 贯穿全项目的线索

回顾本项目：从 [Ch00](00-introduction.md)「GEMM 是核心」到 Ch12，一条主线——**围绕 GEMM 的数据移动与精度/稀疏权衡**——贯穿了软件优化、GPU 架构、脉动阵列、量化、稀疏、Transformer。掌握这条主线，你就掌握了现代 AI 硬件的设计哲学。

---

## 推荐阅读

- Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention*（2022）。
- Shazeer et al., *Outrageously Large Neural Networks: The Sparsely-Gated MoE Layer*（2017）。
- Fedus et al., *Switch Transformers*（2021）—— MoE 工程化。
- Hennessy & Patterson，领域专用架构与未来章节。
- *Chiplet* 与 2.5D/3D 封装综述（UCIe 标准等）。

## 思考题

1. **FlashAttention 优化的是 Attention 的计算量还是访存量？**
   *答：访存量。计算量仍是 $O(N^2)$，但通过分块 + 在线 softmax，把中间矩阵 S 留在 SRAM 不落 HBM，大幅降低 HBM 访存，从 memory bound 拉向 compute bound。*

2. **MoE 的稀疏激活给加速器的「负载均衡」带来什么新挑战？**
   *答：路由动态不规则，专家负载不均导致硬件利用率骤降；需容量因子/负载均衡算法；且多专家跨 die 分布引入大量 all-to-all 通信开销。规整脉动阵列不擅长这种动态稀疏。*

3. *进阶*：FlashAttention 的「在线 softmax」为什么数学上等价于标准 softmax？（提示：增量更新最大值与归一化因子，块间 rescale。）

4. *进阶*：若把 Attention 做进专用脉动阵列，最大的难点是什么？（提示：softmax 的逐行归约 + 动态长度 vs 脉动阵列的规整定长数据流。）

---

## 本章小结

- **Attention** 对 GEMM 友好（投影），但 softmax 中间矩阵 $S$ 是 $O(N^2)$ 访存瓶颈。
- **FlashAttention** 用分块 + 在线 softmax 把 $S$ 留在片上，优化访存量而非计算量——软硬件协同典范。
- **MoE** 稀疏激活带来动态路由、负载不均、通信密集的新挑战。
- **Chiplet + NoC** 是大算力芯片趋势，互连带宽成新设计维度。
- 一条主线贯穿全项目：**围绕 GEMM 的数据移动与精度/稀疏权衡**。

---

## 全项目结语

恭喜走完主线 13 章。从「为什么 GEMM 是 AI 算力核心」，到软件优化、GPU 架构、脉动阵列加速器、量化稀疏、Transformer 前沿——你现在拥有了从算法到硬件、从概念到代码的全栈视角。这套思维框架，适用于理解任何现代 AI 计算系统。继续探索的方向：读一篇 TPU/FlashAttention 原论文，或亲手优化一个 GEMM kernel 直到贴近 Roofline——那是把知识变成直觉的最好方式。

> 📎 **进阶延伸**：主线之后还有一章专题——[Ch13 · Tensor Core 演进](13-tensor-core.md)，把 [Ch06](06-gpu-matmul.md) 的 Tensor Core 黑盒与 [Ch08](08-systolic-principles.md) 的脉动阵列统一进「GEMM 专用结构」的光谱，逐代追踪 Volta→Blackwell 的精度、指令、协作粒度、搬运机制四条主线。

> 📌 **导航**：[返回总览](../README.md) ｜ [学习路线图](../ROADMAP.md) ｜ [← Ch11](11-sparsity.md) ｜ [下一章 Ch13 →](13-tensor-core.md)
