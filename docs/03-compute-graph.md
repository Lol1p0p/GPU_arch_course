# Ch03 · 计算图优化：算子融合、布局与常量折叠

> **阶段**：阶段一·软件视角 ｜ **预计学时**：3h ｜ **先修**：[Ch02](02-software-optimization.md)
>
> **章节状态**：✅ 已填充

---

## 本章概要

从单个算子上升到**计算图**层面。讨论图级优化如何在算子落到硬件之前消除冗余：相邻算子融合（matmul+bias+ReLU）、布局转换（NHWC vs NCHW）、常量折叠、公共子表达式消除。这些是 XLA / TVM / PyTorch Inductor 等 AI 编译器的核心工作。

## 学习目标

学完本章后，你应当能够：

1. 把一个神经网络层表示成计算图（DAG），并区分「算子」「张量」「边」。
2. 解释算子融合为什么能减少访存（用 Ch01 的算术强度量化）。
3. 说出 NHWC 与 NCHW 的区别，以及为何 GPU 偏爱 channels-last。
4. 手写一个极简的算子融合器（本项目 `graph_fusion_demo.py`），量化融合前后的访存节省。

---

## 1. 计算图：把神经网络表示成 DAG

### 1.1 为什么要「图」

到目前为止我们都在看单个算子（一个 GEMM）。但一个神经网络是**几十上百个算子的序列**。编译器不能逐个优化——它要先看到「全局结构」，才能发现跨算子的优化机会。

**计算图（Computational Graph）** 把神经网络抽象成一个有向无环图（DAG）：

- **节点（node）**= 算子（matmul、add、relu、conv...）
- **边（edge）**= 张量（数据流），连接生产者与消费者

```
一个 MLP 层:   Y = ReLU(X @ W + b)

计算图:
   X ──┐
       ├──[matmul]──(T1)──┐
   W ──┘                   ├──[add]──(T2)──[relu]── Y
                       b ──┘
```

这里 `T1 = X@W`、`T2 = T1+b` 是**中间张量**——它们要被写出来，再被下一个算子读回去。

### 1.2 中间张量是性能杀手

用 Ch01 的算术强度看：`matmul` 后接 `add` 再接 `relu`，三个算子各跑一遍。`T1`（M×N 矩阵）要被**写一次 + 读一次**，`T2` 同理。这些中间读写全是带宽开销，却没贡献有用的计算。

> **这就是图优化的动机**：在算子落到硬件之前，重组图结构，消除这些冗余的中间搬运。

---

## 2. 算子融合（Kernel Fusion）

### 2.1 核心思想

把多个相邻算子**合并成一个算子**，让中间结果只存在于寄存器/cache 里，**不落回显存**。

```
未融合:                          融合后:
[matmul]→T1→[add]→T2→[relu]→Y    [matmul+bias+relu]→Y
   T1,T2 写入再读出显存             T1,T2 只在寄存器里流转，不落盘
```

### 2.2 量化：省了多少访存？

以 `Y = ReLU(X@W + b)`，$X$:$M\times K$，$W$:$K\times N$，$b$:$N$，$Y$:$M\times N$，FP32：

| | 未融合 | 融合后 |
|---|---|---|
| 访存（中间张量） | T1 读写 + T2 读写 = $4MN \times 4$ 字节 | 0 |
| 计算量 | 不变（$2MNK + MN + MN$） | 不变 |

省下的访存 $= 16MN$ 字节。对 $M=N=4096$：$16 \times 4096^2 \approx 268$ MB——**一次前向省 268 MB 的搬运**。

> 用 Roofline 的话说：融合把「memory bound 的逐元素 add/relu」并入「compute bound 的 matmul」，让它们的算术强度整体提高。

### 2.3 融合的边界：什么不能融

- **融合需要数据局部性**：必须能在一次 kernel 里完成「生产→消费」。如果中间张量被多个下游算子消费，或要跨 kernel 边界，就难融。
- **融合后 kernel 变大**：寄存器压力、编译复杂度上升，过度融合反而降速。编译器要做权衡。
- **可融合的典型**：逐元素算子（add/relu/scale）+ 归约（reduction）可以与前面的 GEMM/conv 融合；这是 XLA/Inductor 的日常。

### 2.4 配套代码

```bash
python code/software/graph_fusion_demo.py
```

它手写一个极简的图执行器，对比「三算子分开跑」与「融合成一次遍历」的访存量与耗时，亲眼看到融合省下的中间张量搬运。

---

## 3. 内存布局：NHWC vs NCHW

### 3.1 问题：数据怎么排

一个 4D 张量 `[N, C, H, W]`（batch、通道、高、宽）有两种主流物理布局：

- **NCHW**（channels-first）：通道维连续。Caffe、PyTorch 默认。
- **NHWC**（channels-last）：通道维在内层（最连续）。TensorFlow 默认，现代 GPU 偏爱。

```
NCHW:  [N][C][H][W]  —— 同一通道的像素连续
NHWC:  [N][H][W][C]  —— 同一像素的所有通道连续
```

### 3.2 为什么 GPU 偏爱 NHWC

卷积/GEMM 在最内层做「通道维的累加」。NHWC 让通道维连续，于是：

- 一个像素的 C 个通道值在内存里挨着 → 一次 cache line 读入多个通道 → 空间局部性好。
- 便于向量化：SIMD/Tensor Core 按通道并行。

NCHW 下，累加通道要跨步访问（每个通道隔 H×W 个元素），cache 不友好。

> **结论**：现代框架（PyTorch 2.x、XLA）都在把算子编译成 NHWC 友好的形式。布局不是小事——它决定了「同一个算子能不能用满带宽」。

### 3.3 行主序 vs 列主序（2D 版本）

对矩阵而言，这就是 Ch02 讨论的 row-major（C/NumPy）vs column-major（Fortran/MATLAB）。它直接决定哪种循环顺序快——**布局与循环顺序必须匹配**，否则 cache 惨剧。

---

## 4. 常量折叠与公共子表达式消除

### 4.1 常量折叠（Constant Folding）

如果计算图里有些输入在**编译期就已知**（如预训练权重、固定的偏置），编译器可以在编译时就算掉，不拖到运行时。

```
图里:  X ──[matmul]── 系数2 ──[scale]── Y      （系数2 是常量）
折叠:  把 W *= 2 预先算好 →  X ──[matmul(W')]── Y   （scale 算子消失）
```

省掉一个算子 + 一次中间张量。

### 4.2 公共子表达式消除（CSE）

如果同一个子表达式被算了两遍，复用结果：

```
图里:  a = X@W ;  b = X@W  （两处相同）
CSE:   a = X@W ;  b = a     （只算一次）
```

这在自动微分、重复结构里很常见。

### 4.3 死代码消除（DCE）

算出的结果没人用 → 删掉。简单但有效。

---

## 5. AI 编译器的优化 pass 简介

这些图优化不是手写的——它们由 **AI 编译器**自动完成。三大主流：

| 编译器 | 归属 | 核心能力 |
|--------|------|---------|
| **XLA** | Google/JAX/TensorFlow | 算子融合、布局优化、代码生成（HLO→LLVM/PTX） |
| **TVM** | Apache | AutoTVM/Ansor 自动调参、relay 图优化、多后端 |
| **Inductor** | PyTorch 2.x | TorchDynamo 捕获图 → Inductor 融合+生成 Triton/PTX |

它们的优化流程类似：
```
高层算子图 → [融合/布局/CSE/常量折叠等 pass] → 低层算子图 → [代码生成] → kernel
```

> 本项目的 `graph_fusion_demo.py` 是这个流程的**极简版**——只做融合 pass，让你看清「图优化在做什么」。真实的 XLA 要复杂得多，但核心思想一致。

---

## 配套代码（三层索引）

| 层 | 文件 | 说明 |
|----|------|------|
| 🐍 Python 软件层 | `code/software/graph_fusion_demo.py` | 手写极简图执行器 + 融合 pass，量化访存节省 |
| ⚡ CUDA | `code/cuda/fusion_example.cu`（Ch03 阶段填充） | 融合 vs 未融合 kernel 对比 |

## 推荐阅读

- XLA 概述文档（tensorflow.org/xla）—— 看官方怎么讲算子融合。
- Chen et al., *TVM: An Automated End-to-End Optimizing Compiler*（2018）。
- PyTorch 2.0 TorchDynamo + Inductor 博客 —— 现代图捕获与代码生成。
- Cyphers et al., *The Deep Learning Compiler: A Comprehensive Survey*（2020）。

## 思考题

1. **matmul → bias → ReLU 三步，融合成一个 kernel 省了什么？**
   *答：省掉 T1=X@W 和 T2=T1+b 两个中间张量的「写显存+读显存」。计算量不变，访存大幅减少，整体算术强度提高。*

2. **为什么深度学习框架偏爱 channels-last (NHWC) 布局？**
   *答：通道维在最内层 → 累加通道时内存连续 → cache 命中好、可向量化。GPU 的 Tensor Core 也按通道并行。*

3. *进阶*：常量折叠把 `Y = (X @ W) * 2` 变成 `Y = X @ (W*2)`，数学上等价吗？什么时候**不**等价？（提示：数值精度、溢出。）

4. *进阶*：为什么「融合」在推理（小 batch）时收益比训练（大 batch）更明显？（提示：小 batch 时 matmul 本身 memory bound，融合掉的中间张量占比更大。）

---

## 本章小结

- **计算图**把神经网络抽象成 DAG，让编译器看到全局结构。
- **算子融合**合并相邻算子，消除中间张量落盘——这是图优化收益最大的一项，可用算术强度量化。
- **布局**（NHWC/NCHW、行/列主序）决定 cache 与向量化效率，必须与循环顺序匹配。
- **常量折叠 / CSE / DCE** 是经典的编译期冗余消除。
- XLA / TVM / Inductor 把这些 pass 自动化，本项目 `graph_fusion_demo.py` 是其极简缩影。

阶段一（软件视角）到此结束。下一阶段我们打开 GPU 黑盒：[Ch04](04-gpu-architecture.md) 讲 GPU 微架构，[Ch05](05-cuda-programming.md) 写 CUDA，[Ch06](06-gpu-matmul.md) 把 GEMM 优化到 Tensor Core。

---

> 📌 **导航**：[返回总览](../README.md) ｜ [学习路线图](../ROADMAP.md) ｜ [← Ch02](02-software-optimization.md) ｜ [下一章 Ch04 →](04-gpu-architecture.md)
