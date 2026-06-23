# Ch01 · 矩阵乘法的复杂度与 Roofline 模型

> **阶段**：阶段一·软件视角 ｜ **预计学时**：3h ｜ **先修**：[Ch00](00-introduction.md)
>
> **章节状态**：✅ 已填充

---

## 本章概要

用 FLOP 数与字节传输数把「矩阵乘法到底有多贵」量化。引入 **算术强度(Arithmetic Intensity)** 概念，画出 **Roofline 模型**，判断一个算子受限于计算还是访存。这是后续所有优化的「评判标尺」——没有它，你无法回答「这个优化有没有用」。

## 学习目标

学完本章后，你应当能够：

1. 推导 GEMM 的 FLOP 数（$2MNK$）和访存字节数（$O(MK + KN + MN)$）。
2. 计算任意算子的算术强度 $AI = \text{FLOPs} / \text{Bytes}$。
3. 给定一个硬件，画出它的 Roofline 模型，并标注峰值算力点与拐点。
4. 用 Roofline 判断一个算子是「compute bound」还是「memory bound」，从而决定优化方向。

---

## 1. GEMM 到底有多少计算量？

### 1.1 FLOP 计数：$2MNK$

对 $C = A \times B$，其中 $A$ 是 $M \times K$，$B$ 是 $K \times N$，$C$ 是 $M \times N$。

$C$ 的每个元素 $C_{ij}$ 是一次长度为 $K$ 的点积：

$$
C_{ij} = \sum_{k=0}^{K-1} A_{ik} \cdot B_{kj}
$$

这一项需要 $K$ 次乘法 + $(K-1)$ 次加法 $\approx 2K$ 次浮点运算（FLOP）。

$C$ 有 $M \times N$ 个元素，所以总 FLOP 数：

$$
\boxed{\text{FLOPs} = 2 \cdot M \cdot N \cdot K}
$$

**例子**：$4096 \times 4096 \times 4096$ 的 GEMM = $2 \times 4096^3 \approx 1.37 \times 10^{11}$ FLOPs = 137 GFLOPs。

> 约定：一次「乘+加」记为 2 FLOP（业界标准），有时也叫 1 FMA（fused multiply-add）。

### 1.2 访存量：为什么是 $O(MK + KN + MN)$ 而不是 $O(MNK)$？

直观上三重循环访问了 $M \times N \times K$ 次，但**数据是复用的**：

- $A$ 的每个元素 $A_{ik}$ 在算 $C$ 的整行（$N$ 个元素）时被复用 $N$ 次。
- $B$ 的每个元素 $B_{kj}$ 在算 $C$ 的整列（$M$ 个元素）时被复用 $M$ 次。

所以每个矩阵**只需从内存读取一次**（前提是能放在片上缓存里复用）：

$$
\boxed{\text{Bytes} \approx (M \cdot K + K \cdot N + M \cdot N) \times \text{每个元素字节数}}
$$

**例子**：FP32（4 字节）下，$4096^3$ GEMM 的访存 $\approx 3 \times 4096^2 \times 4 \approx 2 \times 10^8$ Bytes = 200 MB。

> **关键洞察**：FLOP 随尺寸是 $O(N^3)$ 增长，而访存只是 $O(N^2)$。**矩阵越大，每搬运一个字节能换来越多的计算**——这正是 GEMM 适合加速器的原因。

---

## 2. 算术强度（Arithmetic Intensity, AI）

### 2.1 定义

$$
\boxed{AI = \frac{\text{FLOPs}}{\text{Bytes}}}
$$

含义：**每搬运 1 字节数据，能做多少次浮点运算**。单位是 FLOP/Byte。

- $AI$ 高 → 计算密集（搬一次能算很久）→ 算力是瓶颈。
- $AI$ 低 → 访存密集（搬得多算得少）→ 带宽是瓶颈。

### 2.2 GEMM 的算术强度

把上面的 FLOP 和 Bytes 代入（忽略输出矩阵，近似 $M=N=K$）：

$$
AI_{\text{GEMM}} \approx \frac{2MNK}{(MK + KN) \cdot \text{bytes}} \approx \frac{2N \cdot K}{(K + K) \cdot \text{bytes}} = \frac{N}{\text{bytes}}
$$

更精确地，对 $N \times N \times N$ GEMM、FP32：

$$
AI \approx \frac{2N^3}{3N^2 \cdot 4} = \frac{N}{6} \text{ (FLOP/Byte)}
$$

- $N=64$：$AI \approx 10.7$ FLOP/Byte
- $N=4096$：$AI \approx 683$ FLOP/Byte

**矩阵越大，算术强度越高，越偏向计算 bound**。这就是为什么大 GEMM 是硬件的「甜点」。

### 2.3 对比：其他常见算子的算术强度

| 算子 | FLOPs | Bytes | $AI$ | 倾向 |
|------|-------|-------|------|------|
| 向量加法 $y = x + y$ | $2N$ | $2N \times \text{bytes}$ | $\approx 1/\text{bytes}$（FP32≈0.25） | **强 memory bound** |
| ReLU $y=\max(0,x)$ | $N$ | $2N \times \text{bytes}$ | $\approx 0.5/\text{bytes}$ | memory bound |
| 矩阵-向量乘 (GEMV) | $2N^2$ | $N^2 \times \text{bytes}$ | $2/\text{bytes}$（FP32≈0.5） | memory bound |
| **GEMM** ($N\times N$) | $2N^3$ | $3N^2 \times \text{bytes}$ | $N / (1.5\,\text{bytes})$ | $N$ 大时 **compute bound** |

> 这解释了为什么 GEMV（推理时 batch=1）很慢——它 memory bound，算力根本用不满。而训练时 batch 大，退化成 GEMM，算力才能榨干。

---

## 3. Roofline 模型

### 3.1 直觉

一个算子能跑多快？它受**两个上限**约束：

1. **算力上限**：芯片每秒最多算 $\pi$ FLOPs（峰值算力）。
2. **带宽上限**：芯片每秒最多搬 $\beta$ Bytes（峰值带宽）。

实际性能（可达 FLOPs）$= \min(\pi,\ AI \cdot \beta)$。

### 3.2 模型公式

$$
\boxed{\text{Attainable FLOPs/s} = \min\!\left(\ \pi,\ \ AI \times \beta\ \right)}
$$

- $\pi$ = 峰值算力（FLOP/s），是一条**水平线**（算力天花板）。
- $AI \times \beta$ = 带宽能支撑的算力，是一条**斜率为 $\beta$ 的斜线**（对数坐标下斜率为 1）。

两条线交于「**拐点（Ridge Point）**」：

$$
AI^* = \frac{\pi}{\beta}
$$

- 算子的 $AI < AI^*$：落在斜线段，**memory bound**（带宽不够）。
- 算子的 $AI > AI^*$：落在水平段，**compute bound**（算力不够）。

### 3.3 一个具体例子：RTX 5070（本项目测试机）

```
峰值算力 π (FP16, 含 Tensor Core):  ~  42 TFLOP/s  = 4.2e13 FLOP/s
峰值带宽 β (GDDR7):                 ~  640 GB/s    = 6.4e11 Byte/s
拐点 AI* = π / β                    ≈  65 FLOP/Byte
```

意思是：**只有当算子每搬 1 字节能做 65 次以上运算时，才能用满这块卡的算力**。否则瓶颈在带宽。

> GEMM ($N=4096$, FP16)：$AI \approx \frac{N}{1.5 \times 2} \approx 1365 \gg 65$ → **compute bound**，能用满。
> GEMV：$AI \approx 1$ → 远小于 65 → **memory bound**，算力闲置 65×。

---

## 4. 用 Roofline 判断瓶颈

### 4.1 决策树

```
              你的算子算术强度 AI
                     │
        ┌────────────┴────────────┐
        ▼                         ▼
   AI < AI* (拐点)           AI > AI* (拐点)
   memory bound              compute bound
        │                         │
   优化方向：                  优化方向：
   减少搬运、复用数据          提高精度/用更多算力
   (分块、融合、低精度存储)    (Tensor Core、降低精度计算)
```

### 4.2 把它用回到 Ch00 的性能阶梯

Ch00 的 `matmul_baselines.py` 跑出了：

| 版本 | GFLOPS |
|------|--------|
| naive_ijk | 0.076 |
| numpy @ | 58.8 |

CPU 的 Roofline（如 $\pi \approx 500$ GFLOPS，$\beta \approx 50$ GB/s，拐点 $\approx 10$）告诉我们 $N=128$ 的 GEMM 算术强度 $\approx 128/6 \approx 21$，本应 compute bound。但 `naive_ijk` 只跑到 0.076 GFLOPS——**它远在 Roofline 之下**。

> **为什么 naive 版离 Roofline 这么远？** 因为 Roofline 是「理论上限」，假设你已做到完美复用。naive 版不仅没复用（每次都重新索引），还背着 Python 解释器的巨大开销。Ch02 要做的，就是把代码从「Roofline 之下很远」一路抬到「贴近 Roofline」。

### 4.3 配套代码：画出你机器的 Roofline

```bash
python benchmarks/roofline.py
```

它画出一张图：横轴算术强度，纵轴可达算力，并标注常见算子（GEMM/GEMV/ReLU）的位置。你可以改脚本里的 $\pi, \beta$ 参数适配你的硬件。

---

## 推荐阅读

- Williams, Waterman, Patterson (2009), *Roofline: An Insightful Visual Performance Model for Multicore Architectures*, CACM. —— Roofline 模型的原始论文，必读。
- Ofenbeck et al. (2017), *Applying the Roofline Model*。 —— 如何严谨地应用 Roofline。
- Hennessy & Patterson，附录中关于性能度量的章节。

## 思考题

1. **对 4096×4096 FP16 矩阵乘法，算术强度是多少？落在 RTX 5070 Roofline 的哪一段？**
   *答：$AI \approx N/(1.5 \times 2) \approx 1365$ FLOP/Byte，远大于拐点 65，所以是 compute bound，理论上能用满 Tensor Core 算力。*

2. **如果把矩阵从 FP32 降到 INT8，Roofline 上算子的点会怎样移动？为什么？**
   *答：Bytes 减半（INT8=1 字节 vs FP32=4 字节），所以 $AI$ 变为 4 倍（向右移）；同时 $\pi$ 也增大（INT8 算力高于 FP32）。点向右上移，更可能 compute bound，且绝对性能更高。这是 Ch10 量化的动机。*

3. *进阶*：为什么推理（batch=1）几乎总是 memory bound，而训练（大 batch）能接近 compute bound？用算术强度解释。

---

## 本章小结

- GEMM 的计算量是 $2MNK$，访存量是 $O(MN+MK+KN)$，**复用**让访存远低于朴素估计。
- **算术强度** $AI = \text{FLOPs}/\text{Bytes}$ 衡量「每字节能换多少计算」。
- **Roofline 模型**：可达性能 $= \min(\pi,\ AI \cdot \beta)$，拐点 $AI^* = \pi/\beta$。
- $AI < AI^*$ → memory bound（优化搬运）；$AI > AI^*$ → compute bound（优化算力）。
- Roofline 是全项目的标尺：Ch02 抬升代码接近 Roofline，Ch06/Ch08 把它推到 Roofline 顶端。

下一章 [Ch02](02-software-optimization.md)，我们动手把 Ch00 的朴素 GEMM 一路优化，让它从「Roofline 之下」爬到「贴近 Roofline」。

---

> 📌 **导航**：[返回总览](../README.md) ｜ [学习路线图](../ROADMAP.md) ｜ [← Ch00](00-introduction.md) ｜ [下一章 Ch02 →](02-software-optimization.md)
