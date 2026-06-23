# Ch02 · 软件层优化：循环重排、分块与向量化

> **阶段**：阶段一·软件视角 ｜ **预计学时**：4h ｜ **先修**：[Ch01](01-complexity-roofline.md)
>
> **章节状态**：✅ 已填充

---

## 本章概要

不改算法、只改实现，GEMM 性能能差出几个数量级。本章用纯 Python / NumPy 演示三重循环的六种排列（IJK / IKJ / ...）、为什么 IKJ 比 IJK 快、分块（tiling）如何提高 cache 命中、以及向量化（NumPy dot / SIMD）带来的跃升。建立「访存友好的代码」直觉。

## 学习目标

学完本章后，你应当能够：

1. 解释为什么三重循环的六种顺序性能差几个数量级，画出各自的访存模式。
2. 说清「空间局部性」与「时间局部性」如何决定 cache 命中率。
3. 用分块（tiling）把一个矩阵塞进 cache，并理解分块大小由什么硬件参数决定。
4. 跑通本项目软件层性能阶梯，看到从朴素版到 NumPy 的 1000× 加速。

---

## 1. 同一个 GEMM，六种循环顺序

### 1.1 三重循环的全部排列

$C = A \times B$（$A$:$M\times K$，$B$:$K\times N$，$C$:$M\times N$）的三重循环，外中内三层分别是 `i/j/k`，共有 $3! = 6$ 种顺序：

| 顺序 | 内层 | 代码骨架 |
|------|------|---------|
| IJK | `k` | `for i: for j: for k: C[i][j] += A[i][k]*B[k][j]` |
| IKJ | `j` | `for i: for k: for j: C[i][j] += A[i][k]*B[k][j]` |
| JIK | `k` | `for j: for i: for k: C[i][j] += A[i][k]*B[k][j]` |
| JKI | `i` | `for j: for k: for i: C[i][j] += A[i][k]*B[k][j]` |
| KIJ | `j` | `for k: for i: for j: C[i][j] += A[i][k]*B[k][j]` |
| KJI | `i` | `for k: for j: for i: C[i][j] += A[i][k]*B[k][j]` |

**数学上完全等价**，但性能天差地别。关键在**内层循环访问的是不是连续内存**。

### 1.2 为什么 IJK 最慢、IKJ 最快（行主序下）

NumPy 默认**行主序（row-major / C order）**：`B[k][j]` 沿 `j` 增大方向是连续的，沿 `k` 方向是跨步的。

**IJK 的内层是 `k`**：每步访问 `A[i][k]`（连续）和 `B[k][j]`（**跨步 N**，不连续！）。$B$ 的每个元素只命中一次就换行，cache 利用率极差。

**IKJ 的内层是 `j`**：每步访问 `B[k][j]`（**连续！**）。而且 `A[i][k]` 在整个内层循环里是常量，只需载入一次，对 $C[i][:]$ 整行做一次「标量乘向量加」。

```
IJK 内层(k)：        IKJ 内层(j)：
  A[i][0] B[0][j]      A[i][k] (常量) ─┐
  A[i][1] B[1][j]      B[k][0]─────────┐│
  A[i][2] B[2][j]      B[k][1]─────────┐││  连续！
  ...跨步访问 B ...     B[k][2]─────────┐│││
                         └─── C[i][0]   │││
                         └───── C[i][1] ││
                         └─────── C[i][2]│
```

> **结论（行主序下）**：让最内层循环沿**第二个下标**（`j`）走，保证内存连续访问。所以 **IKJ 和 KIJ 最快**，IJK 和 JIK 最慢。

### 1.3 实测：本项目 matmul_baselines.py 的结果

在 128×128×128、FP64 上实测（你的机器数字会变，但相对关系稳定）：

| 版本 | 耗时 | GFLOPS | 相对加速 |
|------|------|--------|---------|
| naive_ijk（纯 list） | 55 ms | 0.076 | 1.0× |
| ijk_numpy（ndarray+三重循环） | 282 ms | 0.015 | **0.2×（减速！）** |
| ikj_numpy（IKJ 顺序） | 17 ms | 0.25 | 3.3× |
| numpy @（BLAS） | 0.1 ms | 58.8 | **777×** |

#### 两个反直觉的发现（教学价值很高）

**① 为什么 `ijk_numpy` 比 `naive_ijk` 还慢？**
换数据结构（list→ndarray）但没改算法。`ndarray` 的逐元素标量索引 `A[i,k]` 每次返回一个 0 维数组对象，开销**大于** Python float。这说明：**换容器不等于变快，瓶颈在算法（循环顺序）而非容器**。

**② 为什么 `numpy @` 能快 777×？**
它调用底层 BLAS（Basic Linear Algebra Subprograms），底层用 SIMD 向量化 + cache 友好的分块 + 多线程。这是「向量化」的威力——同一份计算，从「逐元素」变成「成批成块」。

---

## 2. 缓存层级与局部性原理

### 2.1 存储层次

现代 CPU/GPU 的存储是金字塔形的，越往上越快越小：

```
寄存器        ~1 cycle      极小（几十~几百个）
L1 cache     ~1-4 cycle    32-64 KB
L2 cache     ~10-20 cycle  256KB-2MB
L3 cache     ~40-70 cycle  几 MB-几十 MB
DRAM (内存)  ~200+ cycle   GB 级
```

**关键事实**：一次 DRAM 访问 ≈ 200 次 L1 访问。所以「让数据待在 cache 里」是性能的核心。

### 2.2 两种局部性

- **空间局部性（spatial locality）**：访问了地址 `x`，接下来很可能访问 `x+1, x+2...`。→ 连续访问友好。cache 一次搬运一整行（64 字节）。
- **时间局部性（temporal locality）**：刚访问过的数据，短期内很可能再用。→ 复用友好。

**IJK 坏在哪？** 内层跨步访问 `B[k][j]`（空间局部性差），且 `B[k][j]` 用完就扔不复用（时间局部性差）。

**IKJ 好在哪？** 内层连续访问 `B[k][:]`（空间局部性好），`A[i][k]` 在内层循环复用 $N$ 次（时间局部性好）。

---

## 3. 分块（Blocking / Tiling）

### 3.1 动机：矩阵放不进 cache 怎么办？

IKJ 顺序虽然好，但它要求「算完 $C$ 的一整行」——若 $N$ 很大，$C$ 的一行 + $A$ 的一行 + $B$ 的若干行放不进 cache，又会反复从 DRAM 搬运。

**分块**的思路：不要一次算一整行，而是把矩阵切成小块，让「一个块的计算所需的数据」全部塞进 cache。

### 3.2 分块 GEMM

把 $A, B, C$ 切成 $B\times B$ 的子块，对子块做 GEMM：

```
for ii in range(0, M, B):        # 行块
  for jj in range(0, N, B):      # 列块
    for kk in range(0, K, B):    # 归约块
      # 此时 C[ii:ii+B, jj:jj+B] += A[ii:ii+B, kk:kk+B] @ B[kk:kk+B, jj:jj+B]
      # 这个子块乘法所需的数据：3*B*B 个元素，若 B 合适则全在 cache 里
```

每个子块乘法内部仍用 IKJ 顺序。这样**外层是分块、内层是 cache 友好的小 GEMM**。

### 3.3 分块大小 B 怎么选？

目标是让「一个子块计算」的工作集放进 cache。粗略估计，工作集 ≈ $3 B^2 \times \text{bytes}$ 应小于 L2 容量。

- FP64（8 字节），L2 = 1 MB：$3B^2 \times 8 \le 10^6 \Rightarrow B \le 200$，取 $B = 64$ 常见。
- 实际还要考虑 cache 关联度、其他数据占位等，通常 $B \in \{32, 64, 128\}$ 实测选优。

> **分块是「cache 感知」的优化**。还有「cache-oblivious」（递归分块直到基例），自动适应任意 cache 大小，见推荐阅读 Prokop 1999。

### 3.4 分块 + 向量化 = 接近 BLAS

本项目 `matmul_baselines.py` 的分块版会在 Lab02 实现。分块后内层用 NumPy 的 `@`（向量化），就能逼近 `numpy @` 的性能——这正是 BLAS 的做法。

---

## 4. 向量化：从逐元素到成批计算

### 4.1 什么是向量化

CPU/GPU 有 SIMD 单元（AVX-512 一次处理 16 个 FP32）。但 Python 的 `for` 循环是逐元素的，用不上 SIMD。

**向量化** = 把「逐元素循环」改写成「对整个数组的一次操作」，让底层库（NumPy/BLAS）用 SIMD 批量执行。

```python
# 逐元素（慢，无法向量化）
for i in range(N):
    c[i] = a[i] + b[i]

# 向量化（快，底层 SIMD）
c = a + b
```

### 4.2 回到 GEMM

IKJ 顺序天然适合向量化：内层 `C[i,:] += A[i,k] * B[k,:]` 就是一次「标量乘向量 + 向量加」，NumPy 会用 SIMD 一次算一整行。这就是 `ikj_numpy` 比 `ijk_numpy` 快的核心原因之一（除了 cache）。

而 `numpy @` 更进一步：它用 BLAS 的分块 + 向量化 + 多线程，榨干硬件。这就是为什么它快 777×。

### 4.3 Python 解释器开销

别忽略：纯 Python 每条字节码都有解释开销。`naive_ijk` 慢的另一半原因是「2MNK 次 Python 循环开销」远大于实际计算。NumPy 把循环下沉到 C，开销消失。

> 这是为什么 GPU 编程（Ch05）也要「少 launch、多并行」——把控制开销摊薄。

---

## 5. 性能阶梯：把同一 GEMM 写出 1000× 差距

汇总本章（与 Ch00 预告呼应）：

```
性能（GFLOPS，对数轴）
  60 ┤                              ● numpy @ (BLAS)
     │                           ╱
  10 ┤                        ╱
     │                     ╱      ● ikj_numpy (循环重排+向量化)
   1 ┤                  ╱      ╱
     │              ╱        ╱
 0.1 ┤  ● naive  ╱          ● ijk_numpy (换容器没改算法，反而更慢)
     └────────────────────────────────
     逐元素    循环重排    分块      向量化/BLAS
```

**优化路径**（每一步对应一个 Roofline 上的跃升）：

1. **逐元素三重循环** → Roofline 之下极远处（Python 开销 + 无复用）。
2. **循环重排 IKJ** → cache 命中提升，向上跃升。
3. **分块 tiling** → 大矩阵也能保持 cache 友好，继续上升。
4. **向量化 / BLAS** → 用满 SIMD 与多线程，贴近 CPU Roofline。

> CPU 的 Roofline（如 $\pi\approx500$ GFLOPS）是这条阶梯的终点。`numpy @` 跑到 58.8 GFLOPS 已经不错（未用多线程时）。要继续往上？得换 GPU——那是 Ch04–06 的事。

---

## 配套代码

```bash
# 跑通完整性能阶梯（含六种顺序 + 分块）
python code/software/matmul_baselines.py
```

Lab01 让你亲手实现六种顺序；Lab02 加入分块与向量化，逼近 `numpy @`。

## 推荐阅读

- Drepper, *What Every Programmer Should Know About Memory*（2007）—— cache、内存层次的神作，必读。
- Prokop 1999, *Cache-Oblivious Algorithms* —— 递归分块，自动适应任意 cache。
- Lam, Rothberg, Wolf (1991), *The Cache Performance and Optimizations of Blocked Algorithms* —— 分块 GEMM 的经典分析。

## 思考题

1. **为什么 IKJ 顺序天然对 cache 友好？画出三矩阵的访问模式。**
   *答：内层 `j` 沿 `B[k][:]` 连续访问（空间局部性），`A[i][k]` 内层复用（时间局部性）。*

2. **分块大小 B 选多大最优？它由什么硬件参数决定？**
   *答：让 $3B^2 \times \text{bytes}$ 放进 L2。由 cache 容量、关联度、数据精度决定，通常实测选 32/64/128。*

3. *进阶*：列主序（Fortran order，如 MATLAB）下，哪种循环顺序最快？为什么？（提示：内层应沿第一个下标走，故 KJI/JKI 类最快。）

4. *进阶*：为什么 GPU 上「naive GEMM」（Ch05）虽然每线程算一个元素，却不像 CPU 的 naive 这么慢？（提示：GPU 有海量并行 + 硬件合并访存，但仍有优化空间——见 Ch06。）

---

## 本章小结

- 同一个 GEMM，六种循环顺序性能差几个数量级：**让内层循环访问连续内存**（行主序下选 IKJ/KIJ）。
- **局部性原理**（空间+时间）决定 cache 命中率，是性能的核心。
- **分块**让大矩阵也能保持 cache 友好，块大小由 cache 容量决定。
- **向量化**把逐元素循环下沉为批量 SIMD 操作，配合 BLAS 可逼近硬件 Roofline。
- 全程对照 Roofline：每一步优化都是在把代码「抬」向屋顶线。

下一章 [Ch03](03-compute-graph.md)，从单个算子上升到**计算图**层面，看算子融合如何进一步减少访存。

---

> 📌 **导航**：[返回总览](../README.md) ｜ [学习路线图](../ROADMAP.md) ｜ [← Ch01](01-complexity-roofline.md) ｜ [下一章 Ch03 →](03-compute-graph.md)
