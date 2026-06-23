# Ch10 · 低精度计算：INT8 / FP16 / FP8 与量化

> **阶段**：阶段四·前沿 ｜ **预计学时**：3h ｜ **先修**：[Ch06](06-gpu-matmul.md), [Ch08](08-systolic-principles.md)
>
> **章节状态**：✅ 已填充

---

## 本章概要

降低数值精度是提升算力/带宽/能耗**最直接**的手段。本章讲量化（quantization）：FP32 → INT8/FP8 如何保持精度、混合精度训练（loss scaling）、以及硬件层面低精度带来的吞吐倍增。在 [Ch01](01-complexity-roofline.md) 的 Roofline 上，降精度让算子点右上移（更高的 $\pi$、更低的 Bytes），是性能跃迁的关键杠杆。

## 学习目标

学完本章后，你应当能够：

1. 列出 FP64/FP32/FP16/BF16/FP8/INT8 的位宽与算力阶梯，说出为何低精度算力更高。
2. 实现对称量化与反量化，量化误差的来源。
3. 解释混合精度训练的三要素：FP16 计算 + FP32 主权重 + loss scaling。
4. 说明 BF16 相对 FP16 的训练优势。
5. 运行 `quantization_demo.py`，看量化前后误差与吞吐的权衡。

---

## 1. 精度 vs 吞吐：算力阶梯

### 1.1 为什么低精度算力更高

硬件乘法器的面积/能耗与位宽**平方**相关：$16\times16$ 乘法器比 $32\times32$ 小约 4 倍、省约 4 倍能耗。同样芯片面积，能塞更多低精度乘法器 → 更高峰值算力。带宽也受益：元素字节数少，同样带宽搬更多数据。

### 1.2 算力阶梯（以 RTX 5070 为例，量级）

| 精度 | 字节 | 峰值算力（相对） | 用途 |
|------|:---:|:---:|------|
| FP64 | 8 | 0.5× | 科学计算 |
| FP32 | 4 | 1× | 通用 |
| TF32 | 4 | ~8× | Tensor Core, 训练 |
| FP16/BF16 | 2 | ~16× | 训练主力 |
| INT8 | 1 | ~32× | 推理 |
| FP8 | 1 | ~64× | 最新训练/推理 |

> [Ch06](06-gpu-matmul.md) 的 Tensor Core 用 FP16 跑出 13.6 TFLOPS（FP32 仅 ~2.1 naive / ~7.6 tiled）。INT8/FP8 还能再翻倍。

### 1.3 浮点格式速览

```
FP32:  1 符号 | 8 指数 | 23 尾数   (动态范围大, 精度高)
FP16:  1 符号 | 5 指数 | 10 尾数   (精度尚可, 但动态范围小 → 易溢出)
BF16:  1 符号 | 8 指数 | 7  尾数   (动态范围=FP32, 精度低 → 训练友好)
FP8:   1 符号 | 4/5 指数 | 3/2 尾数 (最新, 极高吞吐)
INT8:  纯整数 8 位                  (推理友好, 需量化)
```

---

## 2. 量化：FP32 → INT8

### 2.1 基本思想

把 FP32 权重/激活映射到 INT8（256 个离散值），用整数运算替代浮点。映射靠**缩放因子 scale**：

$$
q = \mathrm{round}(x / s), \quad \hat{x} = q \times s
$$

其中 $s = \frac{\max|x|}{127}$（对称量化）。反量化乘回 scale 即可。

### 2.2 对称 vs 非对称

- **对称**：$q \in [-127, 127]$，零点对齐，简单。适合权重（常零中心）。
- **非对称**：加零点 $z$，$q = \mathrm{round}(x/s) + z$，能更好利用 INT8 全范围。适合激活（ReLU 后非负）。

### 2.3 per-tensor vs per-channel

- **per-tensor**：整个张量一个 scale，简单但精度损失大（异常值拖大 scale）。
- **per-channel**：每通道一个 scale，精度好，推理常用。

### 2.4 量化误差

量化引入的误差 $\le s/2$（舍入）。若张量有**异常大值**，scale 被拉大，正常值的量化粒度变粗 → 误差大。校准（calibration）就是用真实数据统计各张量范围，选合适 scale。

> 配套 `quantization_demo.py` 实现对称量化，对比量化前后 GEMM 误差。

---

## 3. 混合精度训练

### 3.1 三要素

纯 FP16 训练会失败（梯度小 → 下溢；动态范围小 → 溢出）。**混合精度训练**（Micikevicius 2018）三招：

1. **FP16 计算 + FP32 主权重**：前向/反向用 FP16（快），但维护一份 FP32 权重做更新（保精度）。
2. **loss scaling**：把 loss 乘个大数 $S$，梯度等比放大，避免下溢；更新前再除回 $S$。
3. **FP32 累加**：部分和在 FP32 累加（[Ch06](06-gpu-matmul.md) 的 wmma 就是 FP16 输入 FP32 累加），避免累加误差。

### 3.2 loss scaling 为什么必要

FP16 最小可表示正数约 $6\times10^{-8}$，很多梯度（如 $10^{-5}$）虽未下溢但精度极差。乘 $S=1024$ 后变 $10^{-2}$，精度恢复；更新权重时梯度除 $S$ 回到 FP32 计算。

```
loss_fp16 = loss * S          # 放大
grad_fp16 = autograd(loss_fp16)  # 梯度也放大, 避免下溢
grad_fp32 = grad_fp16 / S     # 缩回, 用 FP32 更新权重
weight_fp32 -= lr * grad_fp32 # FP32 主权重更新
weight_fp16 = weight_fp32     # 拷贝给下一轮 FP16 计算
```

---

## 4. BF16 vs FP16

### 4.1 为什么训练偏爱 BF16

FP16 指数位只有 5（动态范围小），训练易溢出/下溢，必须 loss scaling 救场。**BF16** 指数位 8（=FP32），动态范围与 FP32 一致，**无需 loss scaling** 即可训练，大大简化。代价是尾数只有 7（精度低），但 SGD 类更新对精度不敏感。

| | FP16 | BF16 |
|---|---|---|
| 指数位 | 5 | 8 (=FP32) |
| 动态范围 | 小（需 loss scaling） | 大（无需 scaling） |
| 尾数精度 | 较高 | 较低 |
| 训练友好度 | 需技巧 | 直接用 |

> 现代 GPU/TPU 训练普遍转向 BF16（或 FP8），FP16 渐成历史。

---

## 5. 硬件视角：低精度如何让 PE 更高效

回到 [Ch08](08-systolic-principles.md) 的 PE：
- INT8 乘法器面积 ≈ FP16 的 1/4 → 同面积塞 4× PE → 4× 算力。
- INT8 元素 1 字节 → 同带宽搬 2× 数据（vs FP16）→ 喂饱阵列更容易（[Ch09](09-memory-system.md)）。
- 能耗：INT8 MAC 能耗 ≈ FP16 的 1/4 → 更适合移动端（Eyeriss 用低精度）。

> 这就是为什么「降精度」是加速器设计的免费午餐——除非精度损失伤及模型质量。

---

## 配套代码

```bash
python code/software/quantization_demo.py
```

实现对称量化 + 反量化，对比 FP32 GEMM 与 INT8 量化 GEMM 的误差，并展示量化如何改变 Roofline 上的位置。

## 推荐阅读

- Micikevicius et al., *Mixed Precision Training*（2018）—— 混合精度训练经典。
- NVIDIA *FP8 格式白皮书*（Hopper+）。
- Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*（2018）—— INT8 推理量化。

## 思考题

1. **为什么 BF16 比 FP16 更适合深度学习训练？**
   *答：BF16 指数位 8（=FP32），动态范围大，无需 loss scaling 即可训练；FP16 指数位 5，动态范围小，易溢出/下溢，必须 loss scaling 救场。*

2. **loss scaling 解决了 FP16 训练的什么问题？**
   *答：小梯度下溢/精度丢失。把 loss 乘大数 S 使梯度放大到可表示范围，更新前再除回 S。*

3. *进阶*：为什么 per-channel 量化比 per-tensor 精度好？（提示：异常值只影响自己那通道的 scale，不拖累全局。）

4. *进阶*：INT8 推理为什么通常比训练更激进（训练用 FP16/BF16，推理用 INT8）？（提示：推理不更新权重，对精度更宽容；训练梯度更新对精度敏感。）

---

## 本章小结

- 低精度 = 更高算力（面积/能耗与位宽平方相关）+ 更低带宽 + 更易喂饱阵列。
- **量化**（FP32→INT8）靠 scale 映射，对称/非对称、per-tensor/per-channel 各有取舍，误差源于舍入与异常值。
- **混合精度训练**三要素：FP16 计算 + FP32 主权重 + loss scaling。
- **BF16** 动态范围 = FP32，无需 loss scaling，训练比 FP16 友好。
- 硬件上 INT8 MAC 面积/能耗约 FP16 的 1/4，是加速器的免费午餐（以精度换性能）。

下一章 [Ch11](11-sparsity.md) 讲稀疏——另一个用「少算」换性能的杠杆。

---

> 📌 **导航**：[返回总览](../README.md) ｜ [学习路线图](../ROADMAP.md) ｜ [← Ch09](09-memory-system.md) ｜ [下一章 Ch11 →](11-sparsity.md)
