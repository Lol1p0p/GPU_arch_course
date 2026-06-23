# Lab 06：脉动阵列仿真器：让数据「流」起来

> **对应章节**：Ch07, Ch08 ｜ **难度**：★★★ 进阶 ｜ **预计用时**：4h
>
> **状态**：✅ 已填充（含 starter + solution，可通过自测） ｜ **环境要求**：Python + matplotlib（本机满足）

## 实验目标

用 Python 实现一个二维脉动阵列仿真器，逐拍（cycle-by-cycle）动画演示 **Output Stationary** 数据流如何把矩阵乘法「铺」在硬件上完成，并验证结果正确性。这是理解脉动阵列的核心实验，也是本项目最出彩的可视化。

## 你将实现

- `PE` 类：持有一个累加寄存器，每拍做 `acc += a_in * b_in`，并向右/下转发数据
- `SystolicArray` 类：N×N 个 PE，注入延迟（A 行 i 延迟 i 拍，B 列 j 延迟 j 拍）形成 wavefront 对角线
- 仿真结束后校验 `C == A @ B`（误差 < 1e-9），总周期 = M+N+K-2

## 文件结构

```
lab06/
├── README.md               ← 本文件
├── starter.py              ← 起手代码（PE.tick + SystolicArray.step 待实现）
└── solution/
    └── systolic_sim.py     ← 参考答案（含 matplotlib 动画导出）
```

## 评分 / 自测标准

- [x] 仿真输出与 `numpy @` 逐元素一致（误差 0）
- [x] 总周期 == M+N+K-2（理论值验证）
- [x] 动画可导出 GIF，清晰看出 wavefront 对角线传播

## 提示

- A 的第 i 行的第 k 个元素在第 `i + k` 拍注入 PE[i][0]，形成对角线波前
- 用 `matplotlib.animation.FuncAnimation` 做逐帧渲染，`interval=800` 控制播放速度

---

> 📌 [返回总览](../../README.md) ｜ [所有实验](../) ｜ [学习路线图](../../ROADMAP.md)
