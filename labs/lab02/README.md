# Lab 02：用 NumPy 向量化与分块逼近峰值带宽

> **对应章节**：Ch02 ｜ **难度**：★☆☆ 入门 ｜ **预计用时**：2h
>
> **状态**：✅ 已填充（含 starter + solution，可通过自测）

## 实验目标

在 Lab01 基础上加入分块（tiling）与 NumPy 向量化，画出从纯 Python 三重循环到 NumPy `@` 的「性能阶梯」，体会访存优化与向量化带来的数量级提升。

## 你将实现

- `matmul_blocked(A, B, block=64)`：B×B 分块 GEMM，内层子块用 `A_blk @ B_blk`（向量化）
- `find_best_block(A, B)`：遍历候选 block 大小，找到最优 B 并解释原因

## 文件结构

```
lab02/
├── README.md                 ← 本文件
├── starter.py                ← 起手代码（matmul_blocked + find_best_block 待实现）
└── solution/
    └── tiled_vectorized.py   ← 参考答案
```

## 评分 / 自测标准

- [x] 分块版结果与 `numpy @` 误差 < 1e-9
- [x] 最优 block 大小由 L2 容量约束：3B²×8 字节 ≤ L2

## 提示

- 分块把大矩阵切成 cache 友好的小块，内层子块乘法用 NumPy @（已向量化）
- 最优 B 通常为 32/64/128/256，受 L2 容量 + 关联度约束，实测选优

---

> 📌 [返回总览](../../README.md) ｜ [所有实验](../) ｜ [学习路线图](../../ROADMAP.md)
