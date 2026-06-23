# Lab 01：手写六种顺序的 GEMM 并画出性能阶梯

> **对应章节**：Ch01, Ch02 ｜ **难度**：★☆☆ 入门 ｜ **预计用时**：2h
>
> **状态**：✅ 已填充（含 starter + solution，可通过自测）

## 实验目标

亲手实现 IJK/IKJ/JIK/KIJ/JKI/KJI 六种循环顺序的矩阵乘法，测量并解释性能差异，建立「访存友好」的直觉。这是理解后续一切 GEMM 优化的起点。

## 你将实现

- 六个函数：`matmul_ijk` / `matmul_ikj` / `matmul_jik` / `matmul_kij` / `matmul_jki` / `matmul_kji`
- 每个用 Python 循环 + NumPy 数组实现 C = A @ B（不可直接用 @）
- 与 `numpy @` 对比误差 < 1e-9，测量每种顺序的耗时与 GFLOPS

## 文件结构

```
lab01/
├── README.md              ← 本文件
├── starter.py             ← 起手代码（6 个函数待实现，含自测框架）
└── solution/
    └── matmul_orders.py   ← 参考答案
```

## 评分 / 自测标准

- [x] 全部 6 种顺序结果与 `numpy @` 误差 < 1e-9
- [x] IKJ/KIJ 比 IJK/JIK 快约 17×（cache 局部性的直观验证）

## 提示

- 行主序下，让内层循环沿「第二个下标 j」走 = 连续访问 → 快。故 IKJ、KIJ 最快。
- 可用 `C[i, :] += A[i, k] * B[k, :]` 做标量乘行 + 行加，利用 NumPy 向量化。

---

> 📌 [返回总览](../../README.md) ｜ [所有实验](../) ｜ [学习路线图](../../ROADMAP.md)
