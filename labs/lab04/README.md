# Lab 04：第一个 CUDA kernel：向量归约的三种写法

> **对应章节**：Ch05 ｜ **难度**：★★☆ 中级 ｜ **预计用时**：3h
>
> **状态**：✅ 已填充 ｜ **环境要求**：需 NVIDIA GPU + nvcc（本机满足：RTX 5070 / CUDA 13.1）

## 实验目标

实现数组求和归约（reduction）的三个 CUDA 版本——全局内存归约、共享内存归约、warp shuffle 归约——对比它们的正确性与性能，亲手体会「共享内存 + warp 原语」的威力。

## 你将实现

打开 `starter.cu`，在三个 TODO 处填代码（不要改 `main()` 测试框架）：

- `reduce_global` — 树形归约，每步部分和写回，全程 `__syncthreads`（教学对照基线）
- `reduce_shared` — 共享内存 + `__syncthreads` 树形归约，循环条件 `s > 32`
- `reduce_warp` — 最后 32 个用 `__shfl_down_sync(0xffffffff, v, offset)` 在寄存器域归约
- 三版都用 `cudaEvent` 计时（已在 `main()` 框架中）

## 文件结构

```
lab04/
├── README.md
├── starter.cu              ← 你要填的 TODO
└── solution/
    └── reduction.cu        ← 完整参考答案
```

```bash
# 起手代码（填 TODO）
nvcc -arch=sm_120 -o reduce starter.cu && reduce
# 对照参考答案
nvcc -arch=sm_120 -o reduce_sol solution/reduction.cu && reduce_sol
```

## 评分 / 自测标准

- [ ] 三个版本结果与 CPU 参考一致（相对误差 < 1e-4）
- [ ] 耗时顺序：`warp ≤ shared ≤ global`（不升序则检查同步/分支）

## 提示

- 归约树要避免 warp divergence：`if (tid < s)` 让低 tid 工作，高 tid 空闲，分支规整
- `__shfl_down_sync(0xffffffff, v, offset)`：warp 内每个线程把 `v` 向下传 `offset` 位并累加，寄存器域完成，免屏障
- 参考 `code/cuda/02-reduction.cu`（含 shared + warp 合并版）

---

> 📌 [返回总览](../../README.md) ｜ [所有实验](../) ｜ [学习路线图](../../ROADMAP.md)
