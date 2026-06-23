# Lab 05：Naive → Tiled → Tensor Core：GPU GEMM 三级跳

> **对应章节**：Ch06 ｜ **难度**：★★★ 进阶 ｜ **预计用时**：4h
>
> **状态**：✅ 已填充 ｜ **环境要求**：需 NVIDIA GPU + nvcc（本机满足：RTX 5070 / CUDA 13.1）

## 实验目标

把同一个 GEMM（C = A×B，M=N=K=1024）写成三个版本——naive（每线程一元素）、tiled（shared memory 分块）、Tensor Core（wmma 矩阵乘累加）——逐级优化到接近峰值算力。这是 GPU GEMM 优化的集大成实验。

## 你将实现

打开 `starter.cu`，在三个 TODO 处填代码（不要改 `main()` 测试框架）：

- `naive_gemm` — 每线程算 C 的一个元素，全局内存反复读 A、B
- `tiled_gemm` — shared memory 分块加载 A、B 子块（BM×BN×BK + TM×TN register tiling），`__syncthreads` 同步
- `tensor_core_gemm` — 用 `nvcuda::wmma` 做 16×16×16 矩阵乘累加（FP16 输入、FP32 累加）
- 三版 GFLOPS 已由 `main()` 框架测量并打印

## 文件结构

```
lab05/
├── README.md
├── starter.cu                    ← 三版 GEMM 的 TODO 合在一处 (含计时/校验框架)
└── solution/
    ├── tiled_gemm.cu             ← naive + tiled 两版 (FP32)
    └── tensor_core_gemm.cu       ← Tensor Core 版 (FP16/FP32)
```

```bash
# 起手代码（填 TODO，三版一次性跑）
nvcc -arch=sm_120 -o gemm starter.cu && gemm
# 对照参考答案（分两文件）
nvcc -arch=sm_120 -o tiled  solution/tiled_gemm.cu         && tiled
nvcc -arch=sm_120 -o tc_gemm solution/tensor_core_gemm.cu  && tc_gemm
```

## 评分 / 自测标准

- [ ] naive/tiled 结果与 CPU 参考误差 < 1e-3（FP32）
- [ ] Tensor Core 版相对误差 < 0.1（FP16，故放宽）
- [ ] GFLOPS 升序：`naive < tiled < tensor_core`（TC 显著领先）

## 提示

- 分块尺寸 BM×BN×BK 受 shared memory 容量（48KB/block）与 bank 数约束；TM×TN 受寄存器/占用率约束
- Tensor Core 要求矩阵维度对齐到 16；一个 warp（32 线程）共同持有一个 fragment
- 参考 `code/cuda/03-naive-gemm.cu`、`04-tiled-gemm.cu`、`05-tensor-core-gemm.cu`（三版答案的独立版）

---

> 📌 [返回总览](../../README.md) ｜ [所有实验](../) ｜ [学习路线图](../../ROADMAP.md)
