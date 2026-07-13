# ⚡ CUDA 参考代码（code/cuda/）

本目录是从向量加法到 Tensor Core GEMM 的 CUDA C 教学代码，注释即讲义，Makefile 支持 `make run` / `make bench`。本机检测到 RTX 5070 + CUDA 13.1，**可实机运行**。

## 状态

✅ **已填充**，包含以下文件（全部通过编译验证，RTX 5070 / CUDA 13.1）：

| 文件 | 对应章节 | 说明 |
|------|---------|------|
| `device_query.cu` | Ch04 | 查询 SM 数/共享内存/带宽等硬件属性 |
| `01-vector-add.cu` | Ch05 | 第一个 kernel：向量加法 + grid/block |
| `02-reduction.cu` | Ch05 | 三种归约：全局 / shared mem / warp shuffle |
| `03-naive-gemm.cu` | Ch05/06 | naive GEMM（每线程一元素，memory bound） |
| `04-tiled-gemm.cu` | Ch06 | shared memory 分块 GEMM（3.6× vs naive） |
| `05-tensor-core-gemm.cu` | Ch06 | wmma Tensor Core GEMM（FP16, ~13.6 TFLOPS） |
| `07-tensor-core-int8.cu` | Ch13 | INT8 Tensor Core GEMM，对照 05 精度演进 |
| `fusion_example.cu` | Ch03 | 算子融合：未融合（三 kernel）vs 融合（单 kernel）|

## 设计原则

- 每个 `.cu` 文件自包含，文件头注释讲清该 kernel 的优化点
- Makefile 目标：`run`（运行）、`bench`（基准）、`profile`（Nsight）
- 无 nvcc 时 Makefile 给友好提示而非报错
- 配 Python 校验脚本比对 CUDA 与 NumPy 结果（自校验）

## 与讲义的对应关系

- `device_query.cu` — 查询设备属性（Ch04）
- `01-vector-add.cu` — 第一个 kernel（Ch05）
- `02-reduction.cu` — 共享内存 / warp shuffle 归约（Ch05）
- `03-naive-gemm.cu` — naive GEMM，每线程算一个元素（Ch05/06）
- `04-tiled-gemm.cu` — shared memory 分块 GEMM（Ch06）
- `05-tensor-core-gemm.cu` — wmma 矩阵乘累加，FP16 输入/FP32 累加（Ch06，Volta 风格）
- `06-sparse-gemm.cu` — 2:4 稀疏 GEMM（Ch11）
- `07-tensor-core-int8.cu` — wmma INT8 Tensor Core，对照 05 看精度演进（Ch13，Turing 风格）
- `fusion_example.cu` — 算子融合对比（Ch03）

## 快速开始

```bash
# 有 nvcc 时
make run           # 编译并运行默认 kernel
make bench         # 性能基准，输出 GFLOPS
make profile       # 生成 Nsight Compute 报告

# 没有 make（Windows）时，见各文件头部的手动编译命令，例如：
nvcc -o naive_gemm 03-naive-gemm.cu && naive_gemm.exe
```

> 没有 GPU？运行 `python tools/check_env.py` 查看环境；CUDA 章节可作为阅读材料，不阻断主线学习。

---

> 📌 [返回总览](../../README.md) ｜ [学习路线图](../../ROADMAP.md)
