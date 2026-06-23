# 📊 性能基准（benchmarks/）

本目录放性能测量脚本，用 **Roofline 模型**与 **GEMM 实测**贯穿全项目，回答「优化到底有没有用」。

## 状态

🟡 **部分完成**。`roofline.py` 已就绪，`gemm_ladder.py` 和 `gemm_vs_cublas.py` 待后续填充。

| 文件 | 状态 | 用途 |
|------|:---:|------|
| `roofline.py` | ✅ | 给定硬件参数画 Roofline 模型，标注常见算子位置 |
| `gemm_ladder.py` | 🚧 | 测量各版 GEMM 的 GFLOPS，画性能阶梯（计划中，当前见 `code/software/matmul_baselines.py` 的 CLI 输出） |
| `gemm_vs_cublas.py` | 🚧 | 自写 GEMM vs cuBLAS（计划中，当前见 `code/cuda/04-05-*.cu` 输出）

---

> 📌 [返回总览](../README.md) ｜ [学习路线图](../ROADMAP.md)
