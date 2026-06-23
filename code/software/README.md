# 🐍 Python 软件层（code/software/）

本目录是用纯 Python / NumPy 实现矩阵乘法各阶段优化与可视化的代码，零额外依赖（除 numpy/matplotlib），任何机器都能跑通。

## 状态

✅ **已填充**，包含以下可运行文件：

| 文件 | 对应章节 | 说明 |
|------|---------|------|
| `matmul_baselines.py` | Ch00/01/02 | 完整性能阶梯：六种循环顺序 + 分块 + NumPy @ |
| `graph_fusion_demo.py` | Ch03 | 计算图算子融合 vs 未融合，访存统计 |
| `quantization_demo.py` | Ch10 | FP32→INT8 对称量化，误差阶梯 |
| `sparsity_demo.py` | Ch11 | 2:4 结构化稀疏 vs 非结构化，MAC 计数对比 |

## 设计原则

- 优先可读性，其次性能：每段代码配注释讲原理
- 同一算法写多个版本形成「性能阶梯」，让学生看到优化效果
- 用 matplotlib 把抽象过程（如 cache 命中、脉动流动）可视化
- 每个文件可独立 `python xxx.py` 运行，自带 main() 演示

## 与讲义的对应关系

Ch00/01/02/03 软件层全部实验 + Ch07/08/09 仿真器后端

主文件：
- `matmul_baselines.py` — 三重循环六种顺序 + 分块 + NumPy 向量化（Ch00/01/02）
- `graph_fusion_demo.py` — 手写极简计算图算子融合（Ch03）
- `quantization_demo.py` — FP32→INT8/FP8 量化与误差（Ch10）
- `sparsity_demo.py` — 2:4 结构化稀疏（Ch11）

## 快速开始（填充后）

```bash
# 安装依赖
pip install -r requirements.txt

# 跑通软件层基线
python code/software/matmul_baselines.py
```

> 没有 GPU / iverilog？运行 `python tools/check_env.py` 查看你的环境能跑哪些部分。
> 缺失的部分可作为阅读材料，不阻断主线学习。

---

> 📌 [返回总览](../../README.md) ｜ [学习路线图](../../ROADMAP.md)
