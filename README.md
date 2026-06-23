# GPU 架构与矩阵乘法硬件加速器 · 教学项目

> 一个从**计算图优化**到 **GPU 架构**再到**脉动阵列微架构**的全栈教学项目。
> 面向研究生 / 进阶读者，覆盖 Python 算法、CUDA、SystemVerilog RTL 三层代码，
> 从概念、公式、代码到可视化与示例分析一站式贯通。

本项目回答一个核心问题：**为什么 AI 的算力，最终都归结为「矩阵乘法」这一件事，而硬件又如何把它加速到极致？**

---

## ✨ 项目特性

| 特性 | 说明 |
|------|------|
| 🧭 **四阶段渐进** | 软件视角 → GPU 架构 → 加速器核心（脉动阵列）→ 前沿 + 进阶专题，14 章环环相扣 |
| 🧱 **三层代码** | 同一知识点配 Python（可跑通）/ CUDA（实机 GPU）/ RTL（SystemVerilog 仿真） |
| 🔧 **环境自适应** | 有 GPU 跑 CUDA，无 GPU 降级为 NumPy；缺 iverilog 则 RTL 当阅读材料——**不阻断主线学习** |
| 🎬 **可视化仿真器** | 用 matplotlib 动画逐拍演示数据如何在脉动阵列里「流」动，本项目最出彩的教学工具 |
| 🎯 **聚焦脉动阵列** | 加速器主线锁定 Output Stationary（TPU 风格），对比 Weight/Row Stationary，结构清晰、易画图、易仿真 |
| 📊 **Roofline 标尺** | 全程用算术强度 + Roofline 模型作为「优化有没有用」的量化评判标准 |
| 🧪 **7 个动手实验** | 每个带 starter（含 TODO）与 solution，从入门六种循环顺序到进阶 RTL 脉动阵列 |

---

## 🗺️ 学习路线图（精简版）

```
阶段一·软件视角          阶段二·GPU 架构          阶段三·加速器（核心）      阶段四·前沿         阶段五·进阶
┌──────────────┐      ┌──────────────┐      ┌──────────────────┐     ┌──────────────┐    ┌──────────────┐
│ Ch00 导论     │      │ Ch04 GPU 微架构│      │ Ch07 数据流范式    │     │ Ch10 量化     │    │ Ch13 Tensor  │
│ Ch01 复杂度   │ ──▶  │ Ch05 CUDA 编程│ ──▶  │ Ch08 脉动阵列 ★★★ │ ──▶│ Ch11 稀疏     │ ──▶│   Core 演进  │
│ Ch02 软件优化 │      │ Ch06 GPU GEMM │      │ Ch09 存储系统     │     │ Ch12 前沿     │    │              │
│ Ch03 计算图   │      └──────────────┘      └──────────────────┘     └──────────────┘    └──────────────┘
└──────────────┘
   先建立「为什么」         落到主流平台              本项目的高潮            性能与未来           收官延伸
```

> 详细路线（每章先修依赖、学时、产出物、推荐阅读）见 **[🗺️ ROADMAP.md](ROADMAP.md)**。

---

## 📚 章节导航

### 阶段一 · 软件视角

| 章节 | 标题 | 状态 |
|------|------|:----:|
| [Ch00](docs/00-introduction.md) | 导论：为什么 GEMM 是 AI 算力的核心 | ✅ |
| [Ch01](docs/01-complexity-roofline.md) | 矩阵乘法的复杂度与 Roofline 模型 | ✅ |
| [Ch02](docs/02-software-optimization.md) | 软件层优化：循环重排、分块与向量化 | ✅ |
| [Ch03](docs/03-compute-graph.md) | 计算图优化：算子融合、布局与常量折叠 | ✅ |

### 阶段二 · GPU 架构

| 章节 | 标题 | 状态 |
|------|------|:----:|
| [Ch04](docs/04-gpu-architecture.md) | GPU 微架构：SIMT、Warp、SM 与存储层次 | ✅ |
| [Ch05](docs/05-cuda-programming.md) | CUDA 编程模型：从 kernel 到 warp 级原语 | ✅ |
| [Ch06](docs/06-gpu-matmul.md) | GPU 上的 GEMM：Shared Memory 分块与 Tensor Core | ✅ |

### 阶段三 · 加速器（核心）

| 章节 | 标题 | 状态 |
|------|------|:----:|
| [Ch07](docs/07-dataflow-paradigms.md) | 数据流范式：Output/Weight/Row Stationary 对比 | ✅ |
| [Ch08](docs/08-systolic-principles.md) | 脉动阵列原理：从 PE 到二维阵列（TPU 风格）⭐ | ✅ |
| [Ch09](docs/09-memory-system.md) | 加速器存储系统：FIFO、双缓冲与带宽匹配 | ✅ |

### 阶段四 · 前沿

| 章节 | 标题 | 状态 |
|------|------|:----:|
| [Ch10](docs/10-quantization.md) | 低精度计算：INT8 / FP16 / FP8 与量化 | ✅ |
| [Ch11](docs/11-sparsity.md) | 稀疏计算：2:4 结构化稀疏与剪枝 | ✅ |
| [Ch12](docs/12-frontiers.md) | 前沿话题：Transformer 专用结构、MoE 与片上网络 | ✅ |

### 阶段五 · 进阶专题

| 章节 | 标题 | 状态 |
|------|------|:----:|
| [Ch13](docs/13-tensor-core.md) | Tensor Core：从 Volta 到 Blackwell 的矩阵乘单元演进 | ✅ |

> ✅ = 已填充。⭐ = 项目核心高潮章节。

---

## 🛠️ 目录结构

```
.
├── docs/            📖 讲义（每章一个 .md，含公式 / 图 / 思考题）
├── code/
│   ├── software/    🐍 Python 算法层（可跑通，纯 NumPy）
│   ├── cuda/        ⚡ CUDA C 参考代码（+ Makefile）
│   ├── rtl/         🔌 SystemVerilog 脉动阵列（+ testbench）
│   └── simulator/   🎬 脉动阵列可视化仿真器（matplotlib 动画）
├── labs/            🧪 7 个动手实验（starter + solution）
├── benchmarks/      📊 性能基准（Roofline、GEMM vs cuBLAS）
├── figures/         🖼️ 讲义引用的图（脚本自动生成）
├── tools/           🔧 check_env.py 环境检测、gen_stubs.py 脚手架
└── references/      📚 参考文献、论文笔记、术语表
```

---

## 🚀 快速开始

### 1. 检测环境（推荐第一步）

```bash
python tools/check_env.py
```

这会一键查明你的机器能跑哪些部分，并给出建议。例如本机检测结果：

```
[OK]   Python 3.14
[OK]   NumPy          → 软件层全部可跑
[OK]   Matplotlib     → 脉动阵列仿真器动画
[OK]   PyTorch (cu130)→ GPU GEMM 对照基线
[OK]   nvidia-smi     → GeForce RTX 5070
[OK]   nvcc (CUDA 13.1)→ CUDA 实机实验 ✅
[MISS] iverilog       → RTL 章节当阅读材料（不影响主线）
```

### 2. 安装 Python 依赖

```bash
pip install -r requirements.txt
```

### 3. 按路线图开始

从 **[Ch00 导论](docs/00-introduction.md)** 开始，或直接看 **[🗺️ ROADMAP.md](ROADMAP.md)** 选择适合你的路径。

---

## 🧪 动手实验

| Lab | 主题 | 难度 | 章节 |
|:---:|------|:----:|------|
| [01](labs/lab01/) | 手写六种顺序的 GEMM 并画出性能阶梯 | ★☆☆ | Ch01,02 |
| [02](labs/lab02/) | 用 NumPy 向量化与分块逼近峰值带宽 | ★☆☆ | Ch02 |
| [03](labs/lab03/) | 计算图算子融合：消除中间缓冲 | ★★☆ | Ch03 |
| [04](labs/lab04/) | 第一个 CUDA kernel：向量归约三种写法 | ★★☆ | Ch05 |
| [05](labs/lab05/) | Naive → Tiled → Tensor Core：GPU GEMM 三级跳 | ★★★ | Ch06 |
| [06](labs/lab06/) | 脉动阵列仿真器：让数据「流」起来 ⭐ | ★★★ | Ch07,08 |
| [07](labs/lab07/) | 用 SystemVerilog 实现参数化脉动阵列 | ★★★ | Ch08,09 |

---

## 📐 环境要求

| 能力 | 需要的工具 | 用于 |
|------|-----------|------|
| 软件层 + 仿真器 | Python 3.10+，NumPy，Matplotlib | 全部 Python 章节（主线，必备） |
| CUDA 实机实验 | NVIDIA GPU + nvcc | Ch04–06, Ch10–11，Lab04–05 |
| RTL 仿真 | iverilog（或 Verilator） | Ch08–09，Lab07 |
| （可选）GPU 对照 | PyTorch | Ch03, Ch06 基线对比 |

> **设计原则**：缺什么当阅读材料。CUDA/RTL 缺失只影响「能不能亲手跑」，不影响理论学习。运行 `python tools/check_env.py` 即可知道你的情况。

---

## 📖 阅读建议

- **想快速建立全貌**：通读 Ch00 + Ch01 + Ch08，理解「为什么 GEMM → 复杂度 → 脉动阵列」这条主线。
- **偏软件 / AI 系统**：重点阶段一 + Ch03 计算图 + Ch06 GPU GEMM。
- **偏硬件 / 体系结构**：重点阶段三（Ch07–09）+ Lab06/07，配 RTL 实操。
- **偏性能工程**：重点 Ch01 Roofline + Ch02 软件优化 + Ch06 + benchmarks/。

---

> 📌 本项目为持续完善的教学仓库，章节按 [ROADMAP](ROADMAP.md) 顺序逐步填充。
> 发现问题或有建议，欢迎参与改进。
