# 🎬 脉动阵列可视化仿真器（code/simulator/）

本目录是本项目**最出彩的教学工具**：用 matplotlib animation 逐拍演示数据如何流过脉动阵列，颜色编码累加进度。纯 Python，任何机器可跑。

## 状态

✅ **已填充**，主文件 `systolic_sim.py` 已完备：

| 功能 | 说明 |
|------|------|
| OS 数据流仿真 | 注入延迟 → wavefront 对角线，逐拍 PE 累加 |
| 正确性校验 | 仿真结果 vs `numpy @`，误差 0 |
| matplotlib 动画 | 颜色编码累加进度，可弹窗或导出 GIF |
| CLI 参数 | `--size` 阵列尺寸、`--dataflow os`、`--animate`、`--out` |

## 设计原则

- 逐拍动画：每一帧对应一个时钟节拍（cycle）
- 颜色编码：PE 里部分和的累加进度（从浅到深），一眼看出「数据流到哪了」
- 支持三种数据流范式切换：Output / Weight / Row Stationary（OS/WS/RS）
- 可保存为 gif / mp4，方便嵌入讲义和 README
- CLI 参数：阵列尺寸 `--size`、矩阵尺寸、数据流类型 `--dataflow`、输出动画路径 `--out`

## 与讲义的对应关系

- Ch07 三种数据流范式对比（同一矩阵乘法，三种流动方式并排）
- Ch08 脉动阵列原理（Output Stationary 主线，wavefront 时序）
- Ch09 双缓冲（加入存储模型，演示计算与加载重叠）

## 快速开始（填充后）

```bash
pip install -r requirements.txt   # 需要 numpy + matplotlib

# 4×4 阵列，Output Stationary，弹窗播放动画
python code/simulator/systolic_sim.py --size 4 --dataflow os --animate

# 导出为 gif
python code/simulator/systolic_sim.py --size 8 --dataflow os --out wave.gif
```

---

> 📌 [返回总览](../../README.md) ｜ [学习路线图](../../ROADMAP.md)
