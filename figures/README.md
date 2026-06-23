# 🖼️ 图表（figures/）

本目录存放讲义（docs/）引用的图。**手工绘制或外部的图直接入库**；由 `benchmarks/` 与 `code/simulator/` 脚本自动生成的图放 `generated/`（已在 .gitignore 中忽略）。

## 状态

🚧 **待填充**：随各章节内容填充逐步加入。

## 命名约定

- `ch01-roofline.png` — 第 1 章 Roofline 示意图
- `ch04-sm-block-diagram.png` — 第 4 章 SM 结构框图
- `ch08-wavefront.png` — 第 8 章 wavefront 时序图
- `ch08-systolic-2d.png` — 第 8 章二维脉动阵列结构图

## 自动生成 vs 手工绘制

- **手工绘制**（Visio/draw.io/PPT 导出）：直接放本目录，入库。
- **脚本生成**（matplotlib）：输出到 `generated/` 子目录，不入库（可随时重跑）。

---

> 📌 [返回总览](../README.md) ｜ [学习路线图](../ROADMAP.md)
