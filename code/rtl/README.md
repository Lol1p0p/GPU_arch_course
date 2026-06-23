# 🔌 RTL 硬件层（code/rtl/）

本目录是用 SystemVerilog 实现脉动阵列（PE → 阵列 → 控制 → testbench）与存储子系统（FIFO / 双缓冲）的代码，用 iverilog 仿真可查看波形。本机检测到**无 iverilog**，当前作为代码阅读材料；装上 iverilog 后即可仿真。

## 状态

✅ **已填充**：脉动阵列三件套（pe / systolic_array / tb_systolic）与存储子系统（fifo / double_buffer + 各自 testbench）均已就绪。

## 设计原则

- 参数化设计：阵列尺寸 N、FIFO 深度、双缓冲大小均可配置（`parameter N = 4` 等）
- 自校验 testbench：每个模块都配独立 testbench，自动比对 RTL 输出与软件黄金参考，不符则报错
- `$dumpfile` 生成 VCD 波形，供 GTKWave 查看
- iverilog 兼容：避免 SystemVerilog 高级语法，用 `-g2012` 标准

## 与讲义的对应关系

- `pe.sv` — 单个乘加单元（Processing Element）（Ch08）
- `systolic_array.sv` — N×N 二维脉动阵列，Output Stationary（Ch08）
- `tb_systolic.sv` — 阵列自校验 testbench（Ch08）
- `fifo.sv` — 输入/输出 FIFO，满/空保护、计数（Ch09）
- `tb_fifo.sv` — FIFO 自校验 testbench（复位态 / 满读空写保护 / 并发读写）
- `double_buffer.sv` — 双缓冲 ping-pong（Ch09）
- `tb_double_buffer.sv` — 双缓冲自校验 testbench（乒乓交换 / 时序校验）

## 快速开始（需 iverilog）

```bash
# 有 make + iverilog 时
make sim         # Ch08: 仿真脉动阵列 (自校验)
make sim_mem     # Ch09: 仿真 FIFO + 双缓冲 (各带自校验)
make all         # 两者都跑
make wave        # 仿真并生成 wave.vcd，可用 GTKWave 打开

# 无 make 时，手动命令：
iverilog -g2012 -o sim tb_systolic.sv systolic_array.sv pe.sv
vvp sim
```

> 没有 iverilog？运行 `python tools/check_env.py` 查看环境；RTL 章节可作为代码阅读，不阻断主线学习。

---

> 📌 [返回总览](../../README.md) ｜ [学习路线图](../../ROADMAP.md)
