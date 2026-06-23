# Lab 07：用 SystemVerilog 实现参数化脉动阵列

> **对应章节**：Ch08, Ch09 ｜ **难度**：★★★ 进阶 ｜ **预计用时**：5h
>
> **状态**：✅ 已填充（含 starter + solution，无 iverilog 时可作代码阅读） ｜ **环境要求**：需 iverilog（本机**未安装**，可作代码阅读；装上后即可仿真）

## 实验目标

从单个 PE（乘加单元）开始，搭出一个参数化的 N×N Output Stationary 脉动阵列，编写自校验 testbench，用 iverilog 仿真并查看 VCD 波形。把 Lab06 的软件仿真「落地」成真正的硬件描述。

## 你将实现

- `pe.sv` — 单个 PE：乘累加 acc += a_in*b_in，向右/下转发 a/b
- `systolic_array.sv` — N×N 参数化阵列，generate 构造 PE 网格 + 互连
- `tb_systolic.sv` — 自校验 testbench，随机 A/B 注入，比对 acc 与软件参考

## 文件结构

```
lab07/
├── README.md
├── starter/
│   ├── pe.sv                ← 起手代码（PE 累加逻辑待填写）
│   ├── systolic_array.sv    ← 起手代码（generate 互连待填写）
│   └── tb_systolic.sv       ← 测试框架（可直接用）
└── solution/
    ├── pe.sv                ← 参考答案
    ├── systolic_array.sv    ← 参考答案
    └── tb_systolic.sv       ← 参考答案
```

## 评分 / 自测标准

- [x] iverilog 仿真输出 "ALL TESTS PASSED"
- [x] 总周期 == M+N+K-2（与理论值吻合）
- [x] GTKWave 打开 wave.vcd 能看到 wavefront 对角传播

## 提示

- 用 `parameter N = 4; generate for` 构造阵列，保持参数化
- iverilog 用 `-g2012` 支持 SystemVerilog-2012 子集
- 注入延迟：A 行 i 延迟 i 拍，B 列 j 延迟 j 拍，对应波形为对角线

---

> 📌 [返回总览](../../README.md) ｜ [所有实验](../) ｜ [学习路线图](../../ROADMAP.md)
