// Lab07 起手代码: SystemVerilog 脉动阵列
// 对应章节: Ch08, Ch09
// 目标: 实现 pe.sv (单个 PE) 和 systolic_array.sv (N×N 阵列),
//       配 tb_systolic.sv 自校验 (需 iverilog)。
//
// 用法:
//   iverilog -g2012 -o sim tb_systolic.sv systolic_array.sv pe.sv
//   vvp sim
// (本机无 iverilog, 作代码阅读)

// ===========================================================================
// TODO 1: pe.sv — 单个 PE
// ===========================================================================
// 功能(每拍):
//   acc <= acc + a_in * b_in   (OS: 部分和留 PE 累加)
//   a_out <= a_in              (向右转发)
//   b_out <= b_in              (向下转发)
//   valid: 本拍是否有效乘加
// rst/clear 时 acc 清零。
//
// 在下方填代码, 或参考 code/rtl/pe.sv。

`default_nettype none
module pe #(parameter int WIDTH = 16) (
    input  wire                    clk,
    input  wire                    rst,
    input  wire                    clear,
    input  wire signed [WIDTH-1:0]   a_in,
    input  wire signed [WIDTH-1:0]   b_in,
    output wire signed [WIDTH-1:0]   a_out,
    output wire signed [WIDTH-1:0]   b_out,
    output reg  signed [2*WIDTH-1:0] acc,
    output reg                      valid
);
    // TODO: 实现 acc 累加 + 转发寄存器
    // 提示: product = a_in * b_in; posedge clk 时 acc <= acc + product

endmodule
`default_nettype wire
