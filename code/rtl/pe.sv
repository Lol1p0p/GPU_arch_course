// pe.sv — 单个脉动阵列 PE (Processing Element), Output Stationary
// Ch08/Ch09 配套。iverilog -g2012 兼容。
//
// 功能(每拍):
//   acc <= acc + a_in * b_in      // 乘累加 (OS: acc 固定, 持有部分和)
//   a_out <= a_in                 // 向右转发 (A 行流向右)
//   b_out <= b_in                 // 向下转发 (B 列流向下)
//   valid: 本拍是否有有效乘加 (高电平=活跃)
//
// 复位时 acc 清零。clear 用于新一轮计算前清空 acc。

`default_nettype none
module pe #(
    parameter int WIDTH = 16              // 数据位宽 (定点或 INT)
) (
    input  wire                  clk,
    input  wire                  rst,
    input  wire                  clear,    // 清空 acc
    input  wire signed [WIDTH-1:0] a_in,
    input  wire signed [WIDTH-1:0] b_in,
    output wire signed [WIDTH-1:0] a_out,
    output wire signed [WIDTH-1:0] b_out,
    output reg  signed [2*WIDTH-1:0] acc,  // 累加器 (双倍位宽防溢出)
    output reg                    valid    // 本拍有效乘加
);
    // 乘法: 有符号
    wire signed [2*WIDTH-1:0] product = a_in * b_in;

    always @(posedge clk) begin
        if (rst) begin
            acc   <= 0;
            valid <= 1'b0;
        end else if (clear) begin
            acc   <= 0;
            valid <= 1'b0;
        end else begin
            acc   <= acc + product;     // OS: 部和留在 PE 累加
            valid <= (a_in != 0) | (b_in != 0);  // 简化: 非零即活跃
        end
    end

    // 转发 (寄存器打一拍, 形成脉动流)
    reg signed [WIDTH-1:0] a_reg, b_reg;
    always @(posedge clk) begin
        if (rst) begin
            a_reg <= 0;
            b_reg <= 0;
        end else begin
            a_reg <= a_in;
            b_reg <= b_in;
        end
    end
    assign a_out = a_reg;
    assign b_out = b_reg;
endmodule
`default_nettype wire
