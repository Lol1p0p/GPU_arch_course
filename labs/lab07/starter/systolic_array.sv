// TODO 2: systolic_array.sv — N×N Output Stationary 阵列
// 用 generate 把 N×N 个 pe 连成网格:
//   a_in[i] 注入 PE[i][0], a 流向右 (PE[i][j].a_out -> PE[i][j+1].a_in)
//   b_in[j] 注入 PE[0][j], b 流向下 (PE[i][j].b_out -> PE[i+1][j].b_in)
//   acc[i][j] 即 C[i][j]
// 参考 code/rtl/systolic_array.sv。

`default_nettype none
module systolic_array #(parameter int N = 4, parameter int WIDTH = 16) (
    input  wire                                clk,
    input  wire                                rst,
    input  wire                                clear,
    input  wire signed [WIDTH-1:0]             a_in  [N],
    input  wire signed [WIDTH-1:0]             b_in  [N],
    output wire signed [2*WIDTH-1:0]           acc   [N][N],
    output wire signed [WIDTH-1:0]             a_out [N],
    output wire signed [WIDTH-1:0]             b_out [N]
);
    // TODO: 用 generate 实例化 N×N 个 pe 并互连
    // 提示: 用 a_w[N][N+1], b_w[N+1][N] 互连网

endmodule
`default_nettype wire
