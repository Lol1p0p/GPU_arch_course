// systolic_array.sv — N×N Output Stationary 脉动阵列
// Ch08 配套。iverilog -g2012 兼容。
//
// C = A * B, A:N×N, B:N×N。OS 数据流:
//   A 的第 i 行从左侧注入 PE[i][0], 逐列向右流
//   B 的第 j 列从顶部注入 PE[0][j], 逐行向下流
//   注入延迟: A 行 i 延迟 i 拍, B 列 j 延迟 j 拍 -> wavefront 对角线
//   PE[i][j].acc 累加后 = C[i][j]
//
// 总周期 = 3N - 2 (M=N=N, K=N -> M+N+K-2)。
// 外部需提供延迟注入的 a_feed[N][N], b_feed[N][N] (已含延迟)。

`default_nettype none
module systolic_array #(
    parameter int N = 4,           // 阵列边长
    parameter int WIDTH = 16
) (
    input  wire                                clk,
    input  wire                                rst,
    input  wire                                clear,
    // 每拍从左/上注入一列/一行 (调用方负责延迟对齐)
    input  wire signed [WIDTH-1:0]             a_in  [N],  // a_in[i] 注入 PE[i][0]
    input  wire signed [WIDTH-1:0]             b_in  [N],  // b_in[j] 注入 PE[0][j]
    // 输出: 各 PE 的累加结果
    output wire signed [2*WIDTH-1:0]           acc   [N][N],
    output wire signed [WIDTH-1:0]             a_out [N],  // 最右列流出 (可忽略)
    output wire signed [WIDTH-1:0]             b_out [N]   // 最底行流出 (可忽略)
);
    // 内部互连网: a_w[i][j], b_w[i][j] 连接 PE
    wire signed [WIDTH-1:0] a_w [N][N+1];   // [i][0]=a_in[i], [i][j+1]=PE[i][j].a_out
    wire signed [WIDTH-1:0] b_w [N+1][N];   // [0][j]=b_in[j], [i+1][j]=PE[i][j].b_out
    wire signed [WIDTH-1:0] pe_aout [N][N];
    wire signed [WIDTH-1:0] pe_bout [N][N];
    wire        [2*WIDTH-1:0] pe_acc [N][N];
    wire        pe_valid [N][N];

    genvar i, j;
    generate
        for (i = 0; i < N; i = i + 1) begin : row
            // 左边缘注入
            assign a_w[i][0] = a_in[i];
            for (j = 0; j < N; j = j + 1) begin : col
                // PE 实例
                pe #(.WIDTH(WIDTH)) u_pe (
                    .clk(clk), .rst(rst), .clear(clear),
                    .a_in(a_w[i][j]),
                    .b_in(b_w[i][j]),
                    .a_out(pe_aout[i][j]),
                    .b_out(pe_bout[i][j]),
                    .acc(pe_acc[i][j]),
                    .valid(pe_valid[i][j])
                );
                // 横向连接: 本 PE 的 a_out -> 右邻的 a_in
                assign a_w[i][j+1] = pe_aout[i][j];
                // 纵向连接: 本 PE 的 b_out -> 下邻的 b_in
                assign b_w[i+1][j] = pe_bout[i][j];
                // 输出
                assign acc[i][j] = pe_acc[i][j];
            end
            // 最右列流出
            assign a_out[i] = pe_aout[i][N-1];
        end
        // 顶边缘注入
        for (j = 0; j < N; j = j + 1) begin : topin
            assign b_w[0][j] = b_in[j];
        end
        // 最底行流出
        for (j = 0; j < N; j = j + 1) begin : botout
            assign b_out[j] = pe_bout[N-1][j];
        end
    endgenerate
endmodule
`default_nettype wire
