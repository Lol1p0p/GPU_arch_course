// tb_systolic.sv — 脉动阵列自校验 testbench
// Ch08 配套。iverilog -g2012 兼容。
//
// 生成随机 A、B, 按延迟注入阵列, 跑完后比对 acc 与软件参考 A*B。
// 用法:
//   iverilog -g2012 -o sim tb_systolic.sv systolic_array.sv pe.sv
//   vvp sim
// (本机无 iverilog, 作阅读材料)

`timescale 1ns/1ps
`default_nettype none
module tb_systolic;
    localparam int N = 4;
    localparam int WIDTH = 8;
    localparam int T = 3*N - 2;     // 总周期 = M+N+K-2 = 3N-2

    reg clk = 0;
    reg rst = 1;
    reg clear = 0;
    always #5 clk = ~clk;           // 100MHz

    reg signed [WIDTH-1:0] a_in [N];
    reg signed [WIDTH-1:0] b_in [N];
    wire signed [2*WIDTH-1:0] acc [N][N];
    wire signed [WIDTH-1:0] a_out [N];
    wire signed [WIDTH-1:0] b_out [N];

    systolic_array #(.N(N), .WIDTH(WIDTH)) dut (
        .clk(clk), .rst(rst), .clear(clear),
        .a_in(a_in), .b_in(b_in),
        .acc(acc), .a_out(a_out), .b_out(b_out)
    );

    // 软件参考矩阵
    integer A_ref [N][N];
    integer B_ref [N][N];
    integer C_ref [N][N];
    integer i, j, k, t;

    // 延迟注入序列: feed[t][i] = 第 t 拍注入第 i 行/列的值
    reg signed [WIDTH-1:0] a_feed [0:T][N];
    reg signed [WIDTH-1:0] b_feed [0:T][N];

    initial begin
        // 1. 生成随机 A、B (小整数便于核对)
        for (i = 0; i < N; i = i + 1)
            for (j = 0; j < N; j = j + 1) begin
                A_ref[i][j] = ($random % 5);
                B_ref[i][j] = ($random % 5);
            end

        // 2. 软件参考 C = A*B
        for (i = 0; i < N; i = i + 1)
            for (j = 0; j < N; j = j + 1) begin
                C_ref[i][j] = 0;
                for (k = 0; k < N; k = k + 1)
                    C_ref[i][j] = C_ref[i][j] + A_ref[i][k] * B_ref[k][j];
            end

        // 3. 构造延迟注入序列
        //    A[i][k] 在第 (i+k) 拍注入第 i 行
        //    B[k][j] 在第 (j+k) 拍注入第 j 列
        for (t = 0; t <= T; t = t + 1)
            for (i = 0; i < N; i = i + 1) begin
                a_feed[t][i] = 0;
                b_feed[t][i] = 0;
            end
        for (i = 0; i < N; i = i + 1)
            for (k = 0; k < N; k = k + 1) begin
                t = i + k;
                if (t <= T) a_feed[t][i] = A_ref[i][k];
            end
        for (j = 0; j < N; j = j + 1)
            for (k = 0; k < N; k = k + 1) begin
                t = j + k;
                if (t <= T) b_feed[t][j] = B_ref[k][j];
            end

        // 4. 初始化注入为 0
        for (i = 0; i < N; i = i + 1) begin
            a_in[i] = 0;
            b_in[i] = 0;
        end

        // 5. 复位: 先让 rst=1 覆盖一个 posedge, 再释放 + clear
        @(posedge clk); #1;     // 这个沿 rst=1, 所有 PE 寄存器清零
        rst = 0;
        clear = 1;
        @(posedge clk); #1;     // 这个沿 clear=1, 清空 acc
        clear = 0;

        // 6. 逐拍注入, 跑 T 拍
        for (t = 0; t <= T; t = t + 1) begin
            for (i = 0; i < N; i = i + 1) begin
                a_in[i] = a_feed[t][i];
                b_in[i] = b_feed[t][i];
            end
            @(posedge clk); #1;
        end

        // 7. 再等几拍让最后的数据流到位
        repeat (N) @(posedge clk); #1;

        // 8. 校验
        $display("=== Systolic Array Testbench (N=%0d) ===", N);
        $display("A =");
        for (i = 0; i < N; i = i + 1) begin
            for (j = 0; j < N; j = j + 1) $write("%0d ", A_ref[i][j]);
            $write("\n");
        end
        $display("B =");
        for (i = 0; i < N; i = i + 1) begin
            for (j = 0; j < N; j = j + 1) $write("%0d ", B_ref[i][j]);
            $write("\n");
        end
        $display("RTL C =");
        for (i = 0; i < N; i = i + 1) begin
            for (j = 0; j < N; j = j + 1) $write("%0d ", acc[i][j]);
            $write("\n");
        end
        $display("Reference C =");
        for (i = 0; i < N; i = i + 1) begin
            for (j = 0; j < N; j = j + 1) $write("%0d ", C_ref[i][j]);
            $write("\n");
        end

        // 比对
        begin : check
            integer errors = 0;
            for (i = 0; i < N; i = i + 1)
                for (j = 0; j < N; j = j + 1)
                    if (acc[i][j] !== C_ref[i][j])
                        errors = errors + 1;
            if (errors == 0)
                $display("\nALL TESTS PASSED ✅");
            else
                $display("\n%0d MISMATCHES ❌", errors);
        end

        $finish;
    end
endmodule
`default_nettype wire
