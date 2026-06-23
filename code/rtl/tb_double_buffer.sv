// tb_double_buffer.sv — 双缓冲 ping-pong 自校验 testbench
// Ch09 配套。iverilog -g2012 兼容。
//
// 验证 double_buffer.sv 的 ping-pong 行为:
//   1. 复位: which=0, buf0=加载侧, buf1=计算侧
//   2. 向加载侧(buf0)写入测试向量, 同时从计算侧(buf1, 应为旧值)读
//   3. load_done 触发交换, 之后读到的应是 buf0 的内容
//   4. 检查 swap_ack 时序与数据正确性
//
// 用法:
//   iverilog -g2012 -o sim_db tb_double_buffer.sv double_buffer.sv
//   vvp sim_db
// (本机无 iverilog, 作阅读材料)

`timescale 1ns/1ps
`default_nettype none
module tb_double_buffer;
    localparam int WIDTH = 16;
    localparam int SIZE  = 8;

    reg clk = 0;
    reg rst = 1;
    reg load_wr = 0;
    reg [$clog2(SIZE)-1:0] load_addr = 0;
    reg [WIDTH-1:0] load_data = 0;
    reg load_done = 0;
    reg compute_rd = 0;
    reg [$clog2(SIZE)-1:0] compute_addr = 0;
    wire [WIDTH-1:0] compute_data;
    wire swap_ack;

    integer i, errors = 0;

    double_buffer #(.WIDTH(WIDTH), .SIZE(SIZE)) dut (
        .clk(clk), .rst(rst),
        .load_wr(load_wr), .load_addr(load_addr), .load_data(load_data),
        .load_done(load_done),
        .compute_rd(compute_rd), .compute_addr(compute_addr),
        .compute_data(compute_data),
        .swap_ack(swap_ack)
    );

    always #5 clk = ~clk;

    // 预期值数组
    reg [WIDTH-1:0] expectedA [0:SIZE-1];  // 第一轮写入 buf0 的向量
    reg [WIDTH-1:0] expectedB [0:SIZE-1];  // 第二轮写入的向量

    // 读出当前计算侧所有元素, 与 expected 比对
    task check_computeside(input [WIDTH-1:0] exp [0:SIZE-1], input [127:0] tag);
        integer errs;
        begin
            errs = 0;
            compute_rd = 1;
            for (i = 0; i < SIZE; i = i + 1) begin
                compute_addr = i[$clog2(SIZE)-1:0];
                @(posedge clk); #1;
                if (compute_data !== exp[i]) begin
                    $display("  MISMATCH [%0s] addr=%0d got=%0d exp=%0d", tag, i, compute_data, exp[i]);
                    errs = errs + 1;
                end
            end
            compute_rd = 0;
            errors = errors + errs;
            if (errs == 0) $display("  [%0s] 计算侧 %0d 个元素全部正确 ✅", tag, SIZE);
            else           $display("  [%0s] %0d 处不匹配 ❌", tag, errs);
        end
    endtask

    initial begin
        // 准备测试向量
        for (i = 0; i < SIZE; i = i + 1) begin
            expectedA[i] = i * 2 + 1;       // 1,3,5,7,9,11,13,15
            expectedB[i] = 100 + i;         // 100..107
        end

        // ---- 复位 ----
        #2 rst = 0;
        @(posedge clk); #1;

        // ---- 第一轮: 写 buf0(加载侧), 此时计算侧是 buf1(复位后为0) ----
        $display("=== Double Buffer Testbench (SIZE=%0d) ===", SIZE);
        $display("[轮1] 向加载侧写入向量A...");
        load_wr = 1;
        for (i = 0; i < SIZE; i = i + 1) begin
            load_addr = i[$clog2(SIZE)-1:0];
            load_data = expectedA[i];
            @(posedge clk); #1;
        end
        load_wr = 0;
        // 请求交换
        load_done = 1;
        @(posedge clk); #1;   // swap_pending 置1
        load_done = 0;
        @(posedge clk); #1;   // which 翻转, swap_pending 清0
        if (swap_ack === 1'b0)
            $display("  swap_ack 在交换后已清零 ✅");
        else begin
            $display("  swap_ack 时序异常 ❌"); errors = errors + 1;
        end

        // 交换后, 计算侧应指向 buf0(刚写的向量A)
        check_computeside(expectedA, "交换后读A");

        // ---- 第二轮: 写新的加载侧(此时是buf1), 同时计算侧(buf0)还是A ----
        $display("\n[轮2] 乒乓: 向加载侧写入向量B, 计算侧仍应是A...");
        load_wr = 1;
        for (i = 0; i < SIZE; i = i + 1) begin
            load_addr = i[$clog2(SIZE)-1:0];
            load_data = expectedB[i];
            @(posedge clk); #1;
        end
        load_wr = 0;
        // 交换前确认计算侧还是 A (写不影响计算侧)
        check_computeside(expectedA, "写B时计算侧仍A");

        // 请求交换
        load_done = 1; @(posedge clk); #1; load_done = 0;
        @(posedge clk); #1;   // which 翻转

        // 现在计算侧应为 B
        check_computeside(expectedB, "再次交换后读B");

        // ---- 总结 ----
        $display("\n=== 结果: %0d 处错误, %s ===", errors,
                 errors == 0 ? "ALL TESTS PASSED ✅" : "FAILED ❌");
        $finish;
    end
endmodule
`default_nettype wire
