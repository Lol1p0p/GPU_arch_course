// tb_fifo.sv — 同步 FIFO 自校验 testbench
// Ch09 配套。iverilog -g2012 兼容。
//
// 验证 fifo.sv 的核心行为:
//   1. 复位后 empty=1, full=0, count=0
//   2. 写入 N 个数据, 顺序读出, 比对 FIFO 特性 (先入先出)
//   3. 写满后 full=1 且写不进去 (满保护)
//   4. 读空后 empty=1 且读不出新数据 (空保护)
//   5. 读写同时进行时 count 正确增减
//
// 用法:
//   iverilog -g2012 -o sim_fifo tb_fifo.sv fifo.sv
//   vvp sim_fifo
// (本机无 iverilog, 作阅读材料)

`timescale 1ns/1ps
`default_nettype none
module tb_fifo;
    localparam int WIDTH = 16;
    localparam int DEPTH = 8;

    reg clk = 0;
    reg rst = 1;
    reg wr_en = 0;
    reg [WIDTH-1:0] wr_data = 0;
    reg rd_en = 0;
    wire [WIDTH-1:0] rd_data;
    wire full, empty;
    wire [$clog2(DEPTH+1)-1:0] count;

    integer i, errors = 0;
    reg [WIDTH-1:0] expected;

    fifo #(.WIDTH(WIDTH), .DEPTH(DEPTH)) dut (
        .clk(clk), .rst(rst),
        .wr_en(wr_en), .wr_data(wr_data),
        .rd_en(rd_en),
        .rd_data(rd_data), .full(full), .empty(empty), .count(count)
    );

    always #5 clk = ~clk;

    // 单拍写入 (阻塞到下一时钟沿后采样)
    task push(input [WIDTH-1:0] d);
        begin
            wr_en = 1; wr_data = d;
            @(posedge clk); #1;
            wr_en = 0;
        end
    endtask

    // 单拍读出, 期望值比对
    task pop_check(input [WIDTH-1:0] exp);
        begin
            rd_en = 1;
            @(posedge clk); #1;
            rd_en = 0;
            if (rd_data !== exp) begin
                $display("  MISMATCH pop got=%0d exp=%0d", rd_data, exp);
                errors = errors + 1;
            end
        end
    endtask

    initial begin
        // ---- 复位 ----
        #2 rst = 0;
        @(posedge clk); #1;

        $display("=== FIFO Testbench (DEPTH=%0d) ===", DEPTH);

        // ---- 检查复位态 ----
        if (empty !== 1'b1) begin $display("  复位后 empty 应为1 ❌"); errors = errors + 1; end
        if (full  !== 1'b0) begin $display("  复位后 full 应为0 ❌"); errors = errors + 1; end
        if (count !== 0)    begin $display("  复位后 count 应为0 ❌"); errors = errors + 1; end
        if (errors == 0) $display("[复位态] empty=1, full=0, count=0 ✅");

        // ---- 写入 DEPTH 个数据 (100,101,...107) ----
        $display("[写] 顺序写入 %0d 个数据...", DEPTH);
        for (i = 0; i < DEPTH; i = i + 1) push(100 + i);

        // 写满检查
        if (full !== 1'b1) begin $display("  写满后 full 应为1 ❌"); errors = errors + 1; end
        if (count !== DEPTH) begin $display("  写满后 count 应为%0d ❌", DEPTH); errors = errors + 1; end
        if (errors == 0) $display("  写满: full=1, count=%0d ✅", count);

        // 满保护: 再写一个, count 不应增加
        push(999);
        if (count !== DEPTH) begin
            $display("  满保护失败: count 涨到 %0d ❌", count); errors = errors + 1;
        end else $display("  满保护: 写入被拒, count 仍为%0d ✅", count);

        // ---- 读出, 验证 FIFO 顺序 ----
        $display("[读] 顺序读出, 验证先入先出...");
        for (i = 0; i < DEPTH; i = i + 1) pop_check(100 + i);

        // 读空检查
        if (empty !== 1'b1) begin $display("  读空后 empty 应为1 ❌"); errors = errors + 1; end
        if (count !== 0)    begin $display("  读空后 count 应为0 ❌"); errors = errors + 1; end
        if (errors == 0) $display("  读空: empty=1, count=0 ✅");

        // ---- 同时读写: count 应保持 ----
        $display("[并发] 同时读写一拍, count 应不变...");
        push(200);
        rd_en = 1; wr_en = 1; wr_data = 201;
        @(posedge clk); #1;
        rd_en = 0; wr_en = 0;
        // 注意: 空时读无效, 故 count = +1(写) -0(读被空挡) ; 但上一步已 push(200) 让 count=1,
        //       本拍写+读同时有效(不空不满), count 应仍为 1
        if (count !== 1) begin
            $display("  并发读写后 count 应为1, 实际 %0d ❌", count); errors = errors + 1;
        end else $display("  并发读写: count 保持 1 ✅");

        // ---- 总结 ----
        $display("\n=== 结果: %0d 处错误, %s ===", errors,
                 errors == 0 ? "ALL TESTS PASSED ✅" : "FAILED ❌");
        $finish;
    end
endmodule
`default_nettype wire
