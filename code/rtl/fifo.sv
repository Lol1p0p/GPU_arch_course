// fifo.sv — 同步 FIFO (First-In First-Out), 平滑突发访问 / 解耦时序
// Ch09 配套。iverilog -g2012 兼容。
//
// 用途: DRAM 突发写入 -> 阵列匀速读出。FIFO 吸收速率差, 防止阵列饿死。
// 特性: 同步读写, 满/空标志, 可参数化深度与位宽。

`default_nettype none
module fifo #(
    parameter int WIDTH = 16,
    parameter int DEPTH = 8         // 必须是 2 的幂 (用二进制指针)
) (
    input  wire                  clk,
    input  wire                  rst,
    input  wire                  wr_en,
    input  wire [WIDTH-1:0]      wr_data,
    input  wire                  rd_en,
    output wire [WIDTH-1:0]      rd_data,
    output wire                  full,
    output wire                  empty,
    output wire [$clog2(DEPTH+1)-1:0] count   // 当前元素数
);
    reg [WIDTH-1:0] mem [0:DEPTH-1];
    reg [$clog2(DEPTH)-1:0] wr_ptr, rd_ptr;
    reg [$clog2(DEPTH+1)-1:0] cnt;

    assign full  = (cnt == DEPTH);
    assign empty = (cnt == 0);
    assign count = cnt;
    assign rd_data = mem[rd_ptr];

    always @(posedge clk) begin
        if (rst) begin
            wr_ptr <= 0;
            rd_ptr <= 0;
            cnt    <= 0;
        end else begin
            // 写 (不满且写使能)
            if (wr_en && !full) begin
                mem[wr_ptr] <= wr_data;
                wr_ptr <= wr_ptr + 1;
            end
            // 读 (不空且读使能)
            if (rd_en && !empty) begin
                rd_ptr <= rd_ptr + 1;
            end
            // 计数更新
            case ({wr_en && !full, rd_en && !empty})
                2'b10: cnt <= cnt + 1;   // 只写
                2'b01: cnt <= cnt - 1;   // 只读
                default: ;               // 都写都读 / 都不: 不变
            endcase
        end
    end
endmodule
`default_nettype wire
