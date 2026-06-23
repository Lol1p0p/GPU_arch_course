// double_buffer.sv — 双缓冲 (Ping-Pong), 让计算与加载重叠
// Ch09 配套。iverilog -g2012 兼容。
//
// 思想: 两份 buffer (A/B) 乒乓。一块被计算单元读, 另一块被加载单元写,
//       下一拍段交换, 实现 load 与 compute 重叠, 隐藏访存延迟。
//
// 接口:
//   load 数据进 "加载侧", compute 从 "计算侧" 读。
//   swap 脉冲交换两侧角色。

`default_nettype none
module double_buffer #(
    parameter int WIDTH = 16,
    parameter int SIZE  = 16        // 每份 buffer 的元素数
) (
    input  wire                  clk,
    input  wire                  rst,
    // 加载口 (写)
    input  wire                  load_wr,
    input  wire [$clog2(SIZE)-1:0] load_addr,
    input  wire [WIDTH-1:0]      load_data,
    input  wire                  load_done,   // 加载完成, 请求交换
    // 计算口 (读)
    input  wire                  compute_rd,
    input  wire [$clog2(SIZE)-1:0] compute_addr,
    output wire [WIDTH-1:0]      compute_data,
    // 控制
    output wire                  swap_ack     // 交换完成 (一拍)
);
    reg [WIDTH-1:0] buf0 [0:SIZE-1];
    reg [WIDTH-1:0] buf1 [0:SIZE-1];
    reg which;   // 0: buf0=加载侧 buf1=计算侧; 1: 反之

    // 当前加载侧/计算侧读出
    wire [WIDTH-1:0] rd0, rd1;
    assign rd0 = buf0[compute_addr];
    assign rd1 = buf1[compute_addr];
    assign compute_data = which ? rd0 : rd1;

    reg swap_pending;
    assign swap_ack = swap_pending;

    always @(posedge clk) begin
        if (rst) begin
            which <= 0;
            swap_pending <= 0;
        end else begin
            // 加载写: 写入当前加载侧
            if (load_wr) begin
                if (which == 0) buf0[load_addr] <= load_data;
                else            buf1[load_addr] <= load_data;
            end
            // 加载完成 -> 请求交换 (下一拍生效)
            if (load_done) swap_pending <= 1;
            else if (swap_pending) begin
                which <= ~which;
                swap_pending <= 0;
            end
        end
    end
endmodule
`default_nettype wire
