# Makefile for RTL 脉动阵列 (Ch08/Ch09)
# 需要 iverilog + vvp。本机无 iverilog 时会给出提示。
#
# 用法:
#   make sim       # 编译并仿真 systolic 阵列 (自校验)
#   make sim_mem   # 编译并仿真存储子系统 (FIFO + 双缓冲, Ch09)
#   make all       # sim + sim_mem
#   make wave      # 仿真并生成 wave.vcd (用 GTKWave 打开)
#   make clean

RTL_SYS = systolic_array.sv pe.sv
TB_SYS  = tb_systolic.sv
TB_DB   = tb_double_buffer.sv
TB_FIFO = tb_fifo.sv

SIM     = sim_sys
SIM_DB  = sim_db
SIM_FIFO= sim_fifo
VVP = vvp

.PHONY: all sim sim_mem wave clean check

all: sim sim_mem

check:
	@command -v iverilog >/dev/null 2>&1 || { \
	  echo "=========================================="; \
	  echo " 未找到 iverilog。安装方法:"; \
	  echo "   Windows: choco install iverilog  (或下载 OSS CAD Suite)"; \
	  echo "   Linux:   sudo apt install iverilog"; \
	  echo "   macOS:   brew install icarus-verilog"; \
	  echo " 本机可作代码阅读; 装好后 make sim 即可仿真。"; \
	  echo "=========================================="; \
	  exit 1; }

# Ch08: 脉动阵列 (PE + 阵列 + testbench)
sim: check
	iverilog -g2012 -o $(SIM) $(TB_SYS) $(RTL_SYS)
	$(VVP) $(SIM)

# Ch09: 存储子系统 (双缓冲 + FIFO, 各带自校验 testbench)
sim_mem: check
	iverilog -g2012 -o $(SIM_DB) $(TB_DB) double_buffer.sv
	$(VVP) $(SIM_DB)
	iverilog -g2012 -o $(SIM_FIFO) $(TB_FIFO) fifo.sv
	$(VVP) $(SIM_FIFO)

wave: check
	iverilog -g2012 -o $(SIM) $(TB_SYS) $(RTL_SYS)
	$(VVP) $(SIM) -lxt2

clean:
	rm -f $(SIM) $(SIM_DB) $(SIM_FIFO) wave.vcd *.vcd *.lxt
