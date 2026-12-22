# Tang Nano 20K bitstream for mac_engine + UART harness (fpga/top.sv), open-source flow:
#   sv2v -> yosys synth_gowin -> nextpnr-himbaechel -> gowin_pack -> openFPGALoader
#   make            build impl/ane.fs
#   make soc-oss    build impl/ane_soc.fs (PicoRV32 4-tile ANE SoC)
#   make ypcb-smoke     build M2 for an attached Xilinx YPCB via Vivado/DLC10 (read: ypcb-smoke-read)
#   make ypcb-m1-smoke  build M1 for the attached Xilinx YPCB (read: ypcb-m1-read)
#   make flash      load into SRAM (volatile)
#   make C=27       UART clocks per bit at 27 MHz: 18 = 1.5 Mbaud (default), 27 = 1 Mbaud
#                   (3 Mbaud, C=9, works too but the BL616 bridge limits throughput anyway)
OSS ?= $(HOME)/oss-cad-suite
VIVADO ?= vivado
VERILATOR ?= verilator
PYTHON ?= python3
C   ?= 18
B   := impl
SRC := top.sv $(wildcard ../rtl/core/*.sv)
SOC_SRC := tang_nano_20k_top.sv $(wildcard ../rtl/soc/*.sv) $(wildcard ../rtl/soc/*.v) $(wildcard ../rtl/core/*.sv)

$(B)/ane.fs: $(B)/pnr.json
	$(OSS)/bin/gowin_pack -d GW2A-18C -o $@ $<

$(B)/pnr.json: $(B)/syn.json tangnano20k.cst
	$(OSS)/bin/nextpnr-himbaechel --json $< --write $@ --device GW2AR-LV18QN88C8/I7 \
		--vopt family=GW2A-18C --vopt cst=tangnano20k.cst --freq 27 2>&1 | tee $(B)/pnr.log; \
		exit $${PIPESTATUS[0]}

$(B)/C.$(C):
	mkdir -p $(B); rm -f $(B)/C.*; touch $@

$(B)/syn.json: $(SRC) Makefile $(B)/C.$(C)
	sv2v $(SRC) -w $(B)/ane.v
	$(OSS)/bin/yosys -q -l $(B)/syn.log -p "read_verilog $(B)/ane.v; chparam -set C $(C) top; synth_gowin -top top -json $@"

flash: $(B)/ane.fs
	openFPGALoader -b tangnano20k $<

# PicoRV32 4-tile ANE SoC (fpga/tang_nano_20k_top.sv), same open-source flow.
soc-oss: $(B)/ane_soc.fs

$(B)/ane_soc.fs: $(B)/soc_pnr.json
	$(OSS)/bin/gowin_pack -d GW2A-18C -o $@ $<

$(B)/soc_pnr.json: $(B)/soc_syn.json tang_nano_20k.cst
	$(OSS)/bin/nextpnr-himbaechel --json $< --write $@ --device GW2AR-LV18QN88C8/I7 \
		--vopt family=GW2A-18C --vopt cst=tang_nano_20k.cst --freq 27 2>&1 | tee $(B)/soc_pnr.log; \
		exit $${PIPESTATUS[0]}

$(B)/soc_syn.json: $(SOC_SRC) Makefile
	sv2v $(SOC_SRC) -w $(B)/soc.v
	$(OSS)/bin/yosys -q -l $(B)/soc_syn.log -p "read_verilog $(B)/soc.v; synth_gowin -top tang_nano_20k_top -json $@"

flash-soc-oss: $(B)/ane_soc.fs
	openFPGALoader -b tangnano20k $<

# YPCB (XC7K480T) smoke test for the same rtl/core ANE engine.  This is for
# the Xilinx DLC10 board, not the Gowin Tang Nano target above.
ypcb-smoke:
	$(VIVADO) -mode batch -nolog -nojournal -source ypcb/build.tcl

ypcb-smoke-read:
	$(VIVADO) -mode batch -nolog -nojournal -source ypcb/program_read.tcl

# M1/H13 on the XC7K480T YPCB, 12.5 MHz core clock.
.PHONY: ypcb-m1-check
ypcb-m1-check:
	tclsh ypcb_m1/test_smoke.tcl
	mkdir -p ypcb_m1/build
	iverilog -g2012 -s tb_smoke -y ../rtl/m1 -Y .sv -o ypcb_m1/build/tb_smoke.vvp \
	    ../rtl/m1/fp16_to_fp32.sv ypcb_m1/ypcb_m1_smoke.sv ypcb_m1/tb_smoke.sv
	timeout 15s vvp ypcb_m1/build/tb_smoke.vvp
	iverilog -g2012 -s tb_mac_config -y ../rtl/m1 -Y .sv -o ypcb_m1/build/tb_mac_config.vvp \
	    ../rtl/m1/fp16_to_fp32.sv ypcb_m1/tb_mac_config.sv
	timeout 15s vvp ypcb_m1/build/tb_mac_config.vvp
	iverilog -g2012 -s tb_dma -y ../rtl/m1 -Y .sv -o ypcb_m1/build/tb_dma.vvp \
	    ../rtl/m1/fp16_to_fp32.sv ../rtl/dma/m1_dma.sv ../sim/m1/tb_dma.sv
	timeout 15s vvp ypcb_m1/build/tb_dma.vvp
	iverilog -g2012 -s tb_axi_native -o ypcb_m1/build/tb_axi_native.vvp \
	    ../rtl/dma/axi_native.sv ../sim/m1/tb_axi_native.sv
	timeout 15s vvp ypcb_m1/build/tb_axi_native.vvp
	iverilog -g2012 -s tb_axi_native_cdc -o ypcb_m1/build/tb_axi_native_cdc.vvp \
	    ../rtl/dma/axi_native_cdc.sv ../sim/m1/tb_axi_native_cdc.sv
	timeout 15s vvp ypcb_m1/build/tb_axi_native_cdc.vvp

ypcb-m1-smoke:
	$(VIVADO) -mode batch -nolog -nojournal -source ypcb_m1/build.tcl

ypcb-m1-read:
	$(VIVADO) -mode batch -nolog -nojournal -source ypcb_m1/program_read.tcl

# Bulk matrix replay over JTAG-to-AXI on the XC7K480T.
ypcb-bulk-smoke:
	$(VIVADO) -mode batch -nolog -nojournal -source ypcb_m1/build.tcl -tclargs bulk

ypcb-bulk-program:
	$(VIVADO) -mode batch -nolog -nojournal -source ypcb_m1/program_bulk.tcl

ypcb-bulk4-program:
	$(VIVADO) -mode batch -nolog -nojournal -source ypcb_m1/program_bulk.tcl -tclargs bulk4

ypcb-bulk-check:
	$(VERILATOR) --binary --timing -j 4 -Wno-fatal --Mdir ypcb_m1/build/tb_bulk_v --top-module tb_bulk \
	    ypcb_m1/ypcb_bulk.sv ypcb_m1/tb_bulk.sv ../rtl/freeane/bulk_axi.sv ../rtl/freeane/bulk_replay.sv \
	    ../rtl/freeane/linear_engine.sv ../rtl/core/*.sv
	ypcb_m1/build/tb_bulk_v/Vtb_bulk

# External DDR3 bring-up (LiteDRAM core from the openTPU YPCB reference).
ypcb-ddr-smoke:
	$(VIVADO) -mode batch -nolog -nojournal -source ypcb_m1/build.tcl -tclargs ddr

ypcb-ddr-program:
	$(VIVADO) -mode batch -nolog -nojournal -source ypcb_m1/program_ddr.tcl

ypcb-ddr-check:
	$(VIVADO) -mode batch -nolog -nojournal -source ypcb_m1/replay_ddr.tcl

# M1 DMA over JTAG: dual-port memory, descriptor engine, host load/readback.
ypcb-dma-check:
	$(VERILATOR) --binary --timing -j 4 -Wno-fatal --Mdir ypcb_m1/build/tb_dma_board_v --top-module tb_dma_board \
	    ypcb_m1/ypcb_dma.sv ypcb_m1/tb_dma_board.sv ../rtl/dma/m1_dma.sv ../rtl/m1/*.sv
	ypcb_m1/build/tb_dma_board_v/Vtb_dma_board

ypcb-dma-smoke:
	$(VIVADO) -mode batch -nolog -nojournal -source ypcb_m1/build.tcl -tclargs dma

ypcb-dma-program:
	$(VIVADO) -mode batch -nolog -nojournal -source ypcb_m1/program_dma.tcl

ypcb-dma-repeat:
	mkdir -p build
	PYTHONPATH=.. $(PYTHON) -m silicon.dma_jtag --commands build/dma.commands
	$(VIVADO) -mode batch -nolog -nojournal -source ypcb_m1/replay_dma.tcl \
	    -tclargs build/dma.commands build/dma.readback
	PYTHONPATH=.. $(PYTHON) -m silicon.dma_jtag --check build/dma.readback

.PHONY: freeane-smoke freeane-read
freeane-smoke:
	$(VIVADO) -mode batch -nolog -nojournal -source ypcb_m1/build.tcl -tclargs freeane

freeane-read:
	$(VIVADO) -mode batch -nolog -nojournal -source ypcb_m1/program_read.tcl -tclargs freeane

soc:
	env DYLD_FRAMEWORK_PATH=/Applications/GowinIDE.app/Contents/Resources/Gowin_EDA/IDE/lib \
		DYLD_LIBRARY_PATH=/Applications/GowinIDE.app/Contents/Resources/Gowin_EDA/IDE/lib \
		/Applications/GowinIDE.app/Contents/Resources/Gowin_EDA/IDE/bin/gw_sh synth.tcl

flash-soc: $(B)/pnr/ane_tang_nano_20k.fs
	openFPGALoader -b tangnano20k $<

lint:
	verilator --lint-only -Wall -Wno-DECLFILENAME --top-module top $(SRC)

clean:
	rm -rf $(B)

.PHONY: flash soc-oss flash-soc-oss ypcb-smoke ypcb-smoke-read ypcb-m1-smoke ypcb-m1-read ypcb-bulk-smoke ypcb-bulk-program ypcb-bulk4-program ypcb-bulk-check ypcb-ddr-smoke ypcb-ddr-program ypcb-ddr-check ypcb-dma-check ypcb-dma-smoke ypcb-dma-program ypcb-dma-repeat lint clean
SHELL := /bin/bash
