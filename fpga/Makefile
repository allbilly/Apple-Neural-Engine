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
ypcb-m1-smoke:
	$(VIVADO) -mode batch -nolog -nojournal -source ypcb_m1/build.tcl

ypcb-m1-read:
	$(VIVADO) -mode batch -nolog -nojournal -source ypcb_m1/program_read.tcl

.PHONY: freeane-smoke freeane-read freeane-bulk
freeane-bulk:
	$(VIVADO) -mode batch -nolog -nojournal -source ypcb_m1/build_bulk.tcl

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

.PHONY: flash soc-oss flash-soc-oss ypcb-smoke ypcb-smoke-read ypcb-m1-smoke ypcb-m1-read lint clean
SHELL := /bin/bash
