SIM ?= verilator
TOPLEVEL_LANG = verilog
TOP  ?= mac_engine
TEST ?= test_mac_engine
RTL_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../../rtl/m1)

SRCS_mac_engine := \
	$(RTL_DIR)/mac_engine.sv \
	$(RTL_DIR)/ane_fp16_unpack.sv \
	$(RTL_DIR)/ane_radix4_mac_tile.sv \
	$(RTL_DIR)/ane_fp16_multiplier.sv \
	$(RTL_DIR)/ane_fp16_adder.sv \
	$(RTL_DIR)/fp16_to_fp32.sv \
	$(RTL_DIR)/ane_wide_accum.sv \
	$(RTL_DIR)/ane_out_round.sv \
	$(RTL_DIR)/ane_epilogue_goc.sv

VERILOG_SOURCES ?= $(SRCS_$(TOP))
COCOTB_TOPLEVEL     = $(TOP)
COCOTB_TEST_MODULES = $(TEST)
SIM_BUILD           = sim_build/$(TOP)
EXTRA_ARGS += --trace-fst --trace-structs -Wall -Wno-DECLFILENAME
SIM_ARGS   += --trace
export PYTHONPATH := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../..):$(PYTHONPATH)

include $(shell cocotb-config --makefiles)/Makefile.sim

.PHONY: lint test
lint:
	verilator --lint-only -Wall -Wno-DECLFILENAME --top-module mac_engine $(SRCS_mac_engine)
test:
	$(MAKE) TOP=mac_engine TEST=test_mac_engine
