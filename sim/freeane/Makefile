SIM = verilator
export PYTHONPATH := $(abspath ../..):$(PYTHONPATH)
ifeq ($(BULK),axi)
SIM_BUILD = sim_build/axi
COCOTB_TOPLEVEL = bulk_axi
COCOTB_TEST_MODULES = test_axi
VERILOG_SOURCES = $(abspath ../../rtl/freeane/bulk_axi.sv ../../rtl/freeane/bulk_replay.sv)
else ifeq ($(BULK),axi4)
SIM_BUILD = sim_build/axi4
COCOTB_TOPLEVEL = bulk_axi4
COCOTB_TEST_MODULES = test_axi4
VERILOG_SOURCES = $(abspath ../../rtl/freeane/bulk_axi4.sv ../../rtl/freeane/bulk_replay.sv)
else ifeq ($(BULK),1)
SIM_BUILD = sim_build/bulk
COCOTB_TOPLEVEL = bulk_replay
COCOTB_TEST_MODULES = test_bulk
VERILOG_SOURCES = $(abspath ../../rtl/freeane/bulk_replay.sv)
else
COCOTB_TOPLEVEL = linear_engine
COCOTB_TEST_MODULES = test_linear
endif
TOPLEVEL_LANG = verilog
VERILOG_SOURCES += $(abspath ../../rtl/freeane/linear_engine.sv $(wildcard ../../rtl/core/*.sv))
include $(shell cocotb-config --makefiles)/Makefile.sim
