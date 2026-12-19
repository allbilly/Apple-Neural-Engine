SIM = verilator
TOPLEVEL_LANG = verilog
COCOTB_TOPLEVEL = mac_engine
COCOTB_TEST_MODULES = test_reduction_rtl
export PYTHONPATH := $(abspath ../..):$(PYTHONPATH)
VERILOG_SOURCES = $(abspath $(wildcard ../../rtl/m1/*.sv))
include $(shell cocotb-config --makefiles)/Makefile.sim
