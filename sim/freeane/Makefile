SIM = verilator
TOPLEVEL_LANG = verilog
COCOTB_TOPLEVEL = linear_engine
COCOTB_TEST_MODULES = test_linear
VERILOG_SOURCES = $(abspath ../../rtl/freeane/linear_engine.sv $(wildcard ../../rtl/core/*.sv))
include $(shell cocotb-config --makefiles)/Makefile.sim
