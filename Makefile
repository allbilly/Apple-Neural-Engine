FREEANE ?= ../freeane
LLAMA ?= ../llama.cpp
JOBS ?= 3
ifneq ($(wildcard .venv/bin/cocotb-config),)
export PATH := $(CURDIR)/.venv/bin:$(PATH)
endif
ifneq ($(wildcard .venv/ane-tools/verilator/verilator-config.cmake),)
export VERILATOR_ROOT := $(CURDIR)/.venv/ane-tools/verilator
endif
.PHONY: test-m1 test-runtime test-hw test-models
test-m1:
	$(MAKE) -C sim/freeane

.PHONY: test-board
test-board:
	mkdir -p build
	verilator --binary --timing -j $(JOBS) -DFREEANE_SMOKE --Mdir build/board --top-module board_tb \
		sim/freeane/board_tb.sv fpga/ypcb_m1/ypcb_m1_smoke.sv rtl/core/*.sv
	build/board/Vboard_tb

test-runtime:
	cmake -S $(FREEANE) -B build/rtl -DCMAKE_BUILD_TYPE=Release -DFREEANE_RTL_ROOT=$(CURDIR) -DFREEANE_BACKEND=RTL -DFREEANE_RAW_PROBES=ON
	cmake --build build/rtl -j$(JOBS)
	ctest --test-dir build/rtl --output-on-failure
	cmake -S $(FREEANE) -B build/oracle -DCMAKE_BUILD_TYPE=Release -DFREEANE_BACKEND=ORACLE -DFREEANE_RAW_PROBES=ON
	cmake --build build/oracle -j$(JOBS)
	ctest --test-dir build/oracle --output-on-failure
	$(CXX) -shared -o build/rtl.so -Wl,--whole-archive build/rtl/libfreeane-rtl.a -Wl,--no-whole-archive -latomic -pthread
	$(CXX) -shared -o build/oracle.so -Wl,--whole-archive build/oracle/libfreeane.a -Wl,--no-whole-archive
	python3 silicon/verify_asahi.py build/rtl.so
	python3 silicon/verify_asahi.py build/oracle.so
	python3 silicon/check_boundaries.py build/oracle.so
	python3 silicon/check_boundaries.py build/rtl.so
	python3 silicon/raw_linear.py build/oracle.so
	python3 silicon/raw_linear.py build/rtl.so

test-hw:
	cmake -S $(FREEANE) -B build/hw -DCMAKE_BUILD_TYPE=Release -DFREEANE_BACKEND=HW -DFREEANE_RAW_PROBES=ON
	cmake --build build/hw -j$(JOBS)
	$(CXX) -shared -o build/hw.so -Wl,--whole-archive build/hw/libfreeane.a -Wl,--no-whole-archive
	flock $(HOME)/ane.lock python3 silicon/verify_asahi.py build/hw.so
	flock $(HOME)/ane.lock python3 silicon/check_boundaries.py build/hw.so
	flock $(HOME)/ane.lock python3 silicon/raw_linear.py build/hw.so

test-models: test-runtime
	$(CXX) -shared -fPIC -I$(FREEANE)/include silicon/trace_projection.cpp -ldl -o build/trace.so
	flock $(HOME)/ane.lock python3 silicon/check_models.py $(LLAMA)/build-ane/bin/llama-simple $(LLAMA)/build-freeane-sim/bin/llama-simple $(HOME)/.cache/freeane/models/SmolLM2-135M-Instruct-F16.gguf $(HOME)/.cache/ane-models/Qwen3.5-0.8B-Q8_0.gguf
