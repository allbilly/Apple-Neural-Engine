FREEANE ?= ../freeane
.DEFAULT_GOAL := test-m1
LLAMA ?= ../llama.cpp
GGML_RTL ?= build/pinned-ggml-rtl
GGML_PIN ?= build/paired-asahi/llama.cpp
.PHONY: test-ggml-fallback
test-ggml-fallback:
	test "$$(git -C $(GGML_PIN) rev-parse HEAD)" = 7c36cef952d9fbb9c6041d88e5c613237d904ddc
	grep -qx 'FREEANE_BACKEND:STRING=RTL' $(GGML_RTL)/CMakeCache.txt
	$(CXX) -std=c++17 -UNDEBUG -I$(GGML_PIN)/ggml/include silicon/ggml_fallback.cpp -L$(GGML_RTL)/bin -Wl,-rpath,$(abspath $(GGML_RTL)/bin) -lggml-freeane -lggml-cpu -lggml-base -o $(GGML_RTL)/fallback
	$(GGML_RTL)/fallback

.PHONY: build-sum-bench
build-sum-bench:
	test "$$(git -C $(LLAMA) rev-parse --short=9 HEAD)" = 78fa3c144
	test "$$(git -C build/paired-asahi/freeane rev-parse HEAD)" = 2fb695284a5e3935ee5d0cda830c4332d1551bc6
	cmake -S $(LLAMA) -B build/sum-hw -DGGML_FREEANE=ON -DFREEANE_SOURCE=$(CURDIR)/build/paired-asahi/freeane -DFREEANE_BACKEND=HW -DFREEANE_SUM_ROWS=ON -DCMAKE_BUILD_TYPE=Release
	cmake --build build/sum-hw -j$(JOBS) --target ggml-freeane ggml-cpu
	$(CXX) -O2 -std=c++17 -UNDEBUG -I$(LLAMA)/ggml/include silicon/bench_sum.cpp -Lbuild/sum-hw/bin -Wl,-rpath,$(CURDIR)/build/sum-hw/bin -lggml-freeane -lggml-cpu -lggml-base -o build/bench-sum
JOBS ?= 3
ifneq ($(wildcard .venv/bin/cocotb-config),)
export PATH := $(CURDIR)/.venv/bin:$(PATH)
endif
ifneq ($(wildcard .venv/ane-tools/verilator/verilator-config.cmake),)
export VERILATOR_ROOT := $(CURDIR)/.venv/ane-tools/verilator
endif
.PHONY: test-m1 test-runtime test-hw test-models test-layer driver-timing
test-m1:
	$(MAKE) -C sim/freeane
	$(MAKE) -C sim/freeane BULK=1
	$(MAKE) -C sim/freeane BULK=axi4
	$(MAKE) test-axi

driver-timing: build/profile.so
	python3 -m silicon.driver_timing build/profile.so --require-driver > build/driver-timing.tmp
	mv build/driver-timing.tmp build/driver-timing.json

build/profile.so: silicon/profile_runtime.py $(FREEANE)/src/freeane.cpp $(wildcard $(FREEANE)/src/*.h $(FREEANE)/src/*.cpp)
	mkdir -p build
	python3 silicon/profile_runtime.py $(FREEANE) $@

.PHONY: test-reduction-rtl test-pe-square test-sum32 test-pe-affine test-pe-relu test-ln-regional test-pe-sigmoid test-gpt2-gelu test-h13-exp2 test-m1-pipe test-m1-oracles
test-reduction-rtl: test-pe-square test-sum32 test-h13-reduce
	$(MAKE) -C sim/reduction

test-m1-oracles: test-pe-square test-sum32 test-pe-relu test-pe-affine test-ln-regional test-pe-sigmoid test-gpt2-gelu test-h13-exp2 test-m1-pipe test-softmax-raw test-h13-activation

.PHONY: test-h13-activation test-h13-reduce test-h13-norm
test-m1-oracles: test-h13-rows
.PHONY: test-h13-rows
test-h13-rows: test-h13-reduce test-h13-norm test-softmax-raw
	python3 -m silicon.h13_rows
	verilator --binary --timing -j $(JOBS) --Mdir build/h13-rows --top-module h13_rows_tb sim/h13_rows_tb.sv rtl/m1/h13_reduce.sv rtl/m1/h13_norm_stage.sv rtl/m1/h13_activation.sv rtl/m1/pe_square.sv rtl/m1/pe_affine.sv rtl/m1/softmax_rcp.sv
	build/h13-rows/Vh13_rows_tb
test-h13-norm: test-h13-activation
	python3 -m silicon.h13_norm_vectors
	verilator --binary --timing -j $(JOBS) --Mdir build/h13-norm --top-module h13_norm_stage_tb sim/h13_norm_stage_tb.sv rtl/m1/h13_norm_stage.sv rtl/m1/h13_activation.sv rtl/m1/pe_square.sv rtl/m1/pe_affine.sv
	build/h13-norm/Vh13_norm_stage_tb

test-h13-reduce:
	mkdir -p build
	python3 -m silicon.h13_reduction
	verilator --binary --timing -j $(JOBS) --Mdir build/h13-reduce --top-module h13_reduce_tb sim/h13_reduce_tb.sv rtl/m1/h13_reduce.sv
	build/h13-reduce/Vh13_reduce_tb

test-h13-activation:
	mkdir -p build
	python3 -m silicon.h13_activation
	verilator --binary --timing -j $(JOBS) --Mdir build/activation --top-module h13_activation_tb sim/h13_activation_tb.sv rtl/m1/h13_activation.sv
	build/activation/Vh13_activation_tb

.PHONY: test-m2-activation
test-m2-activation:
	mkdir -p build
	python3 -m silicon.m2_activation
	verilator --binary --timing -j $(JOBS) --Mdir build/m2-activation --top-module m2_activation_tb sim/m2_activation_tb.sv rtl/core/m2_activation_table.sv
	build/m2-activation/Vm2_activation_tb

.PHONY: test-softmax-raw
test-softmax-raw:
	mkdir -p build
	python3 -m silicon.softmax_reciprocal --export build
	verilator --binary --timing -j $(JOBS) --Mdir build/softmax-raw --top-module softmax_raw_tb sim/softmax_raw_tb.sv rtl/m1/softmax_rcp.sv rtl/m1/h13_exp2.sv rtl/m1/pe_affine.sv rtl/m1/sum32.sv
	build/softmax-raw/Vsoftmax_raw_tb

test-sum32:
	mkdir -p build
	python3 -m silicon.sum32 silicon/m1_sum32.npz --hex build/sum32.hex
	python3 -m silicon.sum32 silicon/m1_sum32_extremes.npz --extremes --hex build/sum32-extremes.hex
	python3 -m silicon.sum32 silicon/m1_sum32_merge.npz --precision --hex build/sum32-merge.hex
	python3 -m silicon.sum32 silicon/m1_sum32_special.npz --special --hex build/sum32-special.hex
	python3 -m silicon.sum32 silicon/m1_sum32_cancellation.npz --cancellation --hex build/sum32-cancellation.hex
	python3 -m silicon.gpt2_scratch silicon/m1_gpt2_scratch.npz --hex build/sum32-scratch.hex
	python3 -m silicon.softmax_readout --hex build/sum32-softmax-readout.hex
	verilator --binary --timing -j $(JOBS) --Mdir build/sum32 --top-module sum32_tb sim/sum32_tb.sv rtl/m1/sum32.sv
	build/sum32/Vsum32_tb

test-pe-square:
	mkdir -p build
	python3 -c "import numpy as np; y=np.load('silicon/m1_elementwise.npz')['sq']; assert y.shape==(65536,); np.savetxt('build/pe_square.hex', y, fmt='%04x')"
	verilator --binary --timing -j $(JOBS) --Mdir build/pe-square --top-module pe_square_tb sim/pe_square_tb.sv rtl/m1/pe_square.sv
	build/pe-square/Vpe_square_tb

test-pe-affine:
	mkdir -p build
	python3 -m silicon.layernorm_affine --split discovery --hex silicon/m1_layernorm_affine_discovery.npz build/pe_affine_discovery.hex
	python3 -m silicon.layernorm_affine --split holdout --hex silicon/m1_layernorm_affine_holdout.npz build/pe_affine_holdout.hex
	verilator --binary --timing -j $(JOBS) --Mdir build/pe-affine --top-module pe_affine_tb sim/pe_affine_tb.sv rtl/m1/pe_affine.sv
	build/pe-affine/Vpe_affine_tb

test-pe-relu:
	mkdir -p build
	python3 -c "import numpy as np; y=np.load('silicon/m1_activations.npz')['relu']; assert y.shape==(65536,); np.savetxt('build/pe_relu.hex', y, fmt='%04x')"
	verilator --binary --timing -j $(JOBS) --Mdir build/pe-relu --top-module pe_relu_tb sim/pe_relu_tb.sv rtl/m1/pe_relu.sv
	build/pe-relu/Vpe_relu_tb

test-ln-regional:
	mkdir -p build
	python3 -m silicon.layernorm_regional --hex build/ln_regional.hex
	python3 -m silicon.layernorm_regional --full-hex build/ln_regional_full.hex
	verilator --binary --timing -j $(JOBS) --Mdir build/ln-regional --top-module ln_regional_tb sim/ln_regional_tb.sv rtl/m1/ln_regional.sv
	build/ln-regional/Vln_regional_tb
	verilator --binary --timing -j $(JOBS) --Mdir build/ln-regional-full --top-module ln_regional_full_tb sim/ln_regional_full_tb.sv rtl/m1/ln_regional.sv rtl/m1/pe_affine.sv
	build/ln-regional-full/Vln_regional_full_tb

test-pe-sigmoid:
	mkdir -p build
	python3 -c "import numpy as np; y=np.load('silicon/m1_activations.npz')['sigmoid']; assert y.shape==(65536,); np.savetxt('build/pe_sigmoid.hex', y, fmt='%04x')"
	verilator --binary --timing -j $(JOBS) --Mdir build/pe-sigmoid --top-module pe_sigmoid_tb sim/pe_sigmoid_tb.sv rtl/m1/pe_sigmoid.sv
	build/pe-sigmoid/Vpe_sigmoid_tb

test-gpt2-gelu:
	mkdir -p build
	python3 -m silicon.h13_lut --gelu-hex build/gpt2_gelu.hex
	verilator --binary --timing -j $(JOBS) --Mdir build/gpt2-gelu --top-module gpt2_gelu_tb sim/gpt2_gelu_tb.sv rtl/m1/gpt2_gelu.sv
	build/gpt2-gelu/Vgpt2_gelu_tb

test-h13-exp2:
	mkdir -p build
	python3 -m silicon.h13_lut --exp2-hex build/h13_exp2.hex
	python3 -m silicon.h13_lut --softmax-hex build/gpt2_softmax_exp.hex
	verilator --binary --timing -j $(JOBS) --Mdir build/h13-exp2 --top-module h13_exp2_tb sim/h13_exp2_tb.sv rtl/m1/h13_exp2.sv rtl/m1/pe_affine.sv
	build/h13-exp2/Vh13_exp2_tb

test-m1-pipe:
	mkdir -p build
	python3 -m silicon.oracle_rtl_coverage --pipe-hex build/m1_pipe.hex
	verilator --binary --timing -j $(JOBS) --Mdir build/m1-pipe --top-module m1_epilogue_pipe_tb sim/m1_epilogue_pipe_tb.sv rtl/m1/m1_epilogue_pipe.sv rtl/m1/pe_square.sv rtl/m1/pe_relu.sv rtl/m1/pe_sigmoid.sv rtl/m1/pe_affine.sv rtl/m1/gpt2_gelu.sv rtl/m1/h13_exp2.sv
	build/m1-pipe/Vm1_epilogue_pipe_tb

.PHONY: test-axi
test-axi:
	python3 silicon/bulk_replay.py --image build/axi.bin --output build/axi-manifest.json
	python3 -m silicon.bulk_axi build/axi.bin --commands build/axi.commands
	AXI_DUMP=$(CURDIR)/build/axi.readback $(MAKE) -C sim/freeane BULK=axi
	python3 -m silicon.bulk_axi build/axi.bin --check build/axi.readback > build/axi-report.json

.PHONY: test-board bulk-sim benchmark-bulk
bulk-sim:
	mkdir -p build
	verilator --cc --exe --build -j $(JOBS) --Mdir build/bulk --top-module bulk_replay \
		-CFLAGS "-std=c++17" $(CURDIR)/sim/freeane/bulk_main.cpp rtl/freeane/*.sv rtl/core/*.sv

benchmark-bulk: bulk-sim
	python3 silicon/bulk_replay.py --sim build/bulk/Vbulk_replay --output build/bulk-report.json

.PHONY: test-jtag
test-jtag:
	python3 -m silicon.benchmark_jtag --mock build/axi.commands build/axi.readback --output build/jtag-mock.json
	python3 -m pytest -q sim/freeane/test_jtag.py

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

build/layer-trace.so: silicon/trace_projection.cpp $(FREEANE)/src/scaling.h
	mkdir -p build
	$(CXX) -O3 -shared -fPIC -DFREEANE_LAYER_SCALING -I$(FREEANE)/include -I$(FREEANE)/src $< -ldl -o $@

build/graph-trace.so: silicon/trace_graph.cpp $(LLAMA)/include/llama.h $(LLAMA)/ggml/include/ggml.h
	mkdir -p build
	$(CXX) -O3 -shared -fPIC -I$(LLAMA)/include -I$(LLAMA)/ggml/include $< -ldl -o $@

test-layer: bulk-sim build/layer-trace.so build/graph-trace.so
	PYTHONPATH=$(LLAMA)/gguf-py python3 -m silicon.replay_layer --llama $(LLAMA) --freeane $(FREEANE) --reference silicon/smollm2-layer0.json --connected

.PHONY: test-prefill test-decode
test-prefill: bulk-sim build/layer-trace.so build/graph-trace.so
	PYTHONPATH=$(LLAMA)/gguf-py python3 -m silicon.replay_layer --llama $(LLAMA) --freeane $(FREEANE) --layer all --workers $(JOBS) --report build/prefill-report.json --reference silicon/smollm2-prefill.json

test-decode: bulk-sim build/layer-trace.so build/graph-trace.so
	PYTHONPATH=$(LLAMA)/gguf-py python3 -m silicon.replay_layer --llama $(LLAMA) --freeane $(FREEANE) --layer all --tokens 8 --workers $(JOBS) --report build/decode-report.json --reference silicon/smollm2-decode.json
