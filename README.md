# Apple Neural Engine — M2 Numerics & FPGA RTL

**Asahi base M1:** `make test-m1` replays captured FreeANE matrix products on
the fixed-point core without an Apple device. For live tests, see
[Asahi driver setup](docs/freeane.md#asahi-hardware). See also
[FreeANE CI](docs/freeane.md), [remaining work](todo.md),
[Mac runbook](mac-run.md), [Asahi runbook](asahi-run.md) and
[macOS measurements](docs/macos-measurements.md).

![Apple Neural Engine to RTL to FPGA](docs/x_post_cover.png)

Seeing how good AI has gotten at decompiling software—binaries in, code out—I wanted to try bringing that same workflow to silicon.

I ran ~230,000 numerical tests directly on my M2 MacBook's **Apple Neural Engine (ANE)** using `aneforge`, worked out its exact arithmetic rules, built a matching hardware core in SystemVerilog, and verified it **bit for bit** on a **Tang Nano 20K FPGA**.

---

## What I Found: Why the M2 Saturates at 32,768

Previous ANE research assumed the chip accumulated products in `fp32`—which couldn't explain why sums overflow to `±Inf` at **`32,768`** instead of `fp16`'s max of `65,504`.

Turns out the M2 accumulator isn't floating-point at all:

1. Every `fp16 × fp16` product is rounded onto a fixed integer grid in steps of **`1/65,536`** (`2^-16`), rounding halfway ties **away from zero** (tiny products below `2^-16` drop to `0`, while `fp16` subnormal inputs are kept).
2. Products are summed—starting with the bias—inside a **32-bit signed integer**.
3. A 32-bit signed integer tops out at `2^31` steps: **`2^31 × (1/65,536) = 32,768`**. Hit `±32,768`, and the accumulator sticks at `±Inf`.
4. At the end, the integer total converts back to `fp16` (ties away from zero), multiplies by an optional post-scale, and runs the activation.

Because standard CPUs round differently (IEEE ties-to-even and floating-point accumulation), ordinary `fp16` or `float32` CPU math doesn't match the chip on every input—our Python model (`oracle/m2_mac.py`) and FPGA RTL match **100%** across all ~221k recorded M2 outputs (`silicon/vectors/`).

---

## How the RTL Engine Works (`rtl/core/`)

The core (`mac_engine.sv`) is a 5-stage pipelined, 4-lane engine (5 DSP blocks and ~4.6k LUT4s on the Tang Nano 20K):

1. **Weight Unpack (`ane_fp16_unpack.sv`):** Across 4 lanes in parallel, a mux picks the weight format before any math starts—pass raw `fp16` through, apply a 1-bit sparsity mask, or use a 4-bit index into a **16-entry `fp16` LUT** (chosen per layer at compile time) to decompress `int4 → fp16` on the fly.
2. **Multipliers (`m2_prod.sv`):** Multiply 4 `fp16` weights × 4 `fp16` activations in parallel, rounding each product to a `2^-16` fixed-point integer (ties away from zero).
3. **Integer Accumulator (`m2_accum.sv`):** Loads the bias on the first beat, then adds the 4 products every cycle into a 32-bit signed integer—saturating to `±Inf` at `±32,768`.
4. **Conversion (`m2_to_fp16.sv`):** Converts the 32-bit integer sum back to `fp16` once accumulation finishes, again rounding ties away from zero.
5. **Epilogue (`ane_epilogue_goc.sv`, `m2_fp16_mul_away.sv`):** Multiplies the `fp16` output by `gain_in` (folding scaling into a single multiply instead of an extra pass over memory), then optionally runs `ReLU` (bit-exact with M2) or a 33-point piecewise-linear activation LUT.

---

## RISC-V + 4-Tile ANE SoC (`rtl/soc/`)

Alongside the direct 1.5 Mbaud UART streaming harness (`fpga/top.sv`), the repo also wraps **4 parallel mini-ANE tiles** into a standalone 27 MHz RISC-V SoC (`ane_soc.sv` + `picorv32.v`) using memory-mapped I/O:

* `0x0000_0000` — Program & stack RAM (`ane_prog_mem.sv`, `firmware/`)
* `0x1000_0000` — Activation buffer BRAM (`ane_feeder.sv`)
* `0x2000_0000` — ANE control, per-tile weights, status, and `fp16` result registers
* `0x3000_0000` — UART transmitter (`ane_uart_tx.sv`)

---

## Quick Start

### 1. Python Setup & M2 Silicon Replay Tests
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest oracle/
```

### 2. RTL Simulation (Verilator + cocotb)
```bash
make -C sim lint
make -C sim test
```

### 3. Tang Nano 20K FPGA Demo & Hardware Verification
With a Tang Nano 20K plugged in over USB:
```bash
# Build (open-source sv2v + Yosys + nextpnr + gowin_pack) and flash SRAM
make -C fpga flash

# ~15s live terminal comparison: FPGA vs M2 Neural Engine vs CPU
.venv/bin/python fpga/demo.py

# Run a 2-layer CoreML neural net on both the M2 ANE and the FPGA
.venv/bin/python fpga/coreml_check.py

# Full bit-exact suite (replays all silicon/vectors/ + random + live M2 graphs)
.venv/bin/python fpga/verify.py
```

### Xilinx YPCB / DLC10 smoke test
A Xilinx DLC10 cable cannot program the Gowin Tang Nano bitstream. If a YPCB
(XC7K480T) is attached instead, `fpga/ypcb/` builds the same `rtl/core` ANE
engine for it and reads a pass/result VIO over JTAG:
```bash
make -C fpga ypcb-smoke
make -C fpga ypcb-smoke-read
# PROBE pass = 1, last_result = c900, done = 1 (9 hardware tests)
```

The **M1/H13** variant uses the restored `rtl/m1/` engine at 12.5 MHz and has
passed the same 9-vector smoke test on the XC7K480T:
```bash
make -C fpga ypcb-m1-smoke
make -C fpga ypcb-m1-read
# HARDWARE PASS: 9/9 M1 vectors matched on xc7k480t_0
```

---

## Repository Layout

* `rtl/core/` — 5-stage M2-matched MAC + epilogue SystemVerilog modules
* `rtl/m1/` — restored M1/H13 4-lane tile + wide-accumulator MAC and epilogue modules
* `rtl/soc/` & `firmware/` — 4-tile `PicoRV32` RISC-V SoC and boot firmware
* `fpga/` — Tang Nano 20K wrappers, constraints, live demo (`demo.py`), CoreML runner (`coreml_check.py`), board verifier (`verify.py`), Xilinx YPCB M2/M1 smoke tests (`fpga/ypcb/`, `fpga/ypcb_m1/`)
* `oracle/` — Bit-exact Python reference models (`m2_mac.py`, `m2_epilogue.py`) and test suites
* `silicon/` — M2 Neural Engine probing scripts and ~221k measured hardware vectors (`silicon/vectors/`)
* `sim/` — Verilator + cocotb testbenches for every module and top-level wrapper (`sim/m1/` covers M1)
* `docs/numerics.md` — Full breakdown of measured M2 rules vs. earlier M1 paper assumptions
* `docs/m1_bitstream_plan.md` — Restore, pipeline, and build the M1/H13 bitstream for the XC7K480T

## ANE Research References

* [eiln/ane](https://github.com/eiln/ane) — the original reverse-engineered Linux driver for the Apple Neural Engine, including the register-block and task-queue layout our driver work descends from.
* [maderix/ANE](https://github.com/maderix/ANE) — direct ANE compute and training through private APIs, with the *Inside the M4 Apple Neural Engine* article series on the compiler, HWX container and task descriptors.
* [hollance/neural-engine](https://github.com/hollance/neural-engine) — community documentation of what is actually known about ANE behavior, supported operations and performance characteristics.
* [MidasMulli/beefface](https://github.com/MidasMulli/beefface) — HWX/Zin binary layout, compiler opcodes, and [M5 Pro reduction precision probes](https://github.com/MidasMulli/beefface/blob/main/docs/ACCUMULATOR_PRECISION.md). The probes test range and significand precision separately; their results are specific to the H17 reduction path.
* [MidasMulli/ane-perf](https://github.com/MidasMulli/ane-perf) — IOReport bandwidth histograms, SRAM and dispatch characterization, and a kernelcache analysis of the ANE performance-counter access architecture. Counter values are armed by `perfStatsMask` on the inference path and read by the kernel into an IOSurface, which only the entitled `aned` path can do; aggregate IOReport bandwidth and energy need no root.
* [freedomtan/measure_ane_capacity](https://github.com/freedomtan/measure_ane_capacity) — the concrete macOS PMU recipe: set `kANEFPerformanceStatsMask` in the evaluation options with a stats IOSurface, then read `_ANEPerformanceStats.perfCounterData`; also documents the 29-register counter interpretation on H16g. Requires macOS and the `aned` proxy.
* [sbryngelson/ane-guide](https://github.com/sbryngelson/ane-guide) — MAC rounding experiments, accumulator precision, and a catalog of hardware performance counters.
* [allbilly/AArch64-Explore-ANE](https://github.com/allbilly/AArch64-Explore-ANE/blob/main/vol7_ANE.md) — Volume 7 interprets Apple’s patents on the planar engine and its reduction trees. We [tested grouping hypotheses from both references](docs/freeane.md#within-octet-overlap-and-external-grouping-hypotheses) against M1 LayerNorm captures.
* [joshuaswarren/ane-linux-experiments](https://github.com/joshuaswarren/ane-linux-experiments) — Linux ANE experiments, Parakeet encoder descriptors, and composed SiLU and softmax implementations. See our [descriptor checks and numerical comparison](docs/freeane.md#linux-ane-experiments-composed-controls).
* [aquarat/ane-h13-compiler](https://github.com/aquarat/ane-h13-compiler) — an H13 Neural Engine compiler for Linux that emits native programs from ONNX, with a CPU replay model and hardware validation on M1, M1 Pro and M1 Max. Its device times come from task-manager timestamps and its energy from whole-system deltas, not from PMU counters.
