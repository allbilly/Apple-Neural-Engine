# M1/H13 ANE bitstream — XC7K480T YPCB

This is the M1/H13 counterpart of the M2 YPCB smoke test.  It uses the restored
M1 RTL in `rtl/m1/` and runs the ANE engine at **12.5 MHz** (50 MHz board clock
÷ 4) so the deeper M1 datapath closes timing.

## Build

```bash
make -C fpga ypcb-m1-smoke
```

This creates:

- `fpga/ypcb_m1/build/ypcb_m1.runs/impl_1/ypcb_m1_smoke.bit`
- `fpga/ypcb_m1/ypcb_m1_smoke.ltx`

Measured implementation:

```text
WNS = +19.217 ns (12.5 MHz core, 50 MHz SYS_CLK input)
Slice LUTs      1,951 / 298,600
Slice Registers 1,189 / 597,200
DSP48               5 / 1,920
```

## Run on the DLC10/YPCB

```bash
make -C fpga ypcb-m1-read
```

Expected:

```text
PROGRAMMED: xc7k480t_0
PROBE done = 1
PROBE last_result = c900
PROBE pass = 1
PROBE test_idx = 9
HARDWARE PASS: 9/9 M1 vectors matched on xc7k480t_0
```

The nine vectors cover positive/negative products, M1 bias-after-conversion,
scaling, accumulator overflow, bias overflow, ReLU, and negative gain.  Test 2
expects `0x4200` (3.0) because M1 does `(x * gain) + bias`; the M2 smoke test
expects `0x4100` for that case.

## M1 vs M2

- M1 tile: 4 lanes, left-to-right, 12-bit window, RNE.
- M1 accumulator: fp32-class wide accumulator; `Inf−Inf → +0`.
- M1 bias: after fp32→fp16 conversion, in fp16.
- M1 output: RNE, saturating at 32768.
- M1 paper probe: `[4096] + 1024×[1]` → **5116**, not 5120.

M1 is isolated under `rtl/m1/` (separate from the M2 `rtl/core/`), and its
tests under `sim/m1/` remain green.
