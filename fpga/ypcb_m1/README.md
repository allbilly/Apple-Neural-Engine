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

## openTPU YPCB reference flow

`~/openTPU` (origin `allbilly/openTPU`) builds for the same Inspur YPCB-00338
card via `boards/ypcb-00338/Makefile`:

- `make -C boards/ypcb-00338 bit` runs `run_vivado.sh 1066` →
  `vivado/create_project.tcl` + `vivado/build.tcl` for
  `xc7k480tffg1156-2` (`targets/ypcb-00338.toml`).
- Constraints match the M1 XDC: 50 MHz `SYS_CLK` on `AA28` (`LVCMOS18`),
  LEDs `P30`/`M30`/`N30`, `CONFIG_VOLTAGE 1.8`, `CFGBVS GND`.
- `make -C boards/ypcb-00338 program` uses `openFPGALoader` with the DLC10
  (`--cable xilinxPlatformCableUsb`, Inspur CPLD
  `--misc-device 0x10931093,8,inspur_cpld --index-chain 0`,
  `--probe-firmware xusb_xp2.hex`); `make program-vivado` uses Vivado's
  hardware manager (`open_hw_manager` / `program_hw_devices`).  `make flash`
  writes the BPI flash through the same cable.

Apple-Neural-Engine follows the same conventions with a smaller flow:
`fpga/ypcb_m1/build.tcl` creates the Vivado project, adds the VIO IP, runs
synthesis/implementation and writes `ypcb_m1_smoke.bit` plus the `.ltx` debug
probes.  `fpga/ypcb_m1/program_read.tcl` uses the Vivado hardware-manager path
(`program_hw_devices`, same as openTPU's `program.sh --vivado`) and then reads
the VIO probes over JTAG.  Unlike openTPU, the M1 smoke test has no PCIe,
LiteDRAM or BPI-flash image; a volatile JTAG SRAM load is all it needs.

Verified 2026-12-22 with `make -C fpga ypcb-m1-smoke` /
`make -C fpga ypcb-m1-read`:

```text
WNS = +19.217 ns
Slice LUTs 1,951; Slice Registers 1,189; DSP48E1 5
bitstream sha256 7475b593...e6788c7c7b8
HARDWARE PASS: 9/9 M1 vectors matched on xc7k480t_0
```

## M1 vs M2

- M1 tile: 4 lanes, left-to-right, 12-bit window, RNE.
- M1 accumulator: fp32-class wide accumulator; `Inf−Inf → +0`.
- M1 bias: after fp32→fp16 conversion, in fp16.
- M1 output: RNE, saturating at 32768.
- M1 paper probe: `[4096] + 1024×[1]` → **5116**, not 5120.

M1 is isolated under `rtl/m1/` (separate from the M2 `rtl/core/`), and its
tests under `sim/m1/` remain green.
