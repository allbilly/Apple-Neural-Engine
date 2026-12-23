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
Slice Registers 1,190 / 597,200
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

`mac_engine.cfg_error` is a sticky rejection flag for unsupported encodings:
`weight_fmt=3` or `act_mode=3`.  Supported values are weight format 0 (fp16),
1 (int4 LUT), 2 (sparse), and activation 0 (bypass), 1 (ReLU), 2 (33-knot LUT).
An invalid beat is not silently treated as zero weights or bypass; the flag
stays set until reset and clears the wrapper's pass bit. Outside sparse
format, the keep mask must be `0xf`. Reset after a configuration error:
subsequent beats are discarded until reset.

## FreeANE smoke on the DLC10/YPCB

```bash
make -C fpga freeane-smoke   # build build/freeane/<part>.bit + freeane.ltx
make -C fpga freeane-read    # volatile JTAG load, VIO read, receipt
```

Measured on 2026-12-23: bitstream sha256
`52db50b2be124c3ff2cff642b38114749e79463742891a481ab256f49f0f502b`
(WNS +19.217 ns), probes `done=1 last_result=7c00 pass=1 test_idx=9`,
`HARDWARE PASS: 9/9 FREEANE vectors matched on xc7k480t_0`. Receipt:
`fpga/ypcb_m1/build/freeane/ypcb_m1.runs/impl_1/qualification.json`.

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
`make -C fpga ypcb-m1-read` after loading the DLC10 boot/overlay firmware:

```text
WNS = +19.217 ns
Slice LUTs 1,951; Slice Registers 1,190; DSP48E1 5
Hold slack +0.046 ns; pulse width slack +9.600 ns
bitstream sha256 28c7b1367af78456650418ec185e525bd6dea865059fa16272021ca6c680f29a
ltx sha256 29053234e3da2b11d08053eb6d631a8c14320809bb0c8c07ac0cffca0b8dc341
TARGET: localhost:3121/xilinx_tcf/Xilinx/80802026a77a01
DEVICE: xc7k480t_0
PROBE done = 1
PROBE last_result = c900
PROBE pass = 1
PROBE test_idx = 9
HARDWARE PASS: 9/9 M1 vectors matched on xc7k480t_0
```

The local receipt is `fpga/ypcb_m1/build/ypcb_m1.runs/impl_1/qualification.json`
with timestamp `2026-12-21T18:22:01Z`.  This supersedes the earlier
pre-`cfg_error` image `7475b593…`.

## Bulk replay over JTAG

`rtl/freeane/bulk_axi.sv` exposes the FreeANE matrix replay engine as an
AXI4-Lite slave; `ypcb_bulk.sv` drives it from the JTAG-to-AXI master.

```bash
make -C fpga ypcb-bulk-check      # Verilator board wiring test (simulation)
make -C fpga ypcb-bulk-smoke      # build build/bulk/ypcb_bulk.bit
make -C fpga ypcb-bulk-program    # volatile JTAG load
.venv/bin/python -m silicon.bulk_axi build/bulk.bin --commands build/bulk.commands
vivado -mode batch -nolog -nojournal -source fpga/ypcb_m1/replay_axi.tcl \
    -tclargs build/bulk.commands build/bulk.readback
.venv/bin/python -m silicon.bulk_axi build/bulk.bin --check build/bulk.readback
```

Measured on 2026-12-22 with the XC7K480T: one `k192` tile (17,288 AXI
transactions) replayed in 8m10s including connection setup, and all 384
outputs matched the Verilator expectation (`failed=0`, equal output digest).
Reusing a single `hw_axi` transaction for every access (`REPLAY_FAST=1`)
measured 10m14s for the same tile, so the default recreates it per access.
The DLC10 JTAG clock is 6 MHz; hw_server round-trip overhead, not JTAG
shifting, dominates each transaction. The burst-capable AXI4 front end
(`rtl/freeane/bulk_axi4.sv`, `ypcb_bulk4.sv`) sends whole bank rows per
transaction. The same tile measured 12m35s with the IP's default queue depth
of 1 and 7m30s with the maximum queue depth of 16 (both 384/384 correct).
Deeper queueing is the best measured configuration, about 9% faster than the
single-word path; the cost remains per AXI beat inside the JTAG mailbox, so
no AXI-level knob approaches the 6 MHz JTAG line rate.

## M1 DMA board image

`ypcb_dma.sv` puts `m1_dma` and the M1 datapath on the YPCB with a 512 KiB
dual-port memory: the JTAG AXI-Lite host port loads descriptors, X, W and
the initial destination surface, then starts the DMA and reads the surface
back.

```bash
make -C fpga ypcb-dma-check      # Verilator integration test (simulation)
make -C fpga ypcb-dma-smoke      # build build/dma/ypcb_dma.bit
make -C fpga ypcb-dma-program
make -C fpga ypcb-dma-repeat     # generate commands, replay, check
```

Measured on 2026-12-22 (bitstream sha256
`93cb6744614a25d5f6ce350bc05ef9fb43bfb714e98ad4d945770c1ebcf317f7`,
WNS +19.217 ns at 12.5 MHz): three two-dot batches completed with
`status=2` (done, no fault) and `committed=4`, each matching the host
expectation including guards:

| `--case` | Result | Physical-surface sha256 |
|---|---|---|
| `ones` | 32.0 | `d068a5071dac73105bf4cf3979451f13716875eace4ff36ac3f5d0f777bfee44` |
| `negative` | -32.0 | `df3a6d24e968d865f5e86a24ec3200a61ef5959dcb513581aede1454e01da7d5` |
| `cancel` | +0.0 | `43e0861575dfb0df778dd3a4f6ebc82ca5975d23d3ce13981980b5017ee934a1` |

## External DDR3

`ypcb_ddr.sv` instantiates the openTPU YPCB LiteDRAM core (both DDR3
channels, ECC, per-channel BIST and the self-calibration CPU) and exposes its
CSR port over JTAG AXI.  The generated core and its pin/clock constraints come
from `~/openTPU` (`OPENTPU` overrides the path).

```bash
make -C fpga ypcb-ddr-smoke      # build build/ddr/ypcb_ddr.bit
make -C fpga ypcb-ddr-program
make -C fpga ypcb-ddr-check      # selfcal + BIST, optional beats argument
```

Measured on 2026-12-22 with the PHY-placement-constrained image whose
JTAG/CSR side runs on LiteDRAM's own system clock (no 133<->50 MHz CSR
crossing; bitstream sha256 `7691620dfc8fe65ffcb8a4eac8745c7b4595b7911c52450fc0f38fabc879b3f2`):

- Self-calibration at power-up reports both channels ok
  (`selfcal_state=0x8a`) and both `cal_ready` bits set.
- Channel 1 passed 8192- and 65536-beat random and address-data BIST with
  zero errors.
- Channel 0 passed 8192 beats on one power-up and wrote a receipt, but a
  65536-beat run exposed DQ lane 6 again (256 errors on the random check,
  5174 on the address check, all lane 6). Shorter/longer runs therefore
  disagree, and the lane is marginal.  No robust channel-0 pass is claimed.
- Host-triggered recalibration is unreliable: it sometimes fails with
  "no CK phase common to every lane" on channel 0.  Power-up calibration is
  the reliable path.
- WNS is -3.045 ns; the remaining violated paths are in the JTAG/LiteDRAM
  debug logic, while every DDR PHY clock meets timing.  The lane-6 failures
  persisted with and without the CSR crossing, so they are not explained by
  that timing.

The conclusion is a working external DDR subsystem with one measured
marginal lane on channel 0, not a clean qualification of both channels.

## Qualification scope

Following the configuration-specific evidence practice in `~/rknpu-fpga/docs/ACCEPTED_IMAGE.md`,
the board result above covers only the 12.5 MHz M1 smoke image. Requalify
each new build separately. Save the `ypcb-m1-read` log: it prints both file
hashes before programming and writes `qualification.json` next to the
bitstream with the timestamp, JTAG target, device, part, hashes and probe
values. These identify local files; they do not authenticate the device. The
reader requires a single VIO, all four probes, completion at
index 9, the sticky pass bit and the profile's final word (`c900` for M1,
`7c00` for FreeANE). Only the last word is visible to the host.

Run `make -C fpga ypcb-m1-check` offline with Tcl and Icarus. It tests malformed
snapshots and receipt writing, simulates the M1 board wrapper with the real MAC
and stubs for BUFG and VIO, and drives `mac_engine` with invalid encodings to
check that rejection is sticky and reset-cleared. It checks reset, known
control signals and each valid result. The expected words come from the
wrapper; keep the independent oracle tests.

For a future DDR path, qualify memory separately: start with one outstanding
transaction, stall address and data independently, and inject response errors.
Require successful write responses before reporting completion. Compare the
entire output allocation including padding and guards before checking logical
tensor values. Derive strides and supported fields from ANE evidence; reject
unknown modes, window-aliasing inputs, and reset stalled transfers cleanly.
The local simulation ABI and `rtl/dma/m1_dma.sv` implement these rules and are
checked by `make -C fpga ypcb-m1-check` plus `oracle/test_m1_dma.py`. The
smoke image itself exercises no DMA or DDR.

## M1 vs M2

- M1 tile: 4 lanes, left-to-right, 12-bit window, RNE.
- M1 accumulator: fp32-class wide accumulator; `Inf−Inf → +0`.
- M1 bias: after fp32→fp16 conversion, in fp16.
- M1 output: RNE, saturating at 32768.
- M1 paper probe: `[4096] + 1024×[1]` → **5116**, not 5120.

M1 is isolated under `rtl/m1/` (separate from the M2 `rtl/core/`), and its
tests under `sim/m1/` remain green.
