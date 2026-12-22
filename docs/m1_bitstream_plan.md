# M1 ANE bitstream plan — XC7K480T (YPCB)

Target: build an **XC7K480T (YPCB, Vivado + DLC10)** bitstream for the M1/H13
numerics, separate from the current M2 bitstream.  “M1” here means the Apple
Neural Engine generation measured in the ANE paper, not the M1 CPU.  The Tang
Nano is only referenced as a cross-check of the raw RTL timing.

## Status (2026-12-22)

**Milestone A is complete and hardware-verified.**

- M1 RTL restored under `rtl/m1/`; `sim/m1` tests pass 3/3.
- `ane_wide_accum`/`ane_fp16_adder` synthesis hazards fixed; Vivado synthesis
  is clean (0 errors, 0 critical warnings).
- 12.5 MHz XC7K480T bitstream rebuilt on 2026-12-22 for
  `xc7k480tffg1156-2`: `WNS +19.217 ns`, 1,951 LUTs, 1,190 registers,
  5 DSP48E1.
- Programmed through DLC10; **9/9 M1 vectors passed** on the YPCB
  (`done=1`, `last_result=c900`, `pass=1`, `test_idx=9`).
- Bulk matrix replay over JTAG is verified on the YPCB (534/534 outputs);
  25 MHz/50 MHz ANE-core performance measurement remains future work.

The board setup follows the `~/openTPU` YPCB-00338 reference flow
(`allbilly/openTPU`): `xc7k480tffg1156-2` part, 50 MHz `SYS_CLK` on `AA28`
(LVCMOS18), LEDs `P30`/`M30`/`N30`, `CONFIG_VOLTAGE 1.8`, `CFGBVS GND`;
Vivado batch `create_project` → `build.tcl` for the bitstream, then either
`openFPGALoader` with the DLC10/Inspur CPLD chain or Vivado hardware manager
for programming.  This M1 flow uses Vivado hardware manager
(`program_hw_devices`) and VIO readback.

Artifacts: `fpga/ypcb_m1/` (`make -C fpga ypcb-m1-smoke`,
`make -C fpga ypcb-m1-read`).

Sources used:

- [How Does the Apple Neural Engine Work?](https://joseignacio.vercel.app/m2-neural-engine-fpga) — M1 vs M2 summary and the 5116 example.
- [Bryngelson, *Apple Neural Engine: Architecture, Programming, and Performance*](https://arxiv.org/abs/2606.22283) — M1/H13 measurements.
- [ANE Guide, Numerics](https://ane-guide.readthedocs.io/en/latest/part-1-machine/03-numerics.html) — wide accumulator, tile, saturation, activation and edge rules.
- Repository history: M1 RTL and tests were removed when the project moved to M2.  The last complete M1 tree is commit `26b41b5` (`28bdc84^`).

## 1. M1 rules that must be implemented

| Stage | M1/H13 behavior | Current M2 behavior (do not reuse) |
|---|---|---|
| Input clean | NaN → `+Inf`; denormals flushed to `+0` in MAC mode | NaN keeps its sign; denormals kept |
| Product | fp16×fp16, round-half-to-even; subnormal products → `±0`; `0×Inf → +0` | Exact product, rounded to `2^-16` grid, ties away |
| 4-lane tile | Left-to-right `((l0+l1)+l2)+l3`; 12-bit significand; fixed 12-bit alignment window; RNE | No tile; one exact integer accumulator |
| Wide accumulator | fp32-class 24-bit significand, 8-bit exponent; running sum; `Inf−Inf → +0` | 32-bit signed fixed-point, sticky `±Inf` at 32768 |
| Output | fp32→fp16 RNE; `|value| ≥ 32768 → ±Inf` | fp16 conversion, ties away, sticky overflow |
| Bias | Added **after** conversion, in fp16, by the GOC epilogue | Loaded into accumulator **before** products |
| Scale/ReLU | fp16 scale + bias; ReLU; optional 33-knot PWL table | fp16 scale after conversion; ReLU; 33-knot table |
| Activation | 33-knot PWL, not a closed-form function; origin biases exist | Measured M2 tables; not bit-exact in RTL |

Paper probes that must pass before a bitstream is considered correct:

- `[4096] + 1024×[1]` → **5116**, not 5120.
- `[B,−B,1]×16` and `[B,1,−B]×16`: 16 survivors for B ≤ 4090, exactly **4** for
  B ≥ 4096.
- 32752 passes; 32768 → `+Inf`.
- `Inf − Inf → +0`.
- NaN → `+Inf`; MAC denormals → `+0`.

## 2. Where the M1 implementation lives now

The M1 RTL was restored from Git history (`26b41b5`) into `rtl/m1/`, isolated
from the M2 `rtl/core/`; its tests are in `sim/m1/`.

| File | Purpose |
|---|---|
| `rtl/m1/ane_fp16_unpack.sv` | clean fp16, NaN→+Inf, MAC denormal flush, weight formats |
| `rtl/m1/ane_fp16_multiplier.sv` | fp16 multiply, RNE, subnormal flush, `0×Inf` |
| `rtl/m1/ane_fp16_adder.sv` | fp16 add with fixed alignment window for the tile |
| `rtl/m1/ane_radix4_mac_tile.sv` | 4 multipliers + 3 serial 12-bit adders |
| `rtl/m1/fp16_to_fp32.sv` | tile output → fp32-class value |
| `rtl/m1/ane_wide_accum.sv` | 24-bit-significand running accumulator |
| `rtl/m1/ane_out_round.sv` | fp32→fp16 RNE with 32768 ceiling |
| `rtl/m1/ane_epilogue_goc.sv` | fp16 scale+bias, ReLU, 33-knot LUT |
| `rtl/m1/mac_engine.sv` | M1 integration with the same top-level port list as M2 |
| `sim/m1/test_mac_engine.py` | paper probes + 500 random dots + 200 epilogue cases |

The M1 test suite runs against `rtl/m1/`:

```bash
PATH=$PWD/.venv/bin:$PATH make -C sim/m1 lint
PATH=$PWD/.venv/bin:$PATH make -C sim/m1 test
```

It also passes from the original historical tree:
`git worktree add --detach /tmp/m1_tree 26b41b5`.

## 3. XC7K480T feasibility (measured)

I built the M1 `mac_engine` plus the 9-vector VIO smoke wrapper in Vivado
2026.1 for the attached YPCB, part **`xc7k480tffg1156-2`**, with the board's
50 MHz `SYS_CLK` constraint.  Post-implementation utilisation (VIO included):

| Resource | Used | Available | Utilisation |
|---|---:|---:|---:|
| Slice LUTs | 2,140 | 298,600 | 0.72% |
| Slice Registers | 1,186 | 597,200 | 0.20% |
| DSP48 | 5 | 1,920 | 0.26% |

Fit is not a problem on this device.  Timing is:

```text
WNS  = -16.103 ns
TNS  = -510.790 ns
```

The raw, unpipelined M1 design therefore closes to roughly **27–28 MHz**, not
50 MHz.  The critical path is unpack register → 4-lane tile → fp16-to-fp32 →
wide accumulator (85 logic levels, 36.1 ns data path).  The Gowin toolchain
agrees on the scale: the same M1 RTL is 4,024 LUT4 / 1,070 ALU / 581 DFF /
5 DSP and about 10.6 MHz at 27 MHz target.

The two blockers below were fixed in `rtl/m1/` during the restore; they are
kept here as the rationale for the Phase 2 work:

- Yosys reports **20 combinational loops** and latch inference in
  `ane_wide_accum` (and latches in `ane_fp16_adder`) from the old
  `always_comb` default/`break` style.  Vivado may accept the netlist, but it
  is not a clean implementation.
- The M1 bias rule is **after conversion** (`x*gain + bias` in fp16), unlike
  M2 bias-in-accumulator.  The 9-vector smoke test needs M1 expected values:
  test 2 is `(4 * 0.5) + 1 = 3.0` (`0x4200`), not `2.5` (`0x4100`).

## 4. Staged plan for the XC7K480T

### Phase 0 — isolate M1 from M2

- Create `rtl/m1/`, `sim/m1/`, `fpga/ypcb_m1/` (or `fpga/ypcb/m1/`).
- Do **not** overwrite `rtl/core/`; the M2 bitstream and tests must stay green.
- Add a `M1` source list and `make -C sim m1-test` target.

### Phase 1 — restore M1 sources and tests

Extract from `26b41b5` (`28bdc84^`) into `rtl/m1/`:

```bash
git show 26b41b5:rtl/core/ane_fp16_unpack.sv      > rtl/m1/ane_fp16_unpack.sv
git show 26b41b5:rtl/core/ane_fp16_multiplier.sv  > rtl/m1/ane_fp16_multiplier.sv
git show 26b41b5:rtl/core/ane_fp16_adder.sv       > rtl/m1/ane_fp16_adder.sv
git show 26b41b5:rtl/core/ane_radix4_mac_tile.sv  > rtl/m1/ane_radix4_mac_tile.sv
git show 26b41b5:rtl/core/fp16_to_fp32.sv         > rtl/m1/fp16_to_fp32.sv
git show 26b41b5:rtl/core/ane_wide_accum.sv       > rtl/m1/ane_wide_accum.sv
git show 26b41b5:rtl/core/ane_out_round.sv        > rtl/m1/ane_out_round.sv
git show 26b41b5:rtl/core/ane_epilogue_goc.sv     > rtl/m1/ane_epilogue_goc.sv
git show 26b41b5:rtl/core/mac_engine.sv           > rtl/m1/mac_engine.sv
git show 26b41b5:sim/test_mac_engine.py           > sim/m1/test_mac_engine.py
```

The old M1 suite passes in a temporary worktree:

```text
test_mac_engine_paper_probes          PASS
test_mac_engine_randomized_streams    PASS
test_mac_engine_with_epilogue_modes   PASS
TESTS=3 PASS=3 FAIL=0
```

Reproduce without touching the M2 tree:

```bash
git worktree add --detach /tmp/m1_tree 26b41b5
PATH=$PWD/.venv/bin:$PATH make -C /tmp/m1_tree/sim TOP=mac_engine TEST=test_mac_engine
```

### Phase 2 — remove synthesis hazards

In `ane_wide_accum` and `ane_fp16_adder`:

- Assign defaults at the top of every `always_comb`
  (`final_exp = 0; final_frac = 0; lzc = 0; carry_rne = 0; next_sum = 0;`).
- Replace `for (...) if (...) { lzc = ...; break; }` with a priority encoder
  that assigns on every iteration, or a `casez` leading-one encoder.
- Make every branch of `next_sum`/`add_result` total.
- Re-run `yosys synth_gowin`/Vivado synthesis and confirm no latch or
  combinational-loop warnings.

### Phase 3 — clock and pipeline

The YPCB has a 50 MHz `SYS_CLK` (pin `AA28`).  Do not change the board clock;
generate the core clock inside the FPGA.

| Milestone | Core clock | Divider | Expected result |
|---|---:|---:|---|
| A — functional bitstream | **12.5 MHz** | 50 ÷ 4 | 36 ns path fits 80 ns comfortably; fastest route to hardware |
| B — performance | **25 MHz** | 50 ÷ 2 | 36 ns path vs 40 ns requirement; likely closes, verify |
| C — stretch | **50 MHz** | 1 | requires deep pipelining and a faster wide accumulator |

Start with Milestone A, then try B.  A 12.5–25 MHz core is more than sufficient
for a VIO smoke test and a vector-ROM replay; the board has no UART and no
throughput requirement.

Pipeline stages for Milestone B/C:

| Stage | Work |
|---|---|
| S0 | unpack (already registered) |
| S1 | 4 product registers |
| S2 | tile add `l0+l1` (registered) |
| S3 | tile add `+l2` (registered) |
| S4 | tile add `+l3`, upcast register |
| S5 | wide accumulator add (registered feedback) |
| S6 | fp32→fp16 round (registered) |
| S7 | GOC scale+bias / ReLU / LUT (registered) |

Rules:

- Keep the **left-to-right tile order**; do not replace it with a tree.
- Shift `valid`/`last`/`clear` through the same stages so the first tile of a
  new dot resets the wide accumulator.
- The wide accumulator is a recurrence.  If S5 cannot close, use a 2-cycle add
  with a one-entry skid buffer and a `ready` backpressure signal.  For a VIO or
  ROM replay this costs nothing.
- Constraint the generated core clock explicitly:
  `create_generated_clock -name core_clk -source [get_ports SYS_CLK] -divide_by 4 [get_pins ...]`.
  Keep the board input clock at 20 ns.

### Phase 4 — Vivado bitstream flow

Create `fpga/ypcb_m1/`:

- `ypcb_m1_smoke.sv` — copy of `fpga/ypcb/ypcb_ane_smoke.sv` with the M1
  expected values and `mac_engine` from `rtl/m1/`.
- `ypcb_m1.xdc` — same YPCB pins (`SYS_CLK` AA28, LEDs P30/M30/N30,
  `CONFIG_VOLTAGE 1.8`, `CFGBVS GND`); add the divided core clock.
- `build.tcl` — Vivado project for `xc7k480tffg1156-2`, VIO, bitstream and
  `.ltx`.
- `program_read.tcl` — program over DLC10 and assert the VIO result.

Commands:

```bash
make -C fpga ypcb-m1-smoke
make -C fpga ypcb-m1-read
```

Expected 9-vector result:

```text
PROBE done = 1
PROBE last_result = c900
PROBE pass = 1
PROBE test_idx = 9
HARDWARE PASS: 9/9 M1 vectors matched on xc7k480t_0
```

The one changed vector is test 2: M1 expects `0x4200` (3.0), not `0x4100`.

### Phase 5 — verification

1. **Simulation:** restore and extend `sim/m1/test_mac_engine.py`; paper
   probes, 500 random dots, 200 epilogue cases, plus NaN/Inf/denormal/overflow.
2. **VIO smoke:** 9 vectors on the YPCB, including the M1-specific bias test.
3. **Bulk replay:** put 1k–10k vectors plus expected values in BRAM/ROM and
   expose `pass`, `done`, `cases_run`, `fail_count` through VIO; or use the
   YPCB JTAG-to-AXI bridge for a larger stream.  No UART is available on the
   YPCB.
4. **Optional SoC:** `ane_feeder`/`ane_soc` can instantiate M1 `mac_engine`
   (same port list), but the 4-tile 5120 test becomes **5116**, and four M1
   tiles need a fit check.

## 5. Risks / decisions

| Risk | Mitigation |
|---|---|
| Raw M1 is ~27–28 MHz, not 50 MHz | 12.5 MHz core first; try 25 MHz; pipeline for 50 MHz |
| Wide-accumulator latches/loops | Phase 2 cleanup is mandatory |
| M1 “bit-exact” claim is only paper probes + oracle, not measured silicon | Call it **M1-paper-compatible**, not silicon-verified |
| Bias position differs from M2 | M1 bias is after conversion; use M1 expected values |
| Tile order | Keep LTR; validate against cancellation sweep |
| Activation table | Keep Bypass/ReLU; LUT is approximate until an M1 table is measured |
| No Tang Nano | Not needed; target is the attached XC7K480T/YPCB |

## 6. Recommendation

Proceed in this order:

1. Restore M1 into `rtl/m1/` and re-run the passing M1 tests.
2. Fix the wide-accumulator/adder synthesis loops.
3. Build a **12.5 MHz** XC7K480T VIO smoke bitstream and run the 9 M1 vectors.
4. Add a ROM/VIO bulk replay for 1k–10k M1 vectors.
5. Pipeline to 50 MHz only if performance is required; 25 MHz may close without it.

The M2 bitstream and tests remain untouched throughout.
