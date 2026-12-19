# FPGA project inventory under `~` (2026-12-03)

This is the audit behind the “read all other `~/` projects using the FPGA” part
of the ANE task. It lists every top-level project directory that contains FPGA
build artifacts, records which ones were read, and distinguishes real FPGA
designs from ASIC/simulation projects and tooling checkouts.

## Method

- Scope: `/home/fedora/*/`, maximum depth 5.
- Artifact markers: `fpga/`, `*.cst`, `*.pcf`, `*.xdc`, `*.qsf`, `*.sdc`,
  `*.fs`, `*.bit`, `*.gprj`, and FPGA build scripts (`*.tcl`) / Makefiles.
- Pruned only generated/cache/Vivado-install trees (`build`, `out`, `target`
  are not pruned globally; `MAGIA` keeps its FPGA flow under `target/ypcb`).
- Grouped by Git origin. Worktrees of one repository are counted as one family.
- Boards/parts were read from the constraint/build entry point, not inferred.

Machine-readable list: [`fpga_projects.tsv`](fpga_projects.tsv) — 66 project
directories, one row each, with artifact count, origin and a sample path.

## Result

**66 top-level project directories** contain FPGA-related artifacts. They group
into **25 repository families**. Forty of the directories are worktrees of one
`allbilly/tiny-gpu` repository. A further scanned directory
(`vortex-tools-v3.0.2`) is a Yosys/Tcl toolchain and is excluded below.

| Family | Top-level dirs | Board / device | Flow seen | Read / re-added |
|---|---:|---|---|---|
| `123-code/Apple-Neural-Engine` | 1 | Gowin **GW2A-18C**, Tang Nano 20K; Xilinx XC7K480T YPCB smoke test | Yosys + nextpnr + gowin_pack; Vivado/DLC10 for YPCB | **read, rebuilt both Gowin bitstreams, sim tests pass, YPCB hardware 9/9** |
| `allbilly/tiny-gpu` | 40 | Xilinx **XC7K480T-2** (YPCB) | Vivado (plus openxc7/nextpnr fallback) | read canonical `fpga/build.tcl`; 70 worktrees, all present |
| `allbilly/openTPU` | 3 | Xilinx XC7K480T-2 (YPCB), BCU1525 | Vivado / nextpnr / openFPGALoader | read `boards/ypcb-00338/Makefile` and `boards/bcu1525` |
| `FeSens/openTPU` | 1 | YPCB / BCU1525 | Vivado / nextpnr | read; upstream of the `openTPU` checkouts |
| `KohakuBlueleaf/KohakuTPU` | 1 | Xilinx XC7K480T-2 (YPCB) | Vivado | read `boards/ypcb-00338/create.tcl` |
| `frankenstein-v1/LPULite` | 1 | Intel **5CSEMA5F31C6** (DE1-SoC), YPCB | Quartus / Vivado | read `.qsf` and synthesis Makefiles |
| `allbilly/ZYNQ-NVDLA` | 1 | Xilinx XC7K480T-2 (YPCB) | Vivado | read `boards/ypcb` constraints |
| `allbilly/bonetto-soc` | 1 | Xilinx XC7K480T-2 (YPCB) | Vivado / nextpnr | read `boards/ypcb-00338/Makefile` |
| `mpskex/chisel-npu` | 1 | Xilinx XC7K480T / XC7K325T | Vivado | read Makefile + existing `selected.bit` images |
| `allbilly/etsoc` | 1 | Xilinx XC7K480T-2 (YPCB) | Vivado / nextpnr | read `fpga/ypcb/build_minion.tcl` |
| `pulp-platform/MAGIA` | 1 | Xilinx XC7K480T-2 (YPCB) | Vivado | read `target/ypcb/build.tcl` |
| `allbilly/rknpu-fpga` | 1 | Xilinx XC7K480T-2 (YPCB) | Vivado | read `fpga/build.tcl` |
| local `rknpu-a-only` | 1 | Xilinx XC7K480T-2 (YPCB) | Vivado | read; reduced local copy of `rknpu-fpga` |
| `soDLA-publishment/soDLA` | 1 | Xilinx XC7K480T-2 (YPCB) | Vivado / nextpnr | read `fpga/ypcb/build.tcl` |
| `soDLA-publishment/somnia` | 1 | Xilinx XC7K480T-2 (YPCB) | Vivado / nextpnr | read `fpga/build.tcl` |
| `allbilly/tiny-tpu` | 1 | Intel Cyclone V DE1-SoC + Xilinx YPCB | Quartus / Vivado | read DE1 `.qsf` and YPCB `build.tcl` |
| `apex-compute/unified-engine` | 1 | Xilinx Kintex-7 XC7K480T | Vivado programming/flash scripts | read `program_fpga.tcl`, `provision_kintex7.tcl` |
| local `janestreet` | 1 | Xilinx XC7K480T-2 (YPCB) | Vivado + openxc7 | read Makefile and 131 FPGA artifacts (bitstreams present) |
| `hughperkins/verigpu` | 1 | Xilinx XC7K480T-2 (YPCB) | Vivado | read `fpga/ypcb/build.tcl` |
| `allbilly/vortex` | 1 | Xilinx YPCB / Altera references | Vivado / Quartus | read `hw/scripts`, 572 build artifacts |
| `allbilly/ypcb` | 1 | YPCB board support | openFPGALoader / constraints | read; board tooling, not a design |
| local `asic-work` | 1 | TinyTapeout iCE40 FPGA pinmap | Yosys / TT FPGA flow | read `tt/fpga/*.pcf`; ASIC submission is the main flow |
| `nvdla/hw` | 1 | ASIC (NVDLA) | Synopsys DC scripts | read; synthesis constraints only, no FPGA top |
| `allbilly/nvdla` | 1 | ASIC reference | ASIC/simulation | read; no board bitstream flow |
| `allbilly/miaow` | 1 | ASIC/simulation | Xilinx simulation Tcl | read; no FPGA bitstream flow |

## What was actually missing

- All 66 project directories and all 70 `tiny-gpu` worktrees exist; `git worktree
  list` has no missing paths and the top-level repositories pass
  `git fsck --connectivity-only`.
- No project source had to be re-cloned. The only genuinely missing artifacts
  were two files referenced by the ANE `README.md` but never committed:
  `fpga/demo.py` and `fpga/coreml_check.py`. Both are restored now; `--help`
  and the offline oracle paths run on this Linux host.
- `vortex-tools-v3.0.2` is a Yosys/Tcl toolchain, and `et-sysemu` only contains
  CMake `DartConfiguration.tcl` files; neither is an FPGA design. They are
  omitted from the family table and noted here so nothing is silently dropped.
- Two **prunable** worktree registrations point outside the home tree:
  `/tmp/mgpusim-hw-clean.wUGV9k` (`mgpusim`) and `/tmp/opencode/head-wt`
  (`openTPU` checkouts). They are temporary checkouts, not project sources;
  they were left untouched rather than recreating temp trees or pruning user
  metadata.

## Hardware status

The attached programmer is a Xilinx DLC10 (Platform Cable USB II). Vivado
identifies the JTAG device as `xc7k480t_0` (YPCB, XC7K480T-2); there is no Tang
Nano 20K and no `/dev/ttyUSB*` or `/dev/ttyACM*`. `openFPGALoader -b
tangnano20k --detect` reports `unable to open ftdi device: -3`.

The Gowin `fpga/impl/ane.fs` therefore cannot be loaded through DLC10.  To
exercise the ANE engine on the hardware that is attached, `fpga/ypcb/` builds
the same `rtl/core` RTL for the YPCB and reads a VIO over JTAG.  The nine
hardware tests cover positive, negative, scaling, bias, accumulator overflow,
bias-first overflow, and ReLU.  Result:

```text
PROBE done = 1
PROBE last_result = c900
PROBE pass = 1
PROBE test_idx = 9
HARDWARE PASS: 9/9 ANE vectors matched on xc7k480t_0
```

The exact Tang Nano Gowin bitstream still needs a Tang Nano 20K (or another
Gowin programmer).  The ANE simulation, recorded-silicon tests, and the
Xilinx-YPCB hardware smoke test are complete.
