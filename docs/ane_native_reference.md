# Native ANE references checked

This note records what was read from the external ANE references and what
this repository may and may not claim from them.

- `allbilly/ane`: shallow, read-only checkout of commit
  `388a6e689c13ac64e3b7ce9c60b2bb941270c252` (`/tmp/opencode/ane-ref`).
- `~/openTPU`: YPCB-00338 reference at commit
  `6552db7bea67f06017e441faad2801661476efc6`.
- `allbilly/freeane`: shallow, read-only checkout of commit
  `fa0fcf07cd99188a1b09c1e0e444d636b68ad094` (`/tmp/opencode/freeane-ref`).
- `allbilly/ane_driver`: shallow, read-only checkout of commit
  `8626092926cd4cb27fffcf9e8641b730006d4b13` (`/tmp/opencode/ane-driver-ref`).

None of the references is vendored into this repository.

## allbilly/ane: native ANE register programming

The repository runs ANE operations from userspace on M1 Asahi Linux by
programming the NPU registers directly.  Its `how_to_parse_hex_blob.md`
documents the H13 task-descriptor buffer layout (H13 is the M1/A14 ANE):

| Segment | Offset | Size | Contents |
|---|---|---|---|
| Task descriptor | `0x000` | 44 | W0-W9, kernel DMA |
| Firmware DMA | `0x02c` | 0xf8 | 62 big-endian words |
| Common + source | `0x124` | 136/184 | to `0x1ac`/`0x1dc` |
| L2 | `0x1dc` | 57/68 | to `0x214`/`0x220` |
| PE + NE | `0x228` | 43/44 | to `0x253`/`0x254` |
| Destination | `0x254` | 31/32 | to `0x273`/`0x274` |

Field decodes given there include W0 `tid`, `nid`, `eon`; W8 `rbase0`,
`rbe0`, `rbase1`, `rbe1`, `wbase`, `el0_en`; InDim/OutDim `h`, `w`; ChCfg
`infmt`, `pad0`, `outfmt`; ConvCfg `kw`, `kh`, `sx`, `px`, `ox`, `oy`; and
SrcFmt/DstFmt `fmt_mode`, `truncate`, `mem_fmt`, `interleave`.

The submission ABI in that repository passes a command buffer and a BTSP
buffer through the ANE DRM driver; a single-tile submission has
`td_size = tsk_size = 628`, `td_count = 1`, and the task descriptors are
chained by a next-pointer word for multi-tile submissions.  `problem.md`
records the HWX task-descriptor offsets and sizes for several compiler
generations (`0x4000`/`0x274` for old H13, `0x8000`/`0x1f8` for the compact
macOS 26 layout).

`REGISTER_PROGRMMING.md` in that repository carries a large register diff
analysis.  Its title marks it "AI slop": the register hypotheses there are
useful leads, not authoritative semantics.

### What this repository uses

- The segment names and field names above are documentation vocabulary only.
- `silicon/ane_task.py` decodes an H13 task-descriptor buffer into named
  fields (checked by `oracle/test_ane_task.py`).  It is an inspection tool:
  it never executes or translates a descriptor.
- The strict-rejection posture in `rtl/m1/mac_engine.sv` already refuses
  unsupported weight formats and activation modes instead of guessing.
- The local replay ABI in `docs/rknpu_lessons.md` remains the only command
  format accepted by this repository's DMA.

The decoder covers the legacy BTSP buffer layout above.  Newer ANECompiler
outputs use a compact task descriptor (magic `0x4401f800`, `0x1f8` bytes);
the GPT-2 training dumps in that repository are in the compact form and are
not decoded here.

One field conflict is recorded rather than hidden: `REGISTER_PROGRMMING.md`
masks W8 `wbase` as six bits, but its own example comments pack `wbase=4`
and `wbe=1` at bits 12 and 17.  The decoder uses the five-bit field plus the
separate enable bit.

### What it does not establish

The ANE is a full pipeline with TileDMA, an L2 cache, kernel DMA, a
convolution/NE datapath and a firmware CPU.  This repository's M1 core is a
four-lane fp16 dot engine with an epilogue, and `rtl/dma/m1_dma.sv` is a
descriptor engine for the local replay ABI.  Decoding a native descriptor
does not make this FPGA an ANE, and a native command stream cannot be
executed here without emulating that whole pipeline.  No claim of native
descriptor compatibility is made, and native descriptors must never be
submitted to the local replay decoder.

## ~/openTPU: YPCB DDR3 reference

The YPCB-00338 reference provides a generated LiteDRAM core for both DDR3
channels (`boards/ypcb-00338/litedram/otpu_litedram.v`) with 512-bit native
ports, ECC, per-channel BIST and a self-calibration CPU, plus the pin, VREF,
MMCM and PHY-placement constraints and the host calibration flow
(`opentpu/host/ddrcal.py`).  This repository uses that core as the external
memory for the YPCB DDR bring-up; it does not import openTPU's accelerator or
command semantics.

The DDR image and its qualification receipt are produced by
`fpga/ypcb_m1/build.tcl -tclargs ddr`, `program_ddr.tcl` and
`replay_ddr.tcl`.

## allbilly/freeane: host runtime and RTL integration

FreeANE is the C/C++ host runtime for `Y = X W^T` on the ANE.  Its RTL
backend compiles this repository's `rtl/freeane/linear_engine.sv` and
`rtl/core/*.sv` into a Verilated engine, so it is also an integration check
for this tree.

Engineering points adopted or confirmed here:

- Tiling: rows in 32s, reduction chunks up to 4096 terms, output stripes up
  to 16384 columns, and the padded FP16 weight buffer capped at 64 MiB
  because a measured 2x cliff starts above it.
- Row scaling by exact powers of two before FP16 conversion, with each
  partial reversed and added in FP32.  Tiny weight channels are lifted
  separately.
- The M1 accumulator is a signed Q16.16 running sum with a separate product
  overflow check; the FP16 readout preserves finite exponent 30 and the
  accumulator's sticky infinity.  `32752 + 8` rounds to `32768` and reads
  out as `+Inf`.  A split pass targets a conservative 32736.
- The N=K=768 schedule is four linked tasks at byte offsets `0x000`,
  `0x200`, `0x500` and `0x700`; each packet header is
  `(count-1)<<26 | address`, the encoding `silicon/ane_task.py` decodes.
- The RTL command decoder follows task links, checks register blocks and
  requires the row count, N and K to agree across stages before running the
  engine from the command's geometry.  This repository's `m1_dma` applies
  the same principle to the local replay ABI: it validates the descriptor
  completely before feeding the engine.

Cross-check run on 2026-12-22 against commit `fa0fcf0`: the ORACLE suite and
the RTL suite both pass 8/8.  The RTL build compiles this checkout
(`FREEANE_RTL_ROOT`) and its `simulation-RTL` test passed in 86.44 s, so the
`rtl/freeane/linear_engine.sv` wrapper and `rtl/core` MAC agree with
FreeANE's host scaling and readout model.

## allbilly/ane_driver: Linux KMD for the real M1 ANE

`allbilly/ane_driver` (checked 2026-12-23 at commit
`8626092926cd4cb27fffcf9e8641b730006d4b13`, read-only at
`/tmp/opencode/ane-driver-ref`) is a loadable kernel module plus a runtime
device-tree overlay that exposes the base-M1 (T8103) ANE on Asahi Linux as
`/dev/accel/accel0`.  Its README documents hardware revalidation on real
silicon (all ten operation checks, GPT-2 parity and training against the
sibling `allbilly/ane` checkout).

What this establishes, and what it does not:

- It corroborates that native ANE command execution exists on real M1
  silicon under a Linux KMD.  That is the upstream author's hardware, not
  this FPGA; nothing here changes the deferred "execute the original
  command stream" disposition in `docs/rknpu_lessons.md`.
- No driver code, command encoding, register semantics or DART/TM layout is
  imported.  The FPGA's DMA remains the documented local replay ABI, and
  native descriptors never reach it.

Engineering practices confirmed by its host-side test suite (`make test`,
run 2026-12-23: every check PASS except the two optional real-ANE fixture
SKIPs that require the `ANE_T2_HWX` artifact):

- Validate the submission envelope before touching hardware: first
  descriptor, minimum chain space, bootstrap capacity and aligned command
  boundary.  This matches `m1_dma` validating a descriptor completely
  before feeding the engine.
- Quarantine rather than reuse on ambiguity: partial map/unmap, failed
  recovery or uncertain teardown keeps resources retained, and successful
  retirement never reopens the engine.  The DMA analogue here is that a
  fault requires a bus reset and earlier writes may persist.
- Host-testable policy code: the width-64 guard and private-buffer backend
  are kernel-buildable but run without a device, which is the same
  separation this repo keeps between `oracle/` model tests and board tests.
