# Native ANE references checked

This note records what was read from the two external ANE references and what
this repository may and may not claim from them.

- `allbilly/ane`: shallow, read-only checkout of commit
  `388a6e689c13ac64e3b7ce9c60b2bb941270c252` (`/tmp/opencode/ane-ref`).
- `~/openTPU`: YPCB-00338 reference at commit
  `6552db7bea67f06017e441faad2801661476efc6`.

Neither reference is vendored into this repository.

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
