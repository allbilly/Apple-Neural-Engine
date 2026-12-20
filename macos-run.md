# macOS ANE work

Open steps here require macOS on the physical M1. Static driver analysis
was completed from Apple's T8103 restore image. Hosted macOS CI work
(compiler experiments, artifacts) is in [todo.md](todo.md), and so is all
Linux/Asahi work.

## Runtime and counters (macOS on the physical M1)

- [ ] Find whether `aned` really zeroes `StatsMask` for third-party clients and
  whether a debug-compiled program with a non-zero mask loads. This is the
  untried cell.
- [ ] Trace `_ANEModel.perfStatsMask` → `_ANEPerformanceStats`
  (`driverMaskForANEFMask:` 0→0, 1→1, 2→4, 4→8, 8→2, >0xF→0).
- [x] Resolve `ANEHWDevice+0x372d`: `initializeANEProperties` writes 1
  (`0x3598 + 0x195`) in T8103 build 25G83. This is static evidence only.
- [ ] IOReport whole-engine DRAM bytes, energy and clock residency around
  CoreML workloads for the frozen sizes below.
- [ ] If IOReport is insufficient, check which stats-buffer fields are
  available. The H13 driver table has ten entries; the framework names 24
  across targets. The observed debug records do not specify a buffer layout.

### Frozen IOReport experiment

Same weight-byte series as the TM sweep, measured on macOS with the ANE,
recording DRAM bytes, energy and clock residency:

| Size | Prediction to check |
|---|---|
| 60, 63, 64 MiB | flat bytes/MiB (H1) |
| 65, 68, 72 MiB | a slope rise if above-cap work re-reads weights (H1); flat if it is pure bandwidth (H2) |
| 64+8, 36+36, 4×18 MiB | split traffic close to the sum of parts under H1 |

Decision rules are in
[docs/freeane-driver-scope.md](docs/freeane-driver-scope.md#controlled-weight-cliff-experiments).
Record predictions before capturing; report misses, do not widen ranges.

### Capture procedure (physical M1 only)

Use arm64 Python 3.11 with Xcode command-line tools. From the repo root:

```sh
mkdir -p build
python3.11 -m venv build/ct
build/ct/bin/pip install coremltools==9.0 numpy==1.26.4
xcrun clang -fobjc-arc -dynamiclib -framework Foundation -lIOReport \
  silicon/h13_ioreport.m -o build/h13_ioreport.dylib
build/ct/bin/python -m silicon.h13_ioreport build/h13_ioreport.dylib build/inventory
plutil -p build/inventory/channels.plist | grep -Ei 'ANE|neural|dram|dcs'
```

Check channel scope and units. System-wide DRAM traffic cannot by itself
establish ANE reads. If usable channels exist, close other ANE workloads:

```sh
build/ct/bin/python -m silicon.h13_ioreport build/h13_ioreport.dylib \
  build/m1-ioreport --capture
```

Use a fresh directory per trial. The sampler runs 32-row FP16 projections
with K=4096, 31 active inputs per row and shared dense ±1 weights. Each split
uses the same weight slices as the combined model. Four warmups precede 32
repetitions and a matched idle window. Inspect `runs.jsonl` and the active
and idle plist deltas. Verify placement with Instruments and check physical
tiling separately: `CPU_AND_NE` permits CPU fallback and Core ML may split
large weights. Reject attribution if either check fails. Normalize idle
traffic to active time before subtracting and dividing by repetitions and
logical MiB. Record raw measurements even when predictions miss.

## Kernel extension extraction

- [x] [T8103 restore analysis](docs/freeane-driver-scope.md#t8103-restore-analysis)
  recovered `AppleH11ANEInterface` from macOS 26.6.2 (25G83). No macOS boot
  is needed to repeat extraction. Recheck static findings on other builds.
