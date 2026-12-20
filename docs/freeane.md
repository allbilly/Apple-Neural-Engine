# Base M1 FreeANE linear verification

Hosted simulation requires no ANE driver. See [driver scope and evidence
requirements](freeane-driver-scope.md) for the hardware investigation and
why kernel development is outside the current plan.

The three checkouts are `Apple-Neural-Engine`, `freeane` and `llama.cpp`
(`freeane` branch) in sibling directories. The standalone RTL smoke test
only requires this checkout. Use Linux, Verilator 5.046, Tcl, a C++17
compiler supporting `_Float16`, CMake and Python 3.11 with `requirements.txt`.
Run from this repository with the Python environment active:

```sh
python -m pytest -v oracle/
make -C sim lint
make -C sim test
make test-m1
make test-reduction-rtl
make test-board
make benchmark-bulk
make test-jtag
make test-runtime
bash silicon/build_ggml.sh ../freeane ../llama.cpp RTL ../llama.cpp/build-freeane-rtl
bash silicon/build_ggml.sh ../freeane ../llama.cpp ORACLE ../llama.cpp/build-freeane-sim
```

Run these in order: the JTAG mock reads the AXI commands and readback
from `test-m1` and compares against `benchmark-bulk`. These checks run
in simulation. The reduction replay tests the experimental paper MAC.
Neither establishes physical FPGA performance or native ANE reduction.

Run these checks on Asahi. Both hosted Linux workflows are manual only.
Dispatching integration runs F16 and Q8_0 GGML checks and full runtime replay. The integration
artifact records the three resolved checkout SHAs. The first hosted [CI run 50454898928](https://github.com/allbilly/Apple-Neural-Engine/actions/runs/50454898928)
passed all simulation steps on x86 `ubuntu-24.04` at
`c6cc424962b9d695a573fee8393f21b64941055b`. See [the plan](../todo.md) for integration workflow dependency pins.

On 2026-12-19 local ARM64 replay with FreeANE `2fb6952`, llama.cpp
`7c36cef95` and Verilator 5.046 passed both F16 and Q8_0 `MUL_MAT`
cases with two RTL submissions total. RTL and oracle each matched 7,488
scaled outputs twice and 3,072 raw outputs. The board simulation passed
9/9 vectors. Physical FPGA results remain open.

[Hosted x86 integration](https://github.com/allbilly/Apple-Neural-Engine/actions/runs/50497593720)
passed at `e936bea3cf1ea010a42514718ca4acc24e7ff2ab` with runtime
`2fb695284a5e3935ee5d0cda830c4332d1551bc6` and llama.cpp
`7c36cef952d9fbb9c6041d88e5c613237d904ddc`. RTL and oracle each matched
7,488 outputs twice and 3,072 raw outputs. F16 and Q8_0 passed with two
RTL submissions. Artifact SHA-256: `e34c51114ac757798bc9db4a3fcee59cbb47623e9d8c13bad854c178e64954fa`.

`test-m1` samples the recorded columns with random input stalls, a mid-stream
reset, back-to-back dots and batch rollover. `test-runtime` builds the
Verilated archive `build/rtl/libfreeane-rtl.a` and the integer oracle. Both
reuse FreeANE's preparation, transpose, padding, scaling and submission
counter. The scripts verify exact output bits twice per prepared plan.
Use a fresh build directory after changing Verilator module parameters:
stale generated source lists can survive an incremental CMake build.

The integration workflow takes two immutable commits that include the
corresponding runtime and GGML changes. They must be accessible to the
runner. Physical testing runs locally on Asahi. For optional automation,
only reviewed main-branch dispatches with an approved `hardware`
environment may execute on the `freeane-asahi` runner. Provision the
dependencies above, the driver and local models on that runner.

`test-board` uses Verilator stand-ins for VIO and BUFG and checks nine
directed vectors on the YPCB smoke design. `make -C fpga freeane-smoke`
builds a separate XC7K480T image with Vivado. `make -C fpga freeane-read`
programs the attached board and checks VIO. The optional `freeane-ypcb`
runner requires Vivado, a dedicated board and DLC10. The physical test
does not run on a pull request. The smoke design verifies the MAC profile,
not the matrix controller or the original paper-derived bitstream. The
intended role of the YPCB is FPGA-accelerated RTL verification: replaying the
shared M1 reference corpus and larger matrix or layer workloads when the RTL is
unchanged, without rebuilding the bitstream for every vector set. Its first
benchmark must compare an identical matrix replay workload end to end against
Verilator, including host transfer and checking overhead; no speedup is claimed
until that is measured.

`make test-m1` also simulates `rtl/freeane/bulk_replay.sv`. Load a tile
while idle using one 64-bit write per clock. Bank 0 holds input rows;
banks 1 and 2 hold even and odd weight columns. Each row or column pair
starts at address `index*1024`, with four FP16 words per beat, low lane
first. Bank 3 holds expected pairs in the low 32 bits at `row*16+col/2`.
Pulse start after loading and keep dimensions stable until done. Tiles
support 1–32 rows, 2–32 even columns and pitches divisible by four through
4096. The first failure index is row-major within the tile. The cocotb
test checks seven tiles (534 outputs), injects two errors and reloads
without reset. The reported cycles exclude loading. BRAM inference, the
board transport and physical timing remain unverified.

### Bulk replay benchmark

Run `make benchmark-bulk` to build the Verilator adapter and benchmark it.
For a longer run use `python3 silicon/bulk_replay.py --sim build/bulk/Vbulk_replay --runs 20`.
Omitting `--sim` packs the image and manifest without a simulator. The
default outputs are `build/bulk.bin` and `build/bulk-report.json`.

The image concatenates seven records. Each begins with three little-endian
uint32 values (rows M, columns N, pitch K), then four contiguous banks:
M×K FP16 inputs, N/2×K even weights, N/2×K odd weights and M×N FP16
references. The loader inserts the address gaps specified above. Each
record occupies `12 + 2*(M*K + N*K + M*N)` bytes. For the current 534
outputs the 286,144-byte image has SHA-256
`9a6798ceca236cfe8b0926bd3b72add88e746bf72d2829713afef2896263f106`.
`make test-m1` compares each packed payload hash against the independent
cocotb bank loader. The adapter captures every valid output pair in order.
The host checks raw bits, counts and first-failure fields, then repeats the
raw tile with two flipped reference bits outside the timed section.

Cold runs start a new Verilator process; warm runs reuse it. Both repack,
load and check every tile from in-memory captures. Total time excludes
compilation, disk I/O and process teardown. The report separates packing,
loading and pipe overhead (including status), simulated execution, output
readback and host checks. It records per-tile input, reference and result
hashes plus source and executable hashes. These measurements include
the simulated BRAM interface; they do not measure JTAG or FPGA execution.

### JTAG-to-AXI replay

`make test-axi` runs the host transactions against `bulk_axi` in Verilator
and checks `build/axi.readback` against `build/axi.bin`. The AXI4-Lite
slave accepts one outstanding read and write, independently buffers AW
and W, and requires aligned full-word writes. Addresses are byte offsets:

| Offset | Access | Meaning |
|---|---|---|
| `0x00` | R/W | Read busy/done/invalid in bits 0/1/2; write 1 to start |
| `0x04` | R/W | `rows \| columns << 8 \| pitch_k << 16` |
| `0x08`, `0x0c`, `0x10` | R | Cycles, passed, failed |
| `0x14`, `0x18` | R | First failing index (`0xffffffff` if none), then expected low/actual high |
| `0x1c` | R | Interface ID `0x414e4501` |
| `0x1000` | R | Completed output pairs, packed row-major, four bytes per pair |
| `0x40000`, `0x80000`, `0xc0000` | W | Inputs, even weights, odd weights; 8192 bytes per row or column pair |
| `0x100000` | W | Expected pairs, 64 bytes per row |

Write low then high halves consecutively for each 64-bit word. A high
half without the matching low address returns SLVERR. Writes while busy,
partial writes and reads outside the completed result range also return
SLVERR. Starting with invalid dimensions sets the invalid bit.

On `feat/fpga`, `make -C fpga freeane-bulk` targets the dedicated XC7K480T and generates
utilization and timing reports under `fpga/ypcb_m1/build/bulk`. This
Vivado build and the vendor IP are unverified. With that bitstream already
programmed on the approved runner, run from the repository root:

```sh
python3 -m silicon.bulk_axi build/bulk.bin --commands build/device.commands
vivado -mode batch -source fpga/ypcb_m1/replay_axi.tcl -tclargs build/device.commands build/device.readback
python3 -m silicon.bulk_axi build/bulk.bin --check build/device.readback
```

The Tcl script checks the interface ID and polls each start with a
30-second deadline. It issues individual AXI4-Lite transactions; physical
transfer cost and any benefit from upgrading to AXI bursts remain open.

### Paired JTAG benchmark

Run `make test-axi` and `make benchmark-bulk` once to produce the AXI
fixtures and direct Verilator baseline. `make test-jtag` uses Tcl 8.6
to check every command against those fixtures, replay the register dump
and exercise comparison failures. `build/jtag-mock.json` reports host
test timings only. It omits speedup and sets the bitstream hash to null.

On the approved runner with the bulk image already programmed:

```sh
python3 -m silicon.benchmark_jtag --baseline build/bulk-report.json \
  --bitstream fpga/ypcb_m1/build/bulk/bulk.runs/impl_1/ypcb_bulk.bit \
  --runs 10 --output build/jtag-board.json
```

Each pair launches Vivado once. Cold includes process startup, hardware
connection and interface identification. Warm reuses that session. Both
reload every tile. Total latency sums independently timed packing and
command generation, startup, AXI writes, start through completion polling,
result reads and host verification. The two command files are prepared
before launch and checked after the pair. Host-visible execution includes
JTAG polling; the per-tile cycle counts measure the RTL interval separately.
Synthesis, programming, capture loading and teardown are excluded.

The report includes raw phase samples, P50/P95 timings and throughput,
the two repository revisions, shared RTL hash, baseline and vector hashes,
and SHA-256 of the supplied bitstream file. The runner must ensure that
file was programmed; the interface ID alone cannot attest the loaded image.
The harness requires the same shared RTL, tile order, shapes, inputs,
expected bits, output hashes, counters and cycles. Only verified board
runs report Verilator/JTAG latency ratios. A readback mismatch exits
nonzero and preserves the offending dump and diagnostic in the report.

## macOS and Asahi comparison references

### Reproducing the physical M1 comparison

This optional cross-check requires a physical M1 Mac. The saved Asahi
report is sufficient for the Linux side. No hardware runner is required
for a local comparison.

For optional automated runs dispatch [FreeANE integration](../.github/workflows/freeane.yml)
on `main` twice at the same commit, choosing `freeane-asahi` and
`freeane-macos` for `paired`. Leave `hardware` and `fpga` unchecked.
The default `none` skips this job. Each runner needs exclusive use of the
base M1, native Python 3 with NumPy, CMake and a C++17 toolchain. Configure
reviewers on this repository's `hardware` environment and restrict it to
`main`. Verify both revisions before approval. Download each `paired-*`
artifact for comparison.
Run `python3 -m silicon.paired_m1 --compare asahi/paired.json macos/paired.json`
to check both against the pinned input, output and token references.

Use separate clean checkouts of `allbilly/freeane` and `allbilly/llama.cpp`
at the [P0 revisions](../todo.md). On each base M1 host, use native arm64,
NumPy and a C++17 compiler. Reserve the device for this run. From the RTL
repository, with `FREEANE` and `LLAMA` set to absolute checkout paths:

```sh
(cd "$FREEANE" && bash scripts/ci_llamacpp.sh "$LLAMA")
python3 -m silicon.paired_m1 "$FREEANE" "$LLAMA" > "$FREEANE/.ci/results/paired.json"
```

The first command builds hardware and CPU plugins, checks linked and dynamic
GGML, and benchmarks the pinned model. The second links the same hardware
archive and keeps two prepared weight matrices alive. It runs A, B, A on
the same 33 rows, reversing the order of weight rows for B. Each run must
submit two batches and reproduce 6,336 archived FP32 words, including signed
zeros. On mismatch the report shows the first differing word and both bit
patterns. Compare input and weight hashes before comparing output hashes.

The probe also builds a temporary copy of the pinned `llama-simple` example
with token logging immediately after greedy sampling. A CPU-only directory
excludes the FreeANE plugin. CPU and ANE must each reproduce the eight IDs
in [the decode reference](../silicon/smollm2-decode.json). Keep both hosts'
`.ci/results/` directories and record OS build, chip, compiler and revision
alongside the reports. Submission counters verify backend calls; use
independent placement traces for any claim about native reduction.

### Asahi baseline after driver rollback

The separate [protected FreeANE run 50457494861](https://github.com/allbilly/freeane/actions/runs/50457494861)
passed its reviewer check and `self-hosted, ARM64, freeane-asahi` hardware
job. Its [archive](https://github.com/allbilly/freeane/actions/runs/50457494861/artifacts/17300726717)
matched the GitHub digest `d022aff4cc200bcb1b312c1ac9d33c54dfcfea3462efbfe41f060ab22fecd82e`.
`revisions.log` records FreeANE `ca5872efb55352b2a60ae516887151268f1f3468`
and llama.cpp `7c36cef952d9fbb9c6041d88e5c613237d904ddc`. Nine CTests
and 161 `MUL_MAT` cases per backend (linked and dynamic) passed. SmolLM2
matched eight tokens with 1,704 submissions. macOS jobs built the software.
This run used a different runtime revision from the local results below
and did not run this repository's layer or decode RTL replay.

#### Local M1 replay

The [local Asahi tests](#asahi-hardware) on the physical T8103 used
isolated checkouts of RTL `df72b02`, runtime `2fb6952` and llama.cpp
`7c36cef95`, with Verilator 5.046. Both SmolLM2 F16 and Qwen3.5 Q8_0
matched the oracle on all eight greedy tokens (1,680 and 1,200 hardware
submissions respectively). Both reports matched every field in their
pinned references. To repeat the checks after building both GGML backends,
run `make test-models test-layer test-decode` from this repository.

| SmolLM2 replay | Exact outputs | Tiles | Exact checkpoints | Remaining hardware submissions |
|---|---:|---:|---:|---:|
| Layer 0 | 165,888 | 162 | 20 | 203 |
| Eight-step decode | 5,952,192 | 38,880 | 4,816 | 0 |

Verified SHA-256 of the pinned references:

- `smollm2-layer0.json`: `a187f4b542acea0c6a9b9115827867101fd577509edec3e413702cf2f316450f`
- `smollm2-decode.json`: `2e859794968bd377342562c8d197c6861cafb70ee0acbf537e0763887bd7d787`

The [base M1 report](../silicon/m1-asahi-paired.json) records the two
pinned revisions, host, compiler, matrix hashes and sampled IDs. Both the
linked and dynamic backends passed 7 F16 and 9 Q8_0 cases with 31 device
submissions each. All 19,008 A/B/A outputs matched the captured bits and
the integer oracle. SmolLM2 returned the same eight IDs on CPU and FreeANE
(0 and 1,680 device submissions respectively).

Median tokens/s across three four-thread trials on CPUs 4–7:

| Backend | Prompt processing (512) | Generation (128) |
|---|---:|---:|
| CPU | 99.10 | 45.48 |
| FreeANE | 364.32 | 47.97 |

These measurements cover a single local session. In particular, generation
rates overlapped between backends. Compare the physical macOS report with
`python3 -m silicon.paired_m1 --compare silicon/m1-asahi-paired.json macos/paired.json`.

### Related measurements

[FreeANE run 50457494861](https://github.com/allbilly/freeane/actions/runs/50457494861)
passed the macOS 15 build and llama.cpp jobs at `ca5872efb`. Its hardware
job used `freeane-asahi`. Verify macOS device execution separately.

Prior M1 comparisons to reuse:

- [mlx-ane-sd](https://github.com/allbilly/mlx-ane-sd/blob/0d6fba6/artifacts/m1-full-ane/README.md)
  records macOS MIL and Asahi export checks against goldens. Keep executable
  provenance separate: macOS rejected direct loading of the exports.
- [Whisper](https://github.com/allbilly/ane/blob/ec00e48/whisper/docs/benchmark-asahi.md)
  used byte-identical weights but offloaded different operations. Record
  which layers ran on each device before comparing latency.
- [Qwen3.5](https://github.com/allbilly/ane/blob/ec00e48/qwen35/macos-full-model.md)
  reports different trace hashes. Verify input bytes before claiming parity.
- [MIL compiler verification](https://github.com/allbilly/mil-hwx-compiler/blob/87e8db1/docs/VERIFICATION.md)
  compares H13 descriptors across hosts. P1 still requires measured outputs
  and placement evidence for the native reduction.

## Asahi hardware

Live tests on base M1 (T8103) require an ANE driver. Simulation and hosted
CI need no kernel modules. If `ane` already provides `/dev/accel/accel0`,
skip installation and verify device access.

For a fresh setup, install the [driver prerequisites](https://github.com/allbilly/ane_driver#build-and-install),
including development files matching `uname -r`. Run each step only after
the previous one succeeds:

```sh
git clone https://github.com/allbilly/ane_driver.git ~/ane_driver
make -C ~/ane_driver check-kernel
make -C ~/ane_driver -j"$(nproc)"
sudo make -C ~/ane_driver install
sudo modprobe ane
ls -l /dev/accel/accel0
```

This builds and installs `ane.ko` and the runtime overlay `ane_dt.ko`.
`make install` persists both modules in `/lib/modules/<release>/extra/ane/`,
installs the udev rule and updates module dependencies. `modprobe ane`
loads the installed driver for the current boot. `insmod /path/to/ane.ko`
loads a specific file directly. Neither command replaces the installed
files or configures automatic startup. Rebuild for each kernel release.
If the kernel check fails, obtain the matching build tree before continuing.
Verify that your normal user has read/write access to the device, then run
the following from `Apple-Neural-Engine`:

```sh
make test-hw
bash silicon/build_ggml.sh ../freeane ../llama.cpp HW ../llama.cpp/build-ane
make test-models
python3 silicon/profile_runtime.py ../freeane build/profile.so
flock ~/ane.lock python3 silicon/calibrate_linear.py build/profile.so > build/calibration.json
python3 silicon/schedule.py 33 768 768 --calibration build/calibration.json
```

The hardware build needs `apple,t8103` and the `ane` driver at
`/dev/accel/accel0`. The traces use `LD_PRELOAD` with dynamically linked
`llama-simple`. `test-models` expects SmolLM2-135M-Instruct-F16 under
`~/.cache/freeane/models` and Qwen3.5-0.8B-Q8_0 under `~/.cache/ane-models`.
The script checks eight token IDs, generated bytes and positive equal
submission counts on HW and ORACLE. The first prepared projection from
each HW run is replayed through both simulators. Model weights and
activations stay in a temporary private directory.

### Internal timing evidence and experiment design

`python3 -m silicon.timing_audit` reads sysfs and the archived timing CSV,
then emits proposed shapes and required measurements. It opens no accelerator.
On the baseline `7.1.13+` module (`1c5abd6718070306f325c2c1d5908556eb0d2334`)
the profiling parameters were absent. Linux perf listed the two Apple CPU
PMUs and breakpoint, kprobe, software, tracepoint and uprobe sources.
No ANE PMU was listed. Tracefs `available_events` was permission-denied;
the set of kernel tracepoints remains unknown.

The [ANE guide's telemetry catalog](https://github.com/sbryngelson/ane-guide/blob/5af1ce4710ba550059ac65e5bdaa1479717942d5/part-8-system-internals/33-telemetry.md#counter-block-geometry)
identifies 24 per-descriptor counter names, including `kANE_DMA_READ_BYTES`,
`kANE_L2_READ_STALL_CYCLES` and `kANE_L2PE_INPUT_STALL_CYCLES`. It reports
that the counter values could not be read. These names are leads for
instrumentation; they establish neither availability on T8103 Linux nor
the cause of the measured slowdown.

The standalone profiling source (`~/ane_driver/ane_tm.c` at `167f90a`)
uses host `ktime_get_ns()` around enqueue, push, idle polling, IRQ drain and
release. `tasks` copies the requested descriptor count. Both IRQ queues
are drained after polling; `TM_IRQ_TMST` is read and discarded.
`~/omarchy-ane` at `3da7be74`, `ane/src/ane_tm.c`, retains the last
raw tick only, with unknown units. Neither interface provides a calibrated
per-task timeline. No module swap or register access was performed.

The [linear CSV](../silicon/m1_driver_timing.csv) has 1,000 successful
four-task submissions. Drained `(irq0,irq1)` counts were `(3,5)` 996 times,
`(2,4)` twice and `(3,4)` twice. Both last-submission records in
[`pr3905-asahi-tiny-profiled-20261008.json`](https://github.com/allbilly/ane/blob/388a6e689c13ac64e3b7ce9c60b2bb941270c252/whisper/results/pr3905-asahi-tiny-profiled-20261008.json)
also report `(3,5)` for **1,779 tasks**. These counts cannot identify task
boundaries. That receipt explicitly lacks ANE clock and execution duration.

#### Proposed matched experiments

Use the pinned FreeANE `2fb6952` four-task linear path, M=32, one prepared
submission per observation. Shapes below are `(N,K)`. Figures are logical
FP16 surface sizes, excluding constants, scratch and repeated transfers.
Verify actual descriptors, runtime revision, exact outputs and device
placement before collecting data. Use the same bounded input pattern,
alternate forward/reverse order, retain per-submit IDs and control clock,
temperature and other clients. Reject dropped events or ambiguous clock
wraps. Do not start these experiments until their required evidence exists.

| Question | Matched controls | Required observation and decision |
|---|---|---|
| DMA overlap | `(3072,2048)`, `(1536,4096)`, `(4096,1536)` all use 12 MiB weights and 201,326,592 MACs. Input plus output changes from 320 to 352 KiB; the last two reverse direction mix. | Collect transfer byte counts and synchronized DMA/compute busy intervals for the same submission. `busy_overlap` unions each engine's half-open intervals before intersection. Simultaneous ticks above clock uncertainty establish overlap. Zero only supports serialization over completely observed intervals. |
| SRAM banking | `(2048,2048)`, `(2016,2080)`, `(2080,2016)` keep input plus output at 256 KiB. The perturbed pair has identical work, 1/4096 below baseline. | Establish internal pitches and bank mapping independently. Compare conflict cycles per access at matched transfer volume and scheduling. Require the predicted conflict change to repeat on another pitch pair. External row alignment or a latency difference alone is inconclusive. |
| Tile stalls | `(4064,1536)`, `(4096,1536)`, `(4128,1536)` have equal work increments. 4096 is a candidate boundary only. | First verify an actual tile transition. Capture ready, start and finish per tile and dependency or stall reasons. Compare ready-to-start gaps with the adjacent increments, separating DMA waits and compute occupancy. Recenter on a verified boundary if the schedule does not change. |

The interval helper is tested with synthetic ticks only. Existing timing
data supports none of these internal attributions. Keep T6 open until
independent telemetry is available; avoid repeating the 64 MiB sweep.

### Driver submission and completion timing

`make driver-timing` requires a profiling-enabled Asahi module. The
[driver source](https://github.com/allbilly/ane/blob/ec00e48bb3312b5df4a63dfd2fa48a9a42334ac2/kmod/ane_tm.c)
uses `ktime_get_ns()` inside `ane_tm_enqueue` and `ane_tm_execute`.
The submit ioctl is synchronous. The ABI returns no timestamps. When
`/sys/module/ane/parameters/profile_submit` is `Y`, the module exposes
the most recent measurement in `profile_last`. The benchmark never
changes module parameters or reloads a driver.

The probe holds `~/ane.lock` and reads the global snapshot immediately
after **each** successful ioctl, before conversion or the next batch.
Use an exclusive device: the driver has no request ID and another process
ignoring the lock can overwrite the snapshot. The probe requires four
tasks, a successful status, completion events and driver stages fitting
inside the timed host interval. A separate diagnostic run keeps sysfs
read overhead out of the scheduling fit.

`build/driver-timing.json` contains individual samples and per-submission
P50/P95/P99 in ns for each shape. `submission_ns` adds queue register
setup (`enqueue_ns`) and dispatch (`push_ns`). `wait_ns` spans push to
observed idle, including polling and scheduling. `cleanup_ns` adds IRQ
drain and queue release. `unaccounted_ns` includes buffer lookup, locks,
profiling overhead and other ioctl work. None are device cycle counts.
One warmup per shape is excluded. The 33-row case records both batches.

For combined timing on a driver without profiling, run `make build/profile.so`
then `python3 -m silicon.driver_timing build/profile.so`. With profiling
disabled or absent the diagnostic emits only `blocking_ns`; strict mode
fails. On this host the loaded `7.1.13+` module (build ID
`1c5abd6718070306f325c2c1d5908556eb0d2334`) lacked the profile parameters.

#### Base M1 profiling results

On 2026-12-19 the temporary module below passed `make test-hw` with
FreeANE `2fb695284a5e3935ee5d0cda830c4332d1551bc6`: 7,488 exact scaled
outputs twice and 3,072 exact raw FP16 outputs. Kernel logs showed no new
warnings or faults. With `profile_submit=1` and `poll_sleep_us=1`, two
runs recorded [1,000 successful submissions](../silicon/m1_driver_timing.csv).
Each run used 100 calls per shape, excluding warmup. The instrumented
library SHA-256 was `4678b9339deaa5073647cc71bf4fa370336392a19d4df914b68e0a377da64662`.

Per-submission wall times in µs, first run / repeat. Stage columns are
independent medians. M=33 requires two submissions per call.

| M×N×K | Blocking P50 | P95 | P99 | Enqueue | Push | Wait | IRQ drain | Release |
|---|---|---|---|---|---|---|---|---|
| 1×192×192 | 54.94 / 53.08 | 159.33 / 63.03 | 1153.23 / 1488.32 | 6.77 / 6.71 | 0.71 / 0.71 | 34.31 / 33.37 | 8.96 / 8.90 | 0.04 / 0.04 |
| 32×768×768 | 51.66 / 51.60 | 54.93 / 56.92 | 58.73 / 60.35 | 6.67 / 6.67 | 0.67 / 0.67 | 33.67 / 33.71 | 8.75 / 8.75 | 0.04 / 0.04 |
| 33×768×768 | 52.67 / 51.96 | 60.25 / 56.55 | 66.80 / 59.55 | 7.00 / 6.67 | 0.67 / 0.67 | 33.92 / 33.94 | 9.29 / 8.75 | 0.04 / 0.00 |
| 32×1536×768 | 82.37 / 80.06 | 91.76 / 84.79 | 97.18 / 92.78 | 7.17 / 6.63 | 0.71 / 0.67 | 62.62 / 62.08 | 9.92 / 8.71 | 0.00 / 0.00 |

All six small-shape samples exceeding 200 µs spent most of that interval
waiting for observed idle. These timestamps cannot separate scheduling
delays from device execution or identify internal DMA and SRAM stalls.
A separate 240-case warm-call fit on the profiling module gave 1.17%
median, 4.93% P95 and 8.35% maximum relative error on 100 held-out cases.

After unloading the temporary module and running `modprobe ane`, the
installed `7.1.13+` build ID returned to `1c5abd6718070306f325c2c1d5908556eb0d2334`.
`ane_dt` remained loaded. The same pinned `make test-hw` passed again
(7,488 scaled outputs twice, boundary checks and 3,072 raw outputs).
The kernel journal showed no new warnings or faults after rollback.

#### Profiling module preflight

The October 7 module is preserved at `~/ane_driver/previous-7.1.13+/ane.ko`
after extracting `~/ane/kmod` into `~/ane_driver`. Its build ID was
`126b615316a0a85be5e7f94dd1b6052bec0f03b1` and SHA-256
`ea582d707f6dc353fab8caa17e9469e2b02322d4dc3dc41768797952c5105dfb`.
The module file and `ane_tm.c` hashes matched the
[Whisper report](https://github.com/allbilly/ane/blob/ec00e48bb3312b5df4a63dfd2fa48a9a42334ac2/whisper/results/pr3905-asahi-tiny-profiled-20261008.json).
The local driver sources matched that revision. The report records the
file hash; verify the loaded build ID separately for every timing run.

The host ran `7.1.13+`, but `/lib/modules/7.1.13+/build` pointed to
`~/linux` prepared for `7.3.8+`. Check `uname -r`, the build tree's
`include/config/kernel.release` and module `vermagic` before rebuilding.
The two kernels used different `task_struct` stack-canary offsets (2424
versus 2176 bytes). Do not overwrite the October binary using that tree.
`make -C ~/ane_driver check-kernel` rejects this mismatch. The separate
`KVER=7.3.4-401.asahi.fc44.aarch64+16k` build produced both modules for
Fedora development headers only. The 10 smoke cases, 7,488 scaled outputs
and 3,072 raw FP16 outputs passed on the existing loaded `7.1.13+` driver.

An isolated reconstruction using Linux `ce9f2eba72c0` and the saved
`7.1.13+` configuration matched the executable instruction bytes, but
lacked the original `Module.symvers` and differed in paths, relocations
and full file hash. Keep the comparison builds offline. Matching hashes
establish file identity; the [ANEC gate](#driver-compatibility-gate)
still applies to experimental commands.

### SmolLM2 layer replay

On the local M1 host, provision `pyyaml` and `tqdm` in the Python
environment for llama.cpp's `gguf-py` reader, build the shared HW backend
as above, then run `make test-layer`. This captures the 32-token prefill
for one greedy sample. For layer 0 it requires exactly one successful HW
call per GGUF matrix: attention Q/K/V and output, FFN gate/up/down.
The observer matches FP16 weights by dimensions and full byte comparison.
It rejects ambiguous matches. The host recomputes the sequential FP32
weight bound and uses FreeANE's `scale_row` before splitting each matrix
into at most 32 rows and 32 columns, preserving the full reduction axis.

`build/layer-report.json` records checkout revisions, executable and
source hashes, model and token hashes, each packed tile hash, cycles,
and M1 versus reconstructed FP32 output hashes. The checked-in hash-only
reference `silicon/smollm2-layer0.json` comes from runtime `2fb695284a5e3935ee5d0cda830c4332d1551bc6`
and llama.cpp `7c36cef952d9fbb9c6041d88e5c613237d904ddc`. The fixture
compares data across builds, so a code revision can change without
invalidating an otherwise identical replay. The results cover 162 tiles,
165,888 exact outputs and 35,390,412 simulated execution cycles.

`make test-layer` enables `--connected`. A GGML evaluation callback
captures named contiguous FP32 tensors on the M1 reference run and a
second run of the same graph. During the second pass a private socket
routes the seven selected matrix calls to Verilator. Each call checks
its live input against the reference and returns reconstructed RTL values
to llama.cpp. The CPU performs normalization, RoPE, attention, residual
adds and SwiGLU. The check compares the ordered checkpoint names, ops,
shapes and every FP32 bit, including signed zero. The 20 checkpoints
cover 399,360 words including reshapes and the 18,432-word `l_out-0`.
The other layers still use the M1: submissions drop from 210 to 203.
Prompt and sampled token hashes must agree between passes. The report
records both checkpoint digests under `connected`. Omitting `--connected`
from the Python command replays projections independently.

To select a different layer use `PYTHONPATH=../llama.cpp/gguf-py python3
-m silicon.replay_layer --layer 1`. By default no model tensors persist.
`--image PATH` explicitly creates a private, mode-0600 bulk image usable
by `silicon.bulk_axi`. Keep that image and any generated AXI transactions
off public runners and out of source control.

### Connected SmolLM2 prefill

`make test-prefill JOBS=4` captures a 32-token prefill and one greedy
sample, then reruns the graph with every supported projection served
by Verilator. The workers handle independent output tiles of the current
projection. Each GGML call waits for the reassembled FP32 result before
dependent CPU operations can run. The image and hash order are independent
of the worker count. The test still needs the Asahi hardware backend for
plan preparation and reference capture.

The reference must report 210 device submissions (seven per block) and
the replay must explicitly report zero. Each of the 30 blocks contributes
20 named contiguous FP32 checkpoints. Block 29 selects the last prompt
position before the feed-forward projections. The CPU performs the final
normalization and the 49,152-column tied vocabulary projection, which
exceeds FreeANE's column limit. These two additional checkpoints bring
the total to 602. The check compares **all** logit bits, requires finite
logits, verifies that the argmax equals the sampled ID, and compares
prompt and sampled-token hashes between runs. This covers one prefill
and its first token. It does not exercise a subsequent KV-cache decode.

`silicon/smollm2-prefill.json` pins the base M1 reference for 4,860
tiles, 4,863,552 projection outputs and 11,798,400 checkpoint words,
including all 49,152 logits. The greedy sample was ID 701.
`build/prefill-report.json` contains ordered checkpoint and projection
hashes, submission counts, sampled token, and build provenance.

### Greedy decoding with the KV cache

`make test-decode JOBS=4` performs the prefill and seven single-token
decode steps. Each pass uses one continuous llama.cpp context. The
reference and replay build their own KV caches from the same prompt,
then feed back their own greedy samples. The reference outputs are
used for comparison. The live replay inputs must match before each
matrix operation, and only the reconstructed RTL outputs are returned
to llama.cpp. The CPU runs the intervening graph and maintains the cache.

The observer reads the FreeANE submission counter at each sample. The
M1 count must increase by 210 each time, and RTL replay must stay at zero.
For every step the check covers all 30 `kqv_out` tensors, all 49,152
logits, and the sampled ID against both the M1 ID and the logit argmax.
This checks the effect of the cache on attention, without inspecting
backend-specific cache storage or padding.

`build/decode-report.json` records the complete token sequence and its
SHA-256 (little-endian signed 32-bit IDs), both cumulative counter traces,
and per-projection hashes keyed by `step:weight`. The protected workflow
uploads only the JSON reports. Keep the model, optional private images and
temporary tensors private.

The [eight-step M1 reference](../silicon/smollm2-decode.json) records
IDs `701, 288, 1012, 30, 198, 198, 504, 808`. The two successive `198`
samples have distinct attention and logit hashes. The connected replay
matched 5,952,192 projection outputs over 38,880 tiles, and 14,767,296
FP32 words across 4,816 graph checkpoints, including reshapes. M1
submissions reached 1,680; replay stayed at zero for all eight samples.

To check a saved report against the pinned data without an accelerator:

```sh
python3 -m silicon.replay_layer --check-report build/decode-report.json \
  --reference silicon/smollm2-decode.json
```

To make new captures without replacing the references:

```sh
flock ~/ane.lock python3 silicon/verify_asahi.py build/hw.so --capture build/linear.npz
flock ~/ane.lock python3 silicon/raw_linear.py build/hw.so --capture build/raw.npz
flock ~/ane.lock python3 silicon/capture_activations.py build/act.npz --examples ../ane/examples
```

Only use the physical library for capture. The activation capture checks
the SHA256 of the two command generators from `allbilly/ane` commit
`ec00e48bb3312b5df4a63dfd2fa48a9a42334ac2`. It reuses the examples' descriptors
and verifies every output with two different destination fill patterns.
The comparison method follows [PR #1](https://github.com/123-code/Apple-Neural-Engine/pull/1);
the Linux path uses the local C ABI instead of aneforge.

### Local validation on `apple,t8103`

The unfiltered `test-backend-ops test -b FreeANE -o MUL_MAT` run passed
16/16 cases with 31 submissions in each of HW, ORACLE and RTL. The bounded
CI run selects two of these cases. `check_ggml.sh` requires positive
submissions, verifies the selected simulator's runtime notice and checks
that `ADD` is declined. `check_models.py` compares HW and ORACLE and
replays a real projection on RTL; full generation was not run in Verilator.

| Model | Greedy token IDs | Submissions | Projection shape (M,N,K) | Exact values |
|---|---|---:|---|---:|
| SmolLM2-135M F16 | 701 288 1012 30 198 198 504 808 | 1680 | 32,576,576 | 18,432 |
| Qwen3.5-0.8B Q8_0 | 1208 310 1301 13 561 26257 314 279 | 1200 | 32,6144,1024 | 196,608 |

| File | Contents |
|---|---|
| `silicon/m1_h13.npz` | 7,488 host outputs, FP16 weights, FP32 inputs and rescaled outputs |
| `silicon/m1_raw.npz` | 3,072 FP16 outputs before filtering or rescaling, including infinities |
| `silicon/m1_activations.npz` | ReLU and sigmoid command outputs for all 65,536 half patterns each |

## Model boundaries

`rtl/freeane/linear_engine.sv` issues four products per channel per cycle,
two channels in parallel. The host models input and output buffers and
transposed weights. Zero padding below pitch 768 is materialized. The RTL
skips unused output columns and unused batch rows. A submission uses at
most 32 rows. The simulation checks a specific 2,304-byte four-task template,
including dimensions, stride patches and byte counts. It does not execute
arbitrary firmware. Calibration measures preparation, the first call on
each of ten fresh plans and ten subsequent calls per plan. Cold means a
fresh plan on an open device. The optional profile build times input packing,
the blocking submit ioctl through completion, and output copy/conversion.
For separate kernel stages see [driver timing](#driver-submission-and-completion-timing).
Use `build/hw.so`
instead for uninstrumented totals. The fit estimates host-visible time;
internal DMA overlap, SRAM capacity, banking and device scheduling have
not been measured. `schedule.py` models a hypothetical double-buffered
weight/output SRAM with a serial bidirectional DMA port, 1 MiB capacity
and 32 bytes/cycle by default. Its cycle count includes padded output
columns; it is a separate design estimate. On this shared Asahi host,
the original fit overpredicted short calls and missed the P95 target.
The revised model fits squared relative errors, so long calls no longer
dominate. It accounts separately for copying padded FP16 output rows and
converting logical columns. The coefficients are empirical and can vary
with host load.

`silicon/m1_latency.csv` contains warm medians from the profiled base M1
runtime `2fb695284a5e3935ee5d0cda830c4332d1551bc6` in microseconds.
Training used 140 cases. Ten N,K pairs were excluded for all row counts
and patterns: 100 validation cases with 2.46% median, 3.69% P95 and
4.13% worst relative error. Five pairs were new after model selection;
those 50 cases had 3.84% worst error. Reproduce the fit with
`python -m pytest -qs oracle/test_schedule.py`. The test checks the saved
measurements; fresh runs report `meets_targets` in the calibration JSON.
These figures describe warm-call latency, not cycle accuracy.

#### Large weight buffers on base M1

[FreeANE `1f6a92b`](https://github.com/allbilly/freeane/commit/1f6a92b)
caps each padded FP16 weight tile at 64 MiB. At K=4096 this limits N
to 8192 columns per tile. Record actual tile sizes and submission counts:
a logical 72 MiB projection on the capped runtime no longer tests a
single 72 MiB buffer. This mitigation is separate from splitting K to
avoid numerical overflow.

An independent check of [FreeANE's weight-buffer measurements](https://github.com/allbilly/freeane/blob/e7c442eb69bdcde29879351ac820e61cc5bbd1a9/docs/performance.md#sram-capacity-bank-conflicts-strides-and-engine-utilization)
used runtime `2fb6952` on Linux `7.1.13+`, CPUs 4–7. Each projection has
32 rows, dense ±1 weights and 31 active unit inputs per row. This keeps
the scaling bound identical across tiles and permits exact integer sums.
One prepared call and two half-width calls alternated order over 32
timed pairs per shape after four warmups. Every call was checked against
the independent sums, including 276,824,064 timed output words over
1,344 submissions. Times exclude preparation, joining tiles and validation.

Median whole time divided by median split time (above 1 favors splitting):

| K | Weight MiB | [Forward](../silicon/m1_weight_split_1.json) | [Reverse](../silicon/m1_weight_split_2.json) |
|---:|---:|---:|---:|
| 4096 | 60 | 0.93 | 0.93 |
| 4096 | 64 | 0.94 | 0.95 |
| 4096 | 68 | 1.24 | 1.23 |
| 4096 | 72 | 1.55 | 1.52 |
| 3072 | 60 | 0.95 | 0.95 |
| 3072 | 66 | 1.06 | 1.06 |
| 3072 | 72 | 1.41 | 1.35 |

Run `python3 -m silicon.weight_split silicon/m1_weight_split_1.json` offline.
For fresh data after a pinned `make test-hw`, use
`taskset -c 4-7 python3 -m silicon.weight_split build/split.json --capture build/hw.so`
and repeat with a new filename and `--reverse`. At K=4096 and 72 MiB,
the fit predicted 4.65 ms for one call versus 7.69 and 7.99 ms measured.
`schedule.py --calibration` flags buffers above 64 MiB and estimates two
aligned calls separately. Changing tile boundaries can change scaling for
general weights. These wall times cannot isolate banking, DMA or tile stalls.

A matched control isolates the tile cap from runtime revisions. The new
tiled runtime `e7c442e` was prepared twice from identical sources: the
capped build enforces `tile_n <= 8192` at K=4096; the control changes only
`tile_n` back to `max_n`. Both received 32 alternated repeats after four
warmups at M=32 with the same exact-integer ±1 fixture and independent
output checks. [Matched archive](../silicon/m1_tm_cliff_matched.json) and
[historical archive](../silicon/m1_tm_cliff_historical.json) record every
plan, submission stage and output hash. Both validate with
`python3 -m silicon.cliff_compare ARCHIVE`:

| N (K=4096) | Weight MiB | Capped tiles | Capped wait / total µs | Matched uncapped wait / total µs | Matched ratio |
|---:|---:|---|---:|---:|---:|
| 8192 | 64 | [8192] | 1579.50 / 2107.18 | 1581.27 / 2062.04 | 1.022 |
| 8704 | 68 | [8192, 512] | 1700.73 / 2482.72 | 2779.86 / 3371.57 | 0.736 |
| 9216 | 72 | [8192, 1024] | 1799.60 / 2577.45 | 4141.74 / 4814.36 | 0.535 |

At 64 MiB both builds use one submission and perform similarly. Above the
cap, the capped build splits into two submissions; the matched uncapped
control remains one submission and slows further. The per-tile capped
wait medians are `(1580.50 + 120.14)` and `(1581.54 + 217.16)` µs across the
two submissions, so the second, smaller tile's wait is much smaller than
the first tile's. The earlier comparison against old runtime `2fb6952`
had totals 2110.43/2462.74/2752.80 µs capped versus
4332.99/5729.20/7284.96 µs uncapped (ratio 0.487/0.430/0.378). At
64 MiB the old-runtime uncapped total was 4332.99 µs with summed wait
1578.73 µs, versus the new-runtime uncapped control total 2062.04 µs
with summed wait 1581.27 µs: about 2.27 ms of extra time outside submission
wait confounded the old-versus-new comparison. The matched pair removes
that runtime change and localizes the cliff to the tile split. These are
host wall times and driver stages only; no DMA, compute or stall counter
was measured.

`FREEANE_LINEAR` selects the measured overflow rules. A finite prefix may
reach −2³¹ grid units and recover. A product at either ±2³¹ is already
infinite; opposite infinite products give sticky zero. The default M2
profile remains unchanged. The paper-derived `rtl/m1` path is experimental.

On the separate `freeane-sum-rows` branch (`78fa3c144`), the option
`FREEANE_SUM_ROWS=ON` enables a costly experimental GGML lowering for
contiguous F32 matrices of width 1..4095 and height 1..512. Four base-64
digits per element share a row exponent. Each hardware output sums up to
32 digits; the host combines the partials in double precision. Small terms
below the shared 24-bit grid may be lost. This is disabled by default.
The integration script enables and tests it when present. The main
`freeane` branch (`7c36cef95`) keeps the matmul-only contract. Use
`freeane` runtime revision `2fb6952` or a compatible successor. Native `reduce_sum`
requires a separate, verified h13 descriptor.

### GGML scheduler fallback and physical SUM_ROWS comparison

`make test-ggml-fallback` links the pinned `7c36cef95` GGML libraries
from `build/pinned-ggml-rtl` and headers from `build/paired-asahi/llama.cpp`.
Use `bash silicon/build_ggml.sh build/paired-asahi/freeane build/paired-asahi/llama.cpp RTL build/pinned-ggml-rtl`
to prepare the libraries with FreeANE `2fb6952`. The test assigns one
identity matrix product to RTL and lets the scheduler place SUM_ROWS,
NORM, RMS_NORM and ADD. All four ran on CPU at width 256 and on strided
views of widths 193 and 31. All 4,329 results matched CPU-only graphs.
The initial identity fixture `(i%17-8)/8` failed in FreeANE matmul at
unit peak. Its pinned scaling rule maps the peak to 32768. The passing
fixture uses `(i%15-7)/8` to avoid this boundary. The earlier failure
remains a limitation of the pinned path.

[Physical comparison](../silicon/m1_sum_comparison.json): use the
`78fa3c144` SUM_ROWS checkout as `LLAMA`, pinned `2fb6952` runtime in
`build/paired-asahi/freeane`, and the original `92f1005` module.

```sh
make build-sum-bench
.venv/bin/python -m silicon.bench_sum "$H13_ARTIFACT_ROOT" build/bench-sum build/new-sum.json
```

The archived `B_sum_ax3_1x2x2x1024` input has four rows, including
opposite cancellation cases. CPU and projection returned `[5119,-5119,3,-7]`;
native FP16 returned `[5116,-5116,3,-7]`, exactly matching its earlier
hardware receipt. This difference rules out transparent FP32 substitution.

Warm medians from 20 executions per path, dropping four warmups, were
7.58 µs for one-thread CPU graph compute, 769.27 µs for projection graph
compute including its conversion and weight preparation, and 24.54 µs
for the prepared native ioctl alone. Native Python instrumentation also
measured FP32 conversion to FP16 (2.04 µs), packing (7.12 µs), upload
(0.56 µs) and full mapped output-bank readback (68.37 µs). Packing and
upload occur once per pair of fills. The readback copies the entire bank
for integrity checks. These sequential samples have different timing
boundaries and exclude setup; they do not estimate end-to-end speedup.
Keep native offload disabled. This experiment does not time normalization.

### Native reduction reference protocol

`silicon.reduction` takes one logical FP16 tensor per case. It reduces
along each of the three axes in turn, keeping two other dimensions of
size two. The four output positions test the vector, its sign mirror,
a `+3` impulse at the start and a `-7` impulse at the end. The 80 vectors
include issue #2, cancellation magnitudes and orders, rounding ties and
neighbors, subnormals, overflow and recovery, and lengths and offsets
around powers of two from 4 to 1,024. Every case runs with destination
bytes initialized separately to `0x55` and `0xaa`.

```sh
mkdir -p build
python3 -m silicon.reduction simulate --model paper-mac build/reduce-paper.json
python3 -m silicon.reduction simulate --model wide-sum build/reduce-wide.json
python3 -m silicon.reduction compare build/reduce-paper.json --expect paper-mac --report build/reduce-comparison.json
```

The files are created exclusively to preserve earlier evidence. Offline
fixtures declare `source.kind=simulation`. `paper-mac` calls
`oracle.ane_numerics.ane_dot_product` with ones; `wide-sum` accumulates
these finite inputs in FP64 and rounds once to FP16. For issue #2 their
predictions are `5116/4/4` and `5120/16/16`. These are hypotheses.
The native results for these issue cases remain unknown.

#### Width-64 hypothesis selection

`python3 -m silicon.reduction_hypotheses >build/sum64-hypotheses.json`
generates offline predictions, raw little-endian inputs and SHA-256 hashes.
After the gated two-row probe, three additional rows would separate all
36 pairs of these nine hypotheses if one predicts the hardware exactly.
There is no device access in this selector.

| FP16 output bits | seed64-102 | cancel-first-4090 | seed64-16 |
|---|---|---|---|
| Paper MAC | 3c00 | 4c00 | 0000 |
| FP64 wide | bc00 | 4c00 | 8400 |
| Raw M1 linear with ones | 0000 | 4c00 | 8400 |
| Serial FP16 | c700 | 4200 | 0000 |
| Serial FP32 | bc00 | 4c00 | 0000 |
| Adjacent FP16 pairs | c500 | 5000 | 0000 |
| Contiguous groups of eight | c500 | 4a00 | 0000 |
| Eight interleaved lanes | c680 | 4cc0 | 0000 |
| Two rounded sum32 halves | c000 | 4c00 | 0000 |

Groups and lanes use serial FP16 both within and across partials. The
last hypothesis applies the axis-2 oracle twice and adds the two FP16
outputs in FP16. Its extension to axis 3 is speculative.

Greedy selection maximizes newly separated pairs over 179 candidates
(short existing vectors right-padded to 64 and 128 seed-64 rows).
The 48-element cancellation case here is padded. The separately seeded
32-row validation set was excluded from selection and distinguishes
35 pairs. Only serial FP32 and FP64 agree throughout. A supplemental
row designed after that check places `8192, 2^-12, -8192` at zero-based
indices 1, 32 and 63; serial FP32 predicts zero and FP64 predicts `0c00`.
Keep it separate from the held-out results. Freeze predictions before
physical comparison and retain any words outside the candidate set.

#### Hosted H13 compiler comparison

The workflow also requests 273 additional Apple graphs via
[`h13_batch.py`](../silicon/h13_batch.py): 141 reduction geometries for
429 cases, eight standalone activation graphs and 124 normalization
requests. These are compile requests; inspect each report for rejection,
task boundaries and actual outputs. Staged graphs can change rounding.

For successful Apple decodes, extract the artifact and locate the case's
`bundles/<case>/` beside its report (reference, `candidates/` or `batch/`).
Review `apple.manifest_sha256` against the trusted workflow run, then use:

```sh
python3 -m silicon.h13_bundle "$report_dir/bundles/$case" "$reviewed_sha256"
```

The offline verifier checks the manifest, exact file inventory, MIL,
Apple weight serialization, HWX hashes, subtype and associated decode
records. Image names map to indexed files in `sources` order. Integrity
checks cannot establish execution, driver compatibility or DMA safety.

[macOS 26 run 50528843464](https://github.com/allbilly/Apple-Neural-Engine/actions/runs/50528843464)
at `eb2c42e` decoded all 318 requests. Artifact `17326715055` ZIP SHA-256:
`2e23625e240eefbf9f45172c22b88d53947531940c8d0b100c497be82c9c18d1`.
After checking the ZIP against GitHub's digest and extracting it:

```sh
python3 -m silicon.h13_loader "$extracted" --inventory > loader-review.json
```

The pinned `~/ane/gpt2/hwx.py` parser followed and relocated all 318
command chains offline. All 54 local GPT-2 controls passed the structural
checks with their status plists. The hosted bundles lacked those plists;
the exporter now retains them when emitted. Of 318 images, 286 have
noncompact surfaces, including 31 with five outputs. The training loader
expects compact FP16 and one output. No image is qualified by this audit.
The width-64 sum has `x` on BAR 4, `y` on BAR 5, a 504-byte descriptor
and a 64-byte output stride. Keep the opposite Linux ANEC bindings separate.
`D_inverse_c64` and `D_inverse_c512` both use a 628-byte task with register
`0x8800 = 0`; neither directly tests GPT-2's `0x1000` reduction epilogue.

[Run 50529672788](https://github.com/allbilly/Apple-Neural-Engine/actions/runs/50529672788)
at `9e67bce` (ZIP SHA-256 `1d18e48642d0b918956fecb2e8c4c6bfb9cf268a647e11f2ff852e40447c5bed`)
again had zero status plists. All 318 `__TEXT` segments and parsed loader
structures matched the previous run, although every full HWX hash changed.
Keep per-run hashes. The updated bridge records serializable callback
fields separately. The auditor checks for `ErrorList` and `NetworkStatusList`
before attempting to inspect port metadata from this source.

#### Offline H13 surface validation

After verifying the artifact digest, run:

```sh
python3 -m silicon.h13_loader "$extracted" --inventory --roundtrip > layout-review.json
```

[`h13_surfaces.py`](../silicon/h13_surfaces.py) reads the entry name,
port label and duplicate symbol from each kind-3 tensor command. It checks
the decoded FP16 shape against the MIL declaration, resolves the symbol's
address and section to a unique BAR, and checks the allocation bounds and
non-overlap of visible ports. For these graphs a row occupies
`ceil(width * 2 / 64) * 64` bytes. Plane and batch strides use that pitch.
The simulator checks raw logical bytes and untouched padding for each fill.

Runs `50528843464` and `50529672788` gave identical layouts: 318 images,
760 ports (318 inputs, 442 outputs), 627 padded ports and 1,520 simulated
round trips per run. Every five-output graph (31/31) changed output order
relative to MIL. For `D_layernorm_staged`, input `x` uses BAR 9; the MIL
outputs `centered`, `squared`, `variance`, `epsilon_arg`, `rsqrt` use
BARs 4, 7, 8, 5, 6 respectively. Pair outputs by symbol, never by list
position. These are static bindings. They do not verify actual DMA writes,
completion or compatibility with the single-output training loader.

#### Batch input packing and stage extraction

[Run 50530535184](https://github.com/allbilly/Apple-Neural-Engine/actions/runs/50530535184)
at `78f7a8d` provided all 318 callback plists. Verify artifact `17326957519`
against GitHub's ZIP SHA-256
`d2e2624a3205409dc9e0f853038065513dab7585d6e9718ae0fd97ad1a80ceb9`
before extracting it. All 760 FP16 ports agree with the static shapes,
strides, roles and symbol-based bank assignments. The three runs have
the same layout digest.

```sh
python3 -m silicon.h13_io "$extracted"
```

The [offline batch check](../silicon/h13_io.py) packs 22,625 tiles
including 429 reduction cases, all raw FP16 words for each unary and
identity-matmul geometry, and 32 five-output normalization tiles.
It reads back each packed input through an independent strided view.
Simulated writes use distinct markers for each BAR. Extraction validates
both destination fills, full input buffers, output tails, row padding
and every logical word, then maps stages by symbol into MIL order.
The 4,159,344 output words are **synthetic**. The admission and follow-up
inputs share this offline test only; hardware admission still stops after
four submissions. No simulated data is imported as a hardware receipt.

[H13 offline compiler comparison](../.github/workflows/h13-compiler.yml)
runs on macOS arm64 when the workflow or comparison code changes on `main`,
or on manual dispatch. It uses a [repository-local compiler bridge](../silicon/h13_bridge.mm) and
the pinned `mint_oracles` decoder. Inspect the environment, link log and
three reference reports plus `candidates/` in `h13-compiler-<OS>-<SHA>`
for both `macos-15` and `macos-26`. The `drift` job compares debug payload
hashes before and after replacing temporary roots and lists flag differences.
Either matmul control failing to decode
fails that job; inspect individual activation rejections even on success.
The probe rejects an emitted
subtype other than 4, reports descriptor differences and never loads HWX
on a device. Compare task bytes and individual fields even if container
hashes differ.

[Run 50489990548](https://github.com/allbilly/Apple-Neural-Engine/actions/runs/50489990548)
at `46e9215` passed on arm64 macOS 15.8.3 (24H241), runner image
`20261215.0602.1`, SDK 15.5 and ANECompiler 8.5.5. Apple's width-64 sum,
mean and max all emitted H13 subtype 4. All three task streams were
byte-identical to their references. Programs, surfaces, strides, BAR
bindings and constants matched, with zero register differences. All three
full HWX hashes differed. No hardware execution occurred.
The [report archive](https://github.com/allbilly/Apple-Neural-Engine/actions/runs/50489990548/artifacts/17310258802)
matched GitHub's SHA-256 `f50b59b5e1057261191f7cc8b138f5ffc26b1b34caa1cd7e1958ac71cea606ec`.

On Asahi, `allbilly/mil-hwx-compiler` at `87e8db1` reported
`h13g.legalize.unsupported-graph` for all three reductions. The workflow
records this as missing local coverage and still tests Apple's compiler.
The reconstruction below uses a different compiler revision.

#### H13 stats-descriptor probe

The [stats probe](../silicon/h13_stats_probe.py) compiles
`reduce_probe_sum_ax3_1x1x1x64` once per compiler mode through the
[bridge](../silicon/h13_bridge.mm) and walks the HWX `LC_SEGMENT_64` section
records for `__DEBUG,__debug_info`, the section the runtime's stats-buffer
sizing reads. The modes map to flags named in `h13_bridge.mm`: `debug`
(`CompileANEProgramForDebugging`, `DebugMask=0x7fffffff`), `debug-mask`
(`DebugMask=0xffffffff`), `summary` (`EnableSummaryPerformanceStats`),
`dump-status` (`DumpStatusDictionaryToFile`), `static-analytics`
(`GenerateStaticPerfAnalytics`), `analytics-buffer` (`GenerateAnalyticsBuffer`),
plus `debug-summary` and the `default` control. It writes `stats_probe.json`
(schema v2) and, with `--keep-hwx`, copies every compiled image into the
reports directory. It fails only if the default control compile fails. No HWX
is loaded into a device.

The first run (`67a90bd`, macOS 26.7.3, ANECompiler 9.510.0) exited 0 in both
modes but emitted no `__DEBUG,__debug_info`. Both images were 49,152 bytes
with identical section tables (`__FVMLIB,__const` 128, `__FVMLIB,__data` 64,
`__TEXT,__text` 504, `__TEXT,__const` 16,384), no added or removed sections and
`hwx_size_delta: 0`; only the full-image SHA-256s differed. Those two keys were
in the I/O dictionary rather than the compiler flags dictionary.

`0f6a4a1` moves them. The rerun (macOS 26.7.3, ANECompiler 9.510.0) exited 0
in both modes: default 49,152 bytes, debug 65,536 bytes,
`hwx_size_delta: 16,384`, with `__DEBUG,__debug_info` added as a 2,232-byte
section at offset 16,384 and no other section changed. Both images decode as
one program and one task with zero decode errors. The 16 KiB growth matches
the public report that `CompileANEProgramForDebugging=YES` grows an H13
program by one page. ANECompiler caches compiled programs, so a payload that
is bit-identical across runs should be repeated with a per-trial MIL salt.

The option probe separately recovered `enable-summary-performance-stats` and
`EnableSummaryPerformanceStats` from ANECompiler on both macOS 15 and 26.
Further compiler experiments are tracked in
[todo.md](../todo.md#macos-compiler-experiments-hosted-ci-no-ane); runtime
steps are in [macos-run.md](../macos-run.md). Even the confirmed debug
section satisfies only the compiler prerequisite: a non-zero stats mask, a
mapped stats buffer and a driver path are still required.

The eight-mode matrix ran at `a09bfbf` (macOS 26.7.3, ANECompiler 9.510.0;
artifact verified against GitHub's SHA-256). Only the three debug modes
changed the HWX: `debug`, `debug-mask` and `debug-summary` each added
`__DEBUG,__debug_info` for +16,384 bytes, while `summary`, `dump-status`,
`static-analytics` and `analytics-buffer` alone stayed at 49,152 bytes. The
debug section is 2,232 bytes for `debug` and `debug-mask` and 2,240 for
`debug-summary`. The mode name also changes the embedded output path.
`DebugMask=0xffffffff` changes no payload byte except the embedded `-o` path
string.

The section is a tagged binary stream that embeds text records. The text
records identify `zin_ane_compiler v9.510.0` (`ModuleVersion: 9.510.0`) and,
under `ModuleCompilationFlags`, the command line: `-t h13`, 50 module flags
with their effective values, `-i <model.mil>` and `-o <mode>/model.hwx`. Among
them are `--enable-summary-performance-stats=false` (true in summary mode),
`--enable-context-switch-events=false`, `--dump-parallel-score=false` and
`--max-td-latency=-1`. No flag names a stats mask, PMU counter or
stats-descriptor size. Because the output path is embedded, two runs of the
same request can differ in full-image hash while their section tables match.

#### H13 debug records

At `daa7b50` the [compiler comparison](https://github.com/allbilly/Apple-Neural-Engine/actions/runs/50629929239)
and [option probe](https://github.com/allbilly/Apple-Neural-Engine/actions/runs/50629929257)
both passed. All five artifact ZIPs matched GitHub's SHA-256 digests. The
width-64 sum compiled to one program and one task on each OS. The same MIL
hash was used on both, with temporary directories under `/tmp`.

| macOS | ANECompiler | debug / mask / summary with debug (bytes) | records | `--` flags |
|---|---|---|---:|---:|
| 15.8.3 | 8.5.5 | 1712 / 1720 / 1720 | 15 | 41 |
| 26.7.3 | 9.510.0 | 2096 / 2096 / 2104 | 16 | 50 |

[The parser](../silicon/h13_drift.py) consumes two little-endian u32s per
header: tag and total record length including the header. Every observed
length is a multiple of eight. It consumed all bytes of the 12 debug images
from this run and the three from `a09bfbf`. The driver independently reads
both words, uses the body at +8 and advances by the second word in
`ZinComputeProgramGetIndexOfCompilationUnitFromDebugInfo`.

The tag order in hex (parentheses show raw 64-bit values) is:

```text
0 80d(1) 8 803 801(0) 1 800(1) 9 3 800(3) 4 800(4) 5 802(0) [814(0)] 80f(2)
```

Only macOS 26 has `814(0)`. The `803` body includes a string table and
trailing binary data. Its digest covers the entire body. Outside that record
the bytes are identical across modes on each compiler. The eight-byte
difference at `a09bfbf` therefore cannot be attributed to new counter
descriptors. The summary flag changes `false` to `true`; the output path
also changes. No recognizable counter list appeared. The other numeric tags
are retained without assuming field meanings.

On each runner the identical-path repeat and both separately salted MIL
trials matched the baseline debug hash. All three input hashes differed
between the repeat and salts. Whitespace normalization could still allow
cache hits. The macOS 26 baseline adds 14 flag strings and drops five,
including a change from `--enable-l2-cached-buffer=false` to `true`.

Both `ipsw`-extracted compiler images show `DumpStatusDictionaryToFile`,
`GenerateStaticPerfAnalytics`, `GenerateAnalyticsBuffer`, `SplitKernelSection`,
`EnableContextSwitchEvents` and `PerfTracer1Config`/`PerfTracer2Config`.
The sampled context contains `h13g` as a target, with no options-plist
schema, valid tracer configuration or stats-mask key identified.

The [follow-up run at `e526102`](https://github.com/allbilly/Apple-Neural-Engine/actions/runs/50631917033)
passed on both runners. All three ZIPs matched GitHub's SHA-256 digests;
offline recomputation reproduced `drift.json` and `drift-wide.json` exactly.
The axis-2 sum on `[1,128,16,16]` decoded to three tasks on both versions.
Compared with the one-task sum, debug mode grew from 15 to 19 records
(1,712 → 1,760 bytes) on macOS 15 and from 16 to 22 (2,096 → 2,176 bytes)
on macOS 26. Each task adds `5, 802(index)` and, on macOS 26, `814(0)`.
The observed indices are 0, 1, 2. This supports a task-index interpretation
of `802`; the meaning of `814` remains unknown. Both runners also built the
IOReport sampler and exported the 72 MiB Core ML model without loading it.

#### H13 compiler probe audit

```sh
python3 -m silicon.audit_h13 ~/joshuaswarren_mil-hwx-compiler/research/oracles/h13 > build/h13-audit.json
```

The audit pins the 108 `reduce_probe_*.json` files at compiler checkout
`6f46c6a4d1af617cb190de38f14e444a66f2448f` by hashing their ordered
binary SHA-256 digests. It checks single-input MIL signatures, FP16
bindings and padded strides, resource extents, zero constants, packet
coverage, task chains, BAR selectors and nontrivial mean divisors.
All 138 tasks also round-tripped through `~/ane/gpt2/hwx.py:parse_tasks`
with identical register maps using 504-byte tasks at 512-byte intervals.

| Static classification | Sum | Mean | Max |
|---|---:|---:|---:|
| One task, direct external strides | 15 | 15 | 21 |
| Singleton axis (control only) | 3 | 3 | 3 |
| Other DMA stride order | 9 | 9 | 9 |
| Multiple tasks | 9 | 9 | 3 |

Start further review with `reduce_probe_{sum,mean,max}_ax3_1x1x1x64`.
Each has a single task, active selectors 4 and 5, a 128-byte input
and a 64-byte padded scalar output. Register `0x0880c` holds FP32 1/64
for mean and 1 for sum and max. The max task also differs at `0x04800`
and `0x08800`. No command is approved for submission. The records show
H13 compilation; runtime ANE placement and the actual DMA footprint
remain unverified. No local 49,152-byte file matched any recorded HWX
hash. Verify the original container or byte-identical reconstruction,
resource bindings, bootstrap and DMA bounds before device replay.

#### H13 width-64 reconstruction

Run `bash silicon/build_h13_probe.sh > build/h13-reconstruction.json`
from the repository with `build/` present. The script uses the local
`mil-hwx-compiler` GNUstep installation and `mlx-ane-sd` ICU libraries.
Override `H13_SOURCE`, `GNUSTEP_PREFIX` and `ICU_DIR` for other paths.
Pass `--require-identical` to fail on any restored HWX hash mismatch.
This offline diagnostic never submits a task.

All three 49,152-byte builds passed `test_h13_parity.check_hwx` at
`6f46c6a4d1af617cb190de38f14e444a66f2448f`. The Linux ANEC encoder
sets NID `0x40` and changes header word 8 from `0x25024` to `0x24025`.
The emitted task therefore reads BAR 5 and writes BAR 4; the HWX load
command places input at BAR 4 and output at BAR 5. Using those bindings
unchanged would pair a 128-byte read with a 64-byte output surface.
The input-first bootstrap derived from the oracle changes only NID;
the Asahi parser recovered the same registers. The logical spans are
128 and 2 bytes, padded to 128 and 64. These are descriptor bounds;
actual bus transactions remain unmeasured.

Neither the emitted images nor copies with the exact recorded task
restored matched the Apple SHA-256 values (0/3 each). The upstream
`research/h13-hwx-fields.md` documents replacement compiler metadata
and symbols. Without original bytes the full differences cannot be
localized. Keep these images out of hardware replay.

#### Independent ANEC binding check

The same build script also compiles each MIL probe as standalone ANEC
and builds `silicon/check_anec.c` against `~/omarchy-ane` (override with
`OMARCHY_ANE`, revision `3da7be7410746a8f04b8f7922f12cf1bcda5fc77`).
It uses libane's staged and direct loaders on host memory, with strict
binding checks. The H13 request builder uses synthetic handles, fd -1
and a link-time `ioctl` wrapper. No device is opened.

All three ANEC payloads matched the emitted HWX task, padding and constants.
The standalone ANEC manifest and channel layouts agree with libane's
live selector decoding: **source 5, destination 4**, with source 2 disabled.
This resolves the role assignment for standalone ANEC only. The decoded
DMA spans are 128 bytes in and 64 bytes out (one logical FP16 result).
Each surface has a 16,384-byte allocation. Channel 0 holds 16,896 bytes
in two tiles. Both loaders produced the same 504-byte bootstrap with
NID `0x40`; all six intercepted requests named only channels 0, 4, 5
and the bootstrap handle.

For each operation libane rejected a 16,385-byte source or destination
extent. The checker also detected swapped selectors and a cleared command
NID (libane restores NID in the bootstrap copy). These checks cover host
preparation and decoded bounds. They do not establish actual DMA activity,
placement or numerical behavior. The report retains `hardware_approved=false`.

#### Base M1 hardware receipt comparison

With both package directories exported, run
`python3 -m silicon.receipt_check > build/h13-receipts.json`. This requires
the local `~/ane_driver` headers and `~/omarchy-ane` Git history. Only
`DRM_IOCTL_VERSION` reaches the device. The checker builds the loader from
`9765e6b4e773eaf7a96c8bac09fd37c5f022e79f`, the revision named by
`receipts/2026-12-17-jwm1-m1-pipeline-crossover`. All 32 T8103 logs show
successful exits and full digest parity between execution modes. They
cover add and matvec; parity between modes does not validate a new operation.

The archived and local source headers agree on request offsets, BO init
`0xc0186441`, submit `0xc0986443`, NID `0x40` and 16-byte kernel alignment.
With synthetic handles the historical runtime reproduced the expected
request and bootstrap bytes for both fixtures and all 15 candidates.
The five C512 unary packages share matvec's 628-byte task size and
32 KiB surfaces (input 5, output 4), but use 2 KiB of constants versus
512 KiB. The 504-byte reduction tasks share add's task size and 16 KiB
zero constant section. Add has a second source on 6 and 64 planes;
reductions use a single contiguous input row and a scalar output.
None of the 15 packages matches either fixture digest.

**Local width-64 evidence check (2026-12-20).** Search by the 464
register-packet bytes after the 40-byte header of the validated-format
`build/reduction-packages/sum.anec` (file bytes `[4136:4600]`). Omitting
the header tolerates the known NID and BAR differences. Across 156 HWX
and 61 ANEC files under the local home directory the only match was
that reconstructed package itself. A further 2,150 `.bin`, `.dat` and
`.ane` files between 504 bytes and 64 MiB contained no match. This
screen cannot identify alternative packet encodings or compressed data.

Searching local receipt files for the compiler HWX, both task hashes,
package hash and `freeane-sum64-v1` / `freeane-placement-v1` schemas
found no independent T8103 completion trace. The sum entry in
`build/h13-receipts.json` is a synthetic request comparison. Reopen
qualification when a new executable with reviewed execution evidence
or an independent [capture](../silicon/import_sum64.py) is available.

**Smoke test withheld.** The related T8103 `2026-12-17-jwm1-ane-resident-peers`
receipt identifies an in-tree ABI 1 driver on `7.3.0-6-1-ARCH`. The local
`7.1.13+` module reports DRM `0.0.0`. The historical `is_ane_device`
rejects that version. The local raw ioctl path works for existing controls,
but matching request layouts cannot establish equivalent driver behavior
or safe execution of these commands. Verify the running build and obtain
device qualification for the candidate before proceeding. The report never
authorizes submission.

#### Driver compatibility gate

The standalone driver's `ane_drm_driver` initializer omits `.major`,
`.minor` and `.patchlevel`, so C initializes them to zero. The version is
metadata. Changing `.major` cannot establish ABI compatibility or qualify
a package. The allowlist also requires the precise kernel, loaded module
build ID and package digest. The existing elementwise examples use a
separate, already tested submission path.

Both standalone adapters call `silicon.anec_compat.require_compatible`
on the open file descriptor before the first BO allocation. It checks
the character device number against accel0, the platform driver and
T8103 device tree, then reads `DRM_VERSION` and the driver build ID.
Admission requires the exact kernel release, driver build ID, DRM version
and package SHA-256 in `QUALIFIED`. **The set is empty.** Missing identity
information (including a missing module build note), unknown ABI 1 builds
and unqualified commands all stop before BO_INIT. There is no CLI override.
Offline comparison and the host-only loader checks remain available.

The loaded `7.1.13+` build ID matched the installed `ane.ko` (see driver
timing). `objdump -dr --disassemble=ane_submit` and `ane_tm_execute`
show the engine mutex, synchronous enqueue/execute calls, status-bit
poll and event drain. `nm -u` shows `iommu_map` and `iommu_unmap`.
The local pre-profiling source (`~/ane`, `b045eb2`, `kmod/ane_drv.c`
and `ane_tm.c`) is consistent with these observations. Exact source
identity was not established.

The `2026-12-17-jwm1-ane-resident-peers` receipt identifies T8103 boot
`11a39461`, kernel `7.3.0-6-1-ARCH`, and quotes `ane_dart_confine`.
The separate `2026-12-12-h13c-dmabuf-pingpong` receipt identifies that
release string as `linux-aurora 7.3.0.aurora6-1`. The upstream
[aurora-7.3.0-6 tag](https://github.com/omacom/linux-aurora/releases/tag/aurora-7.3.0-6)
peels to `a756afc0d5ddb3f1e3be612ebcb037637699f2b3`. Its
[driver](https://github.com/omacom/linux-aurora/blob/a756afc0d5ddb3f1e3be612ebcb037637699f2b3/drivers/accel/ane/ane_drv.c#L410-L439)
matches the quote and registers `apple,t8103-ane` with `DRM_ANE_ABI_V1`.
The receipt lacks a module build ID, so this identifies the release
source without proving the binary running on that boot.

| Path | Local Asahi source | In-tree Aurora 7.3.0-6 release |
|---|---|---|
| Submit | Checks nonzero sizes, handles and command bounds. Holds GEM references through synchronous execution. | `ane_submit_check_sizes` rejects overflow in count × descriptor size, spans exceeding task bytes, task bytes reaching command capacity and descriptors exceeding bootstrap capacity. |
| Completion | Polls `TM_IS_IDLE` for up to one second, drains events and releases the queue. | Checks the DART fault latch, requires matching final-task events on both lines and idle, verifies queue NID and applies a read barrier. |
| Mapping | Maps read/write pages at BO initialization and unmaps on release. | Reserves addresses at allocation. Under the engine lock, `ane_dart_confine` removes unrelated mappings and maps the current job before execution. Preserves mapped pages if the engine wedges. |

The [task manager](https://github.com/omacom/linux-aurora/blob/a756afc0d5ddb3f1e3be612ebcb037637699f2b3/drivers/accel/ane/ane_tm.c#L454-L519)
returns `-EIO` even after successfully draining a fault through scratch
pages. A failed drain retains scratch backing until reset. Neither this
recovery path nor per-job isolation follows from matching ioctl sizes.
To reproduce the source check:

```sh
git ls-remote https://github.com/omacom/linux-aurora 'refs/tags/aurora-7.3.0-6*'
base=https://raw.githubusercontent.com/omacom/linux-aurora/a756afc0d5ddb3f1e3be612ebcb037637699f2b3/drivers/accel/ane
curl -fsSL "$base/ane_drv.c" -o build/ane_drv.c
curl -fsSL "$base/ane_tm.c" -o build/ane_tm.c
sha256sum -c <<'EOF'
798682098fc32dccd2509fbd307377b0158522de00e893576c3160ca25208de3  build/ane_drv.c
b52a9a5d66230ba96d13a9cb8fd063fd2547b3f5df26f6cfc448cf711ee33ad2  build/ane_tm.c
EOF
```

A guarded check
of all 15 packages on this host observed 15 version queries, zero buffer
allocations and zero submissions.

The offline qualification tools and driver prototype are preserved at Git tag
`archive/ane-driver`. See the [driver scope decision](freeane-driver-scope.md).

#### Direct-stride host replay

Run `bash silicon/build_h13_probe.sh --direct > build/h13-direct.json`
to compile all 51 audited records as standalone ANEC. The 48 distinct
package hashes include three duplicate pairs: the channel-512 scalar
output has the same physical layout with or without retained dimensions
for each operation. The checker preserves the selector mode byte while
rewriting the two BARs and NID, compares all 504 task bytes against
the decoded template, and compares both loader paths' command and
bootstrap to the file. Input and output allocations are checked separately
against the manifest, binary layouts and DMA spans (up to 256 KiB input).
All 102 requests were intercepted. Swapped BARs, wrong NID and one-byte
overruns of each allocation produced 204 rejections before ioctl. The
report contains hashes only for the binary artifacts; no new command
is enabled for hardware.

```sh
.venv/bin/python -m silicon.direct_reduction ~/joshuaswarren_mil-hwx-compiler/research/oracles/h13
.venv/bin/python -m pytest -q oracle/test_direct_reduction.py
```

The CLI checks `silicon/h13_direct.json` against the pinned 108-record
compiler audit, including the 504-byte task hashes, geometry and strides.
Tests cover 15 sum, 15 mean and 21 max layouts, including flattened
outputs, padded rows and spatial reductions. Each test checks raw input
bytes, full allocation fills, extracted FP16 bits and seven descriptor
mutations before the host callback. No HWX or ANEC command is submitted.

The 240-case sum replay moves each logical axis into rows, then uses
channel, width or joint height/width reductions. It uses separate surfaces
for scalar-only layouts and zero-extends 222 cases. No row is split.
All 960 words per fill matched the FP64 wide-sum reference. These
transformations test packing and extraction; they change physical axes
and may change hardware rounding. The protocol marks results as simulation
and rejects them in hardware-only mode.

#### Measured axis-2 sum over 32 rows

The [GPT-2 training replay](https://github.com/allbilly/ane/tree/388a6e689c13ac64e3b7ce9c60b2bb941270c252/gpt2/training)
has a previously validated one-input bias gradient: FP16 `[1,1,32,N]`
to `[1,1,1,N]`, axis 2, N=768 or 3072. Both H13G programs contain two
tasks. The ANEForge and Orion fixtures have four unique input/output
pairs across the three linear bias gradients and LayerNorm beta gradient.
Of 5,376 words, paper MAC missed 3,577, wide sum 3,368 and sequential
FP16 nearest-even 4,164. The following model matched all four fixtures.

Split the rows into four consecutive groups of eight. Within each group
`a..h`, round each addition to 11 significant bits with exact ties away
from zero, retaining exponents above FP16 range:
`(((a+b)+c)+((d+e)+f))+(g+h)`. Number the four partials from zero.
The model computes `(p0+p2)+(p1+p3)` with 24 significant bits per addition,
then converts to FP16. With 31 ones and one 4096,
positions 2 and 5 modulo eight give 4132, all others 4128. The pair
`2048+1` gives 2050 and its negative mirror gives −2050.

The [fresh T8103 capture](../silicon/m1_sum32.npz) used the pinned
ANEForge linear programs on `7.1.13+` and the installed baseline driver.
Each original fixture passed first, then nine inputs per geometry ran with
full destination fills `55` and `aa` hex (36 synchronous submit ioctls).
Every pass included 32 lane impulses and 32 counting controls. Random
prefixes, cancellation positions, ties and mixed exponents including
subnormal inputs yielded 34,560 matching words across fills, Python and
Verilator. The archive records logical input words, both outputs and
program identities. It has no independent per-task placement trace.
The [overflow capture](../silicon/m1_sum32_extremes.npz) adds 3,840
dual-fill outputs from finite inputs (four submissions plus two fixture
checks). Python and RTL matched every word. Both shapes tested the overflow threshold,
sign mirrors, triplets at every starting position, opposing large partials
and seeded mixtures. Of these outputs, 1,106 were `0x7c00` and 1,097
were `0xfc00`. For the following examples all unlisted rows are zero:

| Rows | Values | M1 result | FP16 word |
|---|---|---:|---|
| 0,1 | 65504,15 | 65504 | `7bff` |
| 0,1 | 65504,16 | +Inf | `7c00` |
| 0,1,2 | 65504,16,−65504 | 32 | `5000` |
| 0,1,2 | −65504,−16,65504 | −32 | `d000` |
| 0,8,16 | 65504,16,−65504 | 16 | `4c00` |

The within-group recovery is consistent with rounding 65520 to 65536
before cancellation. Converting that intermediate directly to FP16
would lose the recovery. The model applies the FP16 overflow limit at
the final conversion only. The physical exponent width remains unknown.

#### Raw exponent-31 and signed-zero probes

```sh
python3 -m silicon.sum32 silicon/m1_sum32_special.npz --special
python3 -m silicon.sum32 silicon/m1_sum32_cancellation.npz --cancellation
make test-sum32
```

The two pinned axis-2 programs (768 and 3072 columns) passed their
original fixtures before each experiment. The [initial sweep](../silicon/m1_sum32_special.npz)
and [holdout](../silicon/m1_sum32_cancellation.npz) used 14 probe submissions
plus four fixture checks. The raw path writes FP16 bytes and compares
unsigned 16-bit output words. Checks cover request and mapped command
stability, input preservation, output padding, 64 controls per batch
and agreement between `0x55` and `0xaa` fills. The finite-only Python
`predict` interface remains strict; `predict_raw` accepts integer words.

* All-negative zero and mixed signed zeros returned `0x0000`. Single
  infinities retained sign; opposite infinities cancelled to positive zero.
* Each of the 2,046 signed FP16 NaN encodings was placed among 31 ones
  in each geometry. Positive NaNs gave `0x7c00`, negative NaNs `0xfbff`.
  This is consistent with replacing every exponent-31 input by signed
  65,536 before the measured tree, discarding its payload.
* The frozen holdout paired infinity or a representative NaN with the
  opposite signed 65,504 at offsets 1, 3, 8, 16 and 24 modulo 32.
  All 1,856 positive and 1,856 negative cases returned exactly +32
  and −32 respectively. Counts include repeated placements. SHA-256
  of inputs and predictions in program order:
  `0d315b3281ff38d901fff63a8d6d437c6922c1155f5f7f7124e6e05338fa775e`.

Python and RTL matched all 9,984 new words including controls and
padding columns. This is graph-level evidence for these two programs;
other reduction axes and the physical point of conversion remain open.

The [merge probes](../silicon/m1_sum32_merge.npz) put an operand at the
start of each eight-row group and permute large, small and cancelling
terms. For `[-16384, 2^-10, 0, 16384]` the result is `2^-9`: adding
`2^-10` to 16384 rounds the midpoint outward. Moving 16384 into group 2
instead leaves `2^-10`. The 24-bit pairing model matches 5,376 dual-fill
outputs. This is an arithmetic model; these observations do not identify
the physical accumulator implementation or resolve every rounding mode
at the final merge.
Neither the axis-3 width-64 single-task package nor arbitrary reduction
shapes are qualified by this experiment.

```sh
python3 -m silicon.sum32 silicon/m1_sum32.npz
python3 -m silicon.sum32 silicon/m1_sum32_extremes.npz --extremes
python3 -m silicon.sum32 silicon/m1_sum32_merge.npz --precision
make test-sum32
# Optional fresh physical capture using the existing pinned replay:
~/ane/gpt2/.venv/bin/python -B -m silicon.sum32 build/fresh32.npz --capture ~/ane
~/ane/gpt2/.venv/bin/python -B -m silicon.sum32 build/extreme32.npz --extremes --capture ~/ane
~/ane/gpt2/.venv/bin/python -B -m silicon.sum32 build/merge32.npz --precision --capture ~/ane
```

#### Inference scratch candidates

Run the offline inventory with the pinned `~/ane` checkout, local Whisper
payloads and archived Asahi receipt. It opens no device. The JSON is keyed
by SHA-256 of the stored program (GPT-2 template before packing, Whisper
reconstructed commands); task rows contain byte offset, size, enabled BAR
selectors, `0x17800` and `0x17810`. Each use records its layout and evidence.

```sh
python3 -B -m silicon.inference_audit ~/ane \
  ~/ane_driver/previous-7.1.13+/test-output/gpt2-verify-all.json >build/inference-audit.json
```

| Stream SHA-256 prefix | Uses | Tasks | BAR 3 bytes | Candidate tasks |
|---|---:|---:|---:|---:|
| GPT-2 FFN `a86e62df1f`, `6b5b38f21b`, `bec98d0288` | 20/2/2 | 22/20/20 | — | 0 |
| GPT-2 decode projection `838b19b764` | 12 | 18 | 196608 | 0 |
| GPT-2 prefill attention `f198504e7b` | 12 | 69 | 98304 | 13 |
| GPT-2 final LayerNorm `878a771ebc` | 1 | 10 | — | 0 |
| Whisper dense `4d617ef0a7` | 1 | 1783 | 10371072 | 275 |
| Whisper fast `2d1c742cb3` | 1 | 1779 | 8093696 | 272 |
| PR3905 tiny/base/small `29610cac18`, `add0ebc473`, `a6b2e23f42` | 1 each | 1779/3434/10015 | 8093696/9617408/13828096 | 272/513/1629 |
| Whisper paired projections `a866509ece`, `65b3a73026`, `00ad75bc1b` | 16/4/4 | 1/2/2 | — | 0 |

The paired programs start with 628-byte descriptors; all others start with
504 bytes. Candidates are nonfinal tasks with BAR 3 selected, bit 0 of
`0x17800` set and nonzero `0x17810`. A selector can be a source. GPT-2
prefill tasks 14–25 each specify 4096 bytes and task 31 specifies 49152
bytes (zero-based). Check both fills before assigning any scratch semantics.
The final LayerNorm maps FP16 `[1,768,1,32]` from BAR 5 to BAR 4 with
learned gain and bias. It exposes neither mean nor reciprocal standard
deviation. No standalone target sum or activation was found.

All 49 GPT-2 programs have zero reported maximum absolute output error in
the archived ANE fixture run, excluding the separate hybrid generation
metric. Both tiny.en encoders have macOS replay proofs; the fast Asahi
report failed its full-logit gate. The three PR3905 receipts used here
cover zero-mel timing only. The 24 paired projections share a passing
Asahi Python gate. These receipts concern complete programs only.

#### GPT-2 prefill attention scratch capture

On base M1 the original `prefill_attn_L0` fixture passed before the two
probe submissions. The pinned replay packed the template into command
SHA-256 `04768539847f5f854eab3f2e47f5acf61d67c8da0e3a8588a30bb90682e9403b`.
The 69-task stream and standard bootstrap stayed byte-identical across
submissions. BARs 3–6 were filled with `55` then `aa` hex; BAR 7 held the
same fixture input. Hidden, K and V matched all 73,728 reference words
per fill. All 49,152 scratch words were stable after completion.

For logical `[head, channel, position] = [12,64,32]` in row-major order:

* BAR 3 bytes 0–49151: Q stored as `[position // 8, head, channel, position % 8]`.
  Unpacking matched all 24,576 words of `decode_proj_L0/q16.bin` with
  byte-identical input and matching K and V fixtures.
* Bytes 49152–98303: V stored as `[11-head, channel // 8, position, channel % 8]`.
  Unpacking matched all 24,576 BAR 6 words.

This accounts for the entire completed buffer on this fixture. The archive
check re-hashes BAR 4-6 for both fills against the recorded hidden, K and V
fixture digests and unpacks BAR 3 into the Q and V layouts, so every archived
word is accounted for. No softmax probabilities, normalization stages or
native reduction outputs were exposed. The layouts do not establish the timing
of earlier writes.

```sh
python3 -m silicon.prefill_scratch silicon/m1_prefill_scratch.npz
# Optional pinned physical replay:
~/ane/gpt2/.venv/bin/python -B -m silicon.prefill_scratch build/prefill.npz --capture /path/to/model.safetensors
```

#### Whisper tiny final LayerNorm scratch capture

At `~/ane` revision `388a6e68`, the PR3905 tiny zero-mel checkpoint,
HWX and five reconstructed payloads matched the original, rerun and
profiled Asahi diagnostic receipts (48 matching archived outputs).
The macOS fixture manifest supplied the zero input, position and output
hashes. This is a zero-mel diagnostic only; the separate local full-logit
accuracy gate failed. No general accuracy claim follows.

The unmodified 1,779-task request on the baseline M1 driver passed once
with normal initialization, then with BAR 3 and BAR 6 filled with `55`
and `aa` hex. Commands, bootstrap, constants, coefficients and request
were checked before and after replay. All three output SHA-256 values
were `2fcb97e0034e5bf845c3797802fa154eb4463a148ac07b173ea26eaaa942b3eb`.
BAR 3 had 4,006,272 identical words followed by 40,576 untouched words.
The [archive](../silicon/m1_whisper_scratch.npz) stores the shared prefix
and output once. The verifier restores each tail and checks both original
scratch hashes. The 768 affine words derive from [Whisper](../silicon/m1_whisper_scratch.LICENSE).

Task 1775 (zero-based) writes 1,152,000 bytes at offset zero. Unpack
the first 576,000 words as `[48,1500,8]`, transpose to `[1500,48,8]`
and flatten the channel groups. Across 1,500 rows of 384 values the
largest absolute mean was 0.000471 or less and the largest deviation of
population standard deviation from one was below 0.001347. Task 1776
references constants at `0x6000`; the pinned packing recipe identifies
the final encoder LayerNorm `beta/gamma` and `gamma` arrays. These
observations and the following replay identify the pre-affine tensor.

Round `x + beta/gamma` to FP16 with ties away, then multiply by gamma.
Direct ties-away FP16 storage of the product misses one word: row 657,
channel 152, `0x83d3` predicted versus `0x83d4` measured. The exact
product is `-979.34375 * 2^-24`. Rounding first to 11 significant bits
with extended exponent range, then to FP16, matches all 576,000 words.
This hypothesis was selected on this fixture and needs independent
validation on a discriminating subnormal. This capture
does not isolate mean, variance, rsqrt, RMSNorm or softmax probabilities.

```sh
python3 -m silicon.whisper_scratch silicon/m1_whisper_scratch.npz
# Optional on the pinned Asahi setup, with the original external checkpoint:
python3 -B -m silicon.whisper_scratch build/whisper-repeat.npz --capture ~/ane
```

#### Whisper base validation and scratch regions

The [base capture](../silicon/m1_whisper_base_scratch.npz) uses a different
checkpoint, 512 channels and 3,434 tasks, still with zero mel. All five
reconstructed payloads matched the pinned Asahi base receipt. The baseline
and both fills matched the macOS reference and all 23 archived Asahi samples
(`d4e427c9dee2219036c78a38ab161d0d922e9343dc0aa6867456571bdd0f2a80`).
The original request, command and bootstrap checks passed. BAR 3 retained
4,784,256 stable words and 24,448 untouched words. The unchanged tiny
reconstruction matched all 768,000 outputs with the base affine constants
at `0xc000`. Direct FP16 storage also matched every word. This confirms
the layout and affine calculation across widths but does not distinguish
the two product rounding rules.

Scratch offsets below are half-open FP16 word ranges. Let `N = 1500*width`.
The second block `[N,2N)` remains unidentified in both models. For the
following candidate regions every word occurs in the corresponding archived
M2 standalone output set, including nonzero values. The indicated tasks
have matching 128-byte H13 lookup prefixes in the coefficient payload.

| Model | Candidate | Words | Distinct words | Task indices |
|---|---|---:|---:|---|
| tiny | GELU `[2N,6N)` | 2,304,000 | 12,199 | 1752, 1753 |
| base | GELU `[2N,6N)` | 3,072,000 | 10,737 | 3405–3407 |
| tiny | exp `[6N,3910272)` | 454,272 | 3,176 | 931, 1660 |
| base | exp `[6N,4784256)` | 176,256 | 3,334 | 3313 |

Tiny's last 96,000 stable words remain unidentified. The candidate ranges
are exploratory: the tiny exp boundary coincides with the first word outside
the reference set. Buffer reuse and missing input pairs prevent attributing
every word to a particular task or validating a transfer function.

```sh
python3 -m silicon.whisper_scratch silicon/m1_whisper_base_scratch.npz
PYTHONPATH=~/ane python3 -B -m silicon.whisper_scratch silicon/m1_whisper_base_scratch.npz \
  --payloads ~/ane/whisper/build/pr3905-asahi-base-20261008/payloads
# Optional pinned physical replay:
python3 -B -m silicon.whisper_scratch build/base-repeat.npz --model base --capture ~/ane
```

#### Whisper lookup inputs and independent product rounding

All seven candidate tasks above have header word 8 `0x05823000`,
`0x13800=0x13804=0x8880` and zero source offset and span at `0x13808`
and `0x13814`. None identifies a mapped pre-lookup input. In tiny,
task 1751 reads the block at offset zero before the two GELU tasks;
task 1775 subsequently replaces that block. Exp task 1660 follows
internal arithmetic; 1661 reads the exp result. Completed BAR 3 contents
cannot independently pair those inputs and outputs.

Add `--inverse build/base-inverse.npz` to the `--payloads` verification
command above to export `[candidate input bits, output bits, occurrences]`.
Only retain outputs having exactly one preimage in each archived M2 table
and the same preimage in both. Tiny yields 9,076 GELU and 2,146 exp
candidates; base yields 7,723 and 2,305 respectively. These are conditional
on the M2 tables. They cannot test M1 agreement with those same tables.

For a separate rounding test, select synthetic FP16 values near cancellation
with the base encoder offsets. Keep exactly representable sums and multiply
them by their original channel gains using the pinned `elementwise.py mul`
program. The [64-product capture](../silicon/m1_whisper_products.npz)
uses 16 channels, 33 negative products and 31 positive products. For
example `82a0 * 3d28` yields `8363` versus direct `8362` (hex FP16).
Both fills agreed on 64/64 extended-rounding predictions and 0/64 direct
ties-away predictions. The command SHA-256 is
`6c8a659129a5e9d2b4750accff52b5ede472d971d3673f93bd0710303ecf48bf`.
This measures standalone PE multiplication with synthetic operands. It
supports the tiny rounding hypothesis without establishing the behavior
of a fused affine stage on additional subnormal cases.

```sh
python3 -m silicon.whisper_products silicon/m1_whisper_products.npz
```

#### Whisper small residual and LayerNorm capture

The [small archive](../silicon/m1_whisper_small_scratch.npz) uses the
PR3905 zero-mel diagnostic at `~/ane` revision `388a6e68`. The checkpoint,
HWX and six payloads matched `pr3905-asahi-small-20261008.json`. The
original 10,015-task request passed once normally and once per fill
(`55`, `aa` hex). Each output matched the macOS fixture and 23 archived
Asahi samples, SHA-256 `05af62d504bbb1c7ccb84ca14213dcc77f6145795ff1cf64aacba1583b97b013`.
The mapped payload checks include the separate BAR 8 coefficients.

BAR 3 contains six stable blocks of 1,152,000 FP16 words each, followed
by 2,048 untouched words. Numbering from zero:

* Task 9991 reads blocks 4 and 5 at byte offsets `0x8ca000` and `0xafc800`.
  Task 10010 writes block 1. Decode each as `[96,1500,8]` transposed
  to `[1500,768]`. Centering each row of the ties-away FP16 sum of blocks
  4 and 5 and dividing by its population standard deviation gives RMSE
  0.000475 against block 1. Using the exact sum gives 0.000509; using
  either block alone gives 0.375 or 0.752. This supports a residual
  connection but does not resolve native mean, variance or rsqrt arithmetic.
* Applying the final affine parameters at `0x22800` to block 1 reproduces
  all 1,152,000 output words under both product rounding rules, including
  41 nonzero subnormals. The fixture cannot distinguish the rules.
* Blocks 2 and 3 contain 12,629 distinct words, all in the M2 GELU output
  set. Tasks 9980–9985 use matching lookup prefixes in BAR 8. They read
  block 5 before tasks 9986–9990 reuse that space. The final snapshot
  cannot supply the original projection inputs.

##### Residual rounding and block 0 reuse

Task 9992 targets byte offset zero with span 2,304,000 and pitch 6,144
bytes (four 768-channel FP16 rows). Tasks 9993–10000 read at offsets
`(10000-task)*294912` with the same pitch and scale `0x3aaaaaab` (1/768).
These offsets are consistent with seven 192-row groups and a final 156
rows. The original lane order cannot be checked from the final snapshot.
Task 10012 writes the same span at zero with pitch 24,000. Tasks 10013
and 10014 read the two halves at byte offsets 1,152,000 and zero and
write at 768 and zero with output stride 1,536. Unpacking block 0 as
`[96,1500,8]` and transposing to `[1500,96,8]` reproduces **1,152,000/1,152,000**
final output words bit for bit, including signed zeros. The earlier
residual is overwritten.

To test rounding indirectly, sort the exact block 4 plus block 5 sums
within each row. If normalization applies the same function to every
rounded input in that row, equal rounded inputs must yield equal block 1
values. There were no ordering inversions or disagreements on equal exact
sums. For distinct adjacent sums that round together, the archive gives:

| Nearest FP16 tie rule | Merged neighbors | Unequal normalized values | Rows with conflicts |
|---|---:|---:|---:|
| Away from zero | 43,645 | 0 | 0 |
| Even | 47,468 | 12,712 | 1,492 |
| Toward zero | 43,929 | 19,075 | 1,496 |
| Toward positive infinity | 43,727 | 1,089 | 723 |
| Toward negative infinity | 43,847 | 17,986 | 1,486 |

Row 0 channels 617 and 69 sum to `3775/8192` and `3777/8192`.
Ties-to-even maps both to `0x3760`, yet block 1 contains `0xadb6`
and `0xadb4`. Ties-away alone survives these five tests. This check
cannot exclude keeping extra precision or establish where rounding
occurs. Mean, variance and reciprocal standard deviation remain unobserved.

##### Whisper small centering and scaling

Run `python3 -m silicon.whisper_center` against the archived dual-fill
capture. The input `x` is the sum of blocks 4 and 5 rounded to FP16
with ties away. The target is block 1, before the learned affine stage.
All comparisons below use raw FP16 words, including zero signs.

The input-only baseline computes binary64 row mean and population variance,
rounds the mean and `1/sqrt(variance + epsilon)` to FP16, then applies
the centering and scaling rule below. Epsilon is FP16 `0x00a8` from
task 10001. This baseline misses **703,581 of 1,152,000 words**.

To isolate later arithmetic, fit two FP16 scalars per row. Search ±16
encodings around the nearest FP16 mean and ±3 around the nearest FP16
reciprocal population standard deviation. Require exact agreement on
channels 0–63 using FP16 ties-away subtraction and direct ties-away
product rounding. Each row admits exactly one pair within these bounds.
The baseline agrees with 316 of 1,500 fitted centers and 1,005 scales.
These are inferred parameters, not captured reduction results.

With these parameters, round `x - center` to FP16, multiply by the
scale, round to 11 significant bits with extended exponent range, then
round to FP16. All rounding ties go away from zero. This matches all
96,000 calibration words and all **1,056,000 words outside the fit**.
Omitting the subtraction rounding misses 179,416 words. Direct product
rounding misses three subnormals outside the fit:

| Row, channel | Center | Scale | Exact product in units of 2⁻²⁴ | Direct | Extended and observed |
|---|---|---|---:|---|---|
| 462, 226 | `3682` | `27da` | 879.375 | `036f` | `0370` |
| 481, 129 | `3666` | `2a69` | 615.375 | `0267` | `0268` |
| 713, 471 | `3605` | `2845` | −956.375 | `83bc` | `83bd` |

This is a within-fixture reconstruction. The remaining channels share
the fitted row parameters, and the archive was previously inspected.
Predicting both scalars from residual inputs alone remains open.

##### Whisper small mean hypotheses

`python3 -m silicon.whisper_mean` scores 18 reduction orders with five
scaling rules each. Predictions use only blocks 4 and 5. Block 1 supplies
the calibration channels for the inferred targets after prediction.
The following exploratory results reuse the same 1,500 rows. The 79
cancellation rows contain both a value ≤ −256 and a value ≥ 256.

| Grouping | Exact centers | Cancellation matches |
|---|---:|---:|
| Wide sum | 316 | 17 |
| Serial FP16 in groups of 16 | 1,160 | 10 |
| Measured axis-2 rule on 24 independent 32-channel chunks | 1,185 | 24 |
| Contiguous eight-channel tree | 1,091 | 17 |
| Eight-channel tree, pair partials 8 apart | 1,285 | 13 |
| Eight-channel tree, pair partials 48 apart | 1,285 | 17 |

The eight-channel tree uses the measured `(3+3)+2` order, rounding
each addition to FP16 with ties away. For pair distance `d`, split
each successive `2d` partials into halves and add corresponding elements
with the same rounding. Accumulate the remaining partials in binary64.
The table uses FP32 multiplication by descriptor `0x3aaaaaab` followed
by FP16 ties-away storage. Dividing in binary64 by 768 produced identical
words for all 18 orders. The other controls round the total to FP16 before
scaling or use the neighboring FP16 reciprocals `0x1555` and `0x1556`.

The two leaders disagree on 123 rows. Even a wide sum times `0x1556`
matches 1,278 centers, so overall agreement alone gives little evidence
for either pairing. The best cancellation score was 24/79. Rows 405,
449, 675, 907, 1285, 1391 and 1468 (zero-based) fail every combination.
Six of these seven have large cancellation. No tested rule establishes
the width-768 mean or transfers the axis-2 result to other geometries.

##### Whisper partial accumulation and precision

`python3 -m silicon.whisper_accum` tests the seven counterexamples above
against two families of accumulation rules. Predictions use residual
blocks 4 and 5. The targets are inferred FP16 centers from the same
archive. The seven rows were selected for previous failures, so they
serve as counterexamples, not an independent validation set.

* **Serial accumulation:** form 96 eight-channel partials at strides
  1, 2, 4, 8, 16 or 32. Assign them to 1, 2, 3, 4, 6, 8, 12, 16, 24
  or 32 accumulators in contiguous groups or round-robin order. Test
  both traversal directions. Round each addition to 11, 12, 13, 14,
  15, 16, 18, 20 or 24 significant bits with ties away. Sum the lanes
  in binary64, divide by 768 and round to FP16. All 2,052 configurations
  were scored on all rows, counting the single-lane layout only once.
* **Lane permutations:** enumerate 2,520 assignments to the `(3+3)+2`
  tree after removing commutative duplicates. Test strides 1, 2, 4 and
  8 and either no extra merge or an FP16 pair merge at distance 1, 2,
  4, 8, 16 or 48. Screen all 70,560 configurations on the seven rows.
  Rescore all 101 tied leaders on the complete archive.

| Selection | Counterexamples / 7 | All rows / 1,500 | Cancellation / 79 |
|---|---:|---:|---:|
| Best serial overall | 0 | 1,299 | 14 |
| Best serial on counterexamples | 3 | 630 | 9 |
| Best serial on cancellation rows | 1 | 1,208 | 24 |
| Best overall among rescored permutations | 3 | 1,265 | 21 |

The overall serial leader adds four neighboring partials in forward
order at 12 significant bits in each of 24 accumulators. It misses
201 centers, including every original counterexample. No configuration
passed even four of the seven. These results leave the accumulator
precision unresolved. Both searches retain the initial FP16 tree;
they do not test rounding during formation of its three-input sums.

##### Whisper three-input rounding

`python3 -m silicon.whisper_triples` computes `T(T(a,b,c), T(d,e,f), H(g+h))`
with separate rules for the two inner triples and the outer triple.
`H` rounds to FP16 with ties away. At each level, test 15 rules:
round the first pair to 11, 12, 13 or 24 significant bits before adding
the third input and applying `H`; round the full sum once with ties away
or even; round both additions with ties even; or align the three inputs
to their largest exponent with zero to three guard bits, shifting toward
zero or negative infinity before summing and applying `H`.

Use the six strides from the serial study and four ways of combining
the resulting partials: wide addition, FP16 pairs at distances 8 or 48,
or groups of four summed serially at 12 significant bits. Divide by 768
and apply `H`. All 5,400 configurations were evaluated first on the seven
counterexamples and then on all 1,500 rows. Each prediction on the
seven rows was checked against the corresponding full run.

Holding stride 1 and the 12-bit serial merge fixed:

| Inner triples | Outer triple | Exact centers | Cancellation matches |
|---|---|---:|---:|
| Round each addition | Round each addition | 1,299 | 14 |
| Round once | Round each addition | 1,163 | 10 |
| Round each addition | Round once | 1,112 | 13 |
| Round once | Round once | 906 | 17 |

All four use FP16 ties-away rounding and miss all seven counterexamples.
Rounding once at both levels reached at most 929 matches across strides
and merges. Only 50 configurations matched three counterexamples; none
matched four. The strongest of those 50 matched 759 centers overall.
No rule improved the earlier 1,299 matches. The row centers are inferred
from calibration channels, and these results do not establish the native
tree. Eleven rows missed by this entire family differ from the original
seven; none of the eleven meets the large-cancellation criterion.

##### Whisper reciprocal placement

`python3 -m silicon.whisper_scaling` checks 1,566 configurations on the
seven original and eleven additional counterexamples, then verifies that
each prediction is unchanged when scoring all 1,500 inferred centers.
Inputs are the rounded sum of scratch blocks 4 and 5. Only scoring uses
the fitted centers. The two subsets were selected for prior failures.

Test strides 1, 2, 4, 8, 16 and 32, reciprocal `0x3aaaaaab` from the
descriptor and the two adjacent FP16 controls `0x1555`, `0x1556`.
Products use FP16 ties-away, FP32 nearest-even or binary64. Each input
path crosses the scale exactly once. Inside the tree, scale the inputs,
the first pairs and remaining singletons, the two triples and final pair,
or the six-input sum and final pair. Merge widely or sum four partials
serially at 11, 12 or 24 significant bits before a wide sum. Also test
scaling completed eight-input partials before a wide sum, or scaling
after the first `k` partials of each serial group, multiplying each
remaining partial separately before adding. Store the mean as FP16.

| Selection | Original / 7 | Additional / 11 | All / 1,500 | Cancellation / 79 |
|---|---:|---:|---:|---:|
| Best overall: descriptor, FP32 product after four partials, 12-bit accumulator | 0 | 0 | 1,299 | 14 |
| Best combined subsets: upper control, FP32 product at six plus two, wide merge | 2 | 11 | 849 | 17 |
| Best cancellation: descriptor, FP16 product at six plus two, wide merge | 0 | 0 | 1,057 | 25 |

Every row matched at least one configuration, but no single configuration
matched more than two original counterexamples. Only two matched row 1285:
stride 2, upper control, scaling after the first pairs, 11-bit accumulation,
with FP32 or binary64 products. Both missed the other six original rows.
The best overall count ties the earlier result. This does not identify
the native scale placement or support choosing a different rule per row.

##### Controlled GPT-2 LayerNorm design

`python3 -B -m silicon.layernorm_design ~/ane --save build/gpt2-layernorm-design.npz`
checks the pinned decoder, GPT-2 MIL, HWX, task text and relocated Whisper
small commands offline. Omit `--save` to repeat the checks. The NPZ contains
inputs and predicted zero channels only. No submission path is included.

The GPT-2 `layernorm_32_768_forward` MIL reduces axis 3, subtracts the mean,
squares, reduces again, adds epsilon, applies rsqrt and multiplies before
gain and bias. Both chains use descriptor size 504, scale `0x3aaaaaab` at
`0x880c` and `0x3c0000a8` at `0x8808` for the second reduction.

| Chain | Mean tasks | Second reduction | Register 0 | Second `0x8800` |
|---|---|---|---|---|
| GPT-2, 8 tasks | 0 | 2 | `0x400c0` | `0x2010` |
| Whisper small, 10,015 tasks | 9993–10000 | 10001–10008 | `0x10300` | `0x92010` |

Register 0 encodes 4 × 192 versus 1 × 768. These differences preclude
assuming identical grouping. The listed tasks have `0x17800=0xc0`;
the proposed observable is the final normalized output.

Keep the existing `[1,1,32,768]` input and `[1,1,1,768]` unit gain and
zero bias. Rows 0–7 and 16–23 use two seeded sets of eight permutations.
Each row starts with 65 consecutive FP16 values centered on 1.5, followed
by a permutation of 351 balanced pairs and one 1.5. Rows 8–15 and 24–31
negate the respective sets. Each set preserves the exact mean and variance
while changing addition order. Both seeds were selected for discrimination.
Input SHA-256: `ef6fd12979e2fbbdd897f6d536bd590c82db0f0537a6b630a09c3ae4406bb6e9`.

The 18 candidate centers cover wide and four-chunk sums, adjacent and
stride-four trees, three partial pairings, three reciprocal choices and
eight scale placements. Each candidate predicts a unique zero within the
65 probes per row if the center is FP16 and the scale is positive with
no underflow to zero. All 153 model pairs differ on at least two rows
within **each** eight-row set. For physical replay require the
original fixture first, unchanged descriptors and matching dual fills.
`readout` rejects nonfinite results, nonmonotonic probes and missing or
ambiguous zeros. Near-zero values may be subnormal. A result outside the
predicted signatures rejects the candidate set; do not select a nearest
match.

##### Nonzero-mean GPT-2 LayerNorm capture

The [physical M1 archive](../silicon/m1_layernorm_nonzero.npz) contains
the frozen predictions, inputs and both full outputs. On the pinned
`7.1.13+` setup the original fixture passed bitwise before the two
probe submissions. The eight-task request, 32,768 command bytes,
504-byte bootstrap and 16,384 bytes of `__TEXT,__const` matched their
preflight values throughout. Fills `0x55` and `0xaa` agreed on all
24,576 FP16 words (SHA-256
`c216554b6060d26747bf2537d085267f0d8f4fcd05ab81482aa46e06969e5892`).

```sh
python3 -m silicon.layernorm_capture silicon/m1_layernorm_nonzero.npz
# Optional repeat on the pinned Asahi system with a fresh output path:
~/ane/gpt2/.venv/bin/python -B -m silicon.layernorm_capture build/nonzero-repeat.npz --capture ~/ane
```

Zero-based zero channels for rows 0–7 were `31 34 34 33 34 32 32 34`;
for 16–23 they were `33 34 33 34 33 33 32 33`. Sign mirrors repeated
each sequence. Every probe range was strictly monotone with one zero.
The corresponding positive centers range from `1.5−1/1024` to
`1.5+2/1024` despite identical mathematical means.

| Frozen hypotheses | Matching rows out of 32 |
|---|---:|
| `triples` | 16 |
| `pair1`, `final_upper`, `prefix2`, `input`, `six_and_two` | 14 |
| `stride4`, `adjacent`, `pairs` | 12 |
| `prefix1` | 10 |
| `four192`, `pair8`, `pair48`, `final_lower`, `prefix4` | 8 |
| `wide`, `final_descriptor`, `prefix3` | 6 |

All 18 predictions fail. As a post-capture check, subtract the center
identified by each zero and round to FP16 ties away. Search ±8 FP16
encodings around the reciprocal population standard deviation using
only channels 65 and 66. The unique scales are `0x24d4` for rows 0–15
and `0x24ee` for 16–31. Both direct and extended product rounding match
all words, including the 22,432 outside the probe and calibration channels.
The center and scale are inferred from final outputs. This does not
expose a standalone mean or establish the Whisper reduction order.

##### GPT-2 four-group reduction orders

`python3 -m silicon.layernorm_groups` verifies the pinned capture and
reports predicted positions and mismatching rows for every tied leader.
The archived inputs alone supply the predicted centers. The 32 measured
positions comprise 16 permutations and their sign mirrors.

Task 0 encodes `0x400c0` with source strides 384 and 1,536 bytes. Test
four contiguous 192-channel groups and an interleaved control. Combine
the four groups before the eight-input tree, after forming 24 partials
per group, or after finishing each group. Within groups, test strides
1, 2, 4, 8 and 24 and either wide addition or 1, 3, 6 or 12 interleaved
accumulators at 11, 12 or 24 significant bits. Across groups, test wide
addition, three pairings and both serial directions, including widening
only the last addition to 24 bits. Apply FP32 `0x3aaaaaab` and round
to FP16 with ties away.

| Best of 10,140 configurations | Groups first | After eight-input tree | Groups last |
|---|---:|---:|---:|
| Contiguous | 20/32 | 18/32 | 18/32 |
| Interleaved | 20/32 | 20/32 | 18/32 |

Three configurations tie at 20/32. All three predict channel 33 on row
0 instead of 31 and miss row 6 and both mirrors. These are exploratory
fits to the same capture. No tested configuration reproduces it.

An order-independent check enumerates all 31,744 finite nonnegative
FP16 encodings as possible totals (negative totals follow by symmetry).
With the descriptor multiplier, no such total reaches `1.501953125`,
the center magnitude at channel 34 on 12 rows. Totals 1153 and 1154
give channels 33 and 35. The neighboring FP16 reciprocal controls
`0x1555` and `0x1556` instead miss channels 31 and 32 respectively.
This excludes storing one FP16 total followed by any of those three
fixed multipliers under the tested rounding rules. Scaling partials
or retaining additional precision through scaling remains possible.

##### GPT-2 scaling before the four-group merge

`python3 -m silicon.layernorm_scaling` applies the reciprocal once per
operand immediately before combining the four groups. It tests the same
10,140 orders with the FP32 descriptor reciprocal and its two neighboring
FP16 controls, each with FP16 ties-away, FP32 nearest-even or binary64
products. All 91,260 configurations ran on rows 0 and 6 first, then on
all 32 positions with an assertion that both predictions stayed unchanged.

| Best matches out of 32 | Scale raw inputs | Scale eight-input partials | Scale group totals |
|---|---:|---:|---:|
| Descriptor `0x3aaaaaab` | 20 | 24 | 20 |
| Lower `0x1555` | 20 | 20 | 20 |
| Upper `0x1556` | 24 | 20 | 20 |

Only 791 configurations matched both priority rows, 24,876 matched
one and 65,593 matched neither. The best matching both scored 20/32,
with seven matches on the first eight permutations but three on the
second eight. Restricting to the descriptor reciprocal left 253 matching
both and a maximum of 18/32.

Two configurations reached 24/32, six per eight-row set including sign
mirrors. Both correctly predicted channel 32 on row 6. On row 0, where
the measured zero is at 31, they predicted 32 and 34 respectively:

* Contiguous groups, upper reciprocal, FP16 products before any addition,
  `(0+1)+(2+3)` at 12 bits, stride 2, twelve 12-bit accumulators.
* Interleaved groups, stride 8, FP32 descriptor products after the
  eight-input tree, reverse serial group merge at 11 bits with the last
  addition at 24 bits, then one 12-bit accumulator.

An independent scalar implementation reproduces the two prediction
vectors. These are exploratory fits on 16 permutations and their mirrors.
Neither reproduces the capture or establishes reciprocal placement.

##### GPT-2 single-swap capture

`python3 -m silicon.layernorm_swaps` regenerates the frozen input and
prediction plan (`5c2d770dcaff3e1c084c06795d33819b51c8091cab3657be1d40da3917007052`).
Seeds 501–504 each supply a fresh baseline, three swaps between channels
192 apart, three 32 apart and one control swap. The first set exchanges
operands of a commutative pair in the contiguous leader; the second
does so in the interleaved leader. Each swap was selected to change
the other leader's predicted center. Neither predicts a control shift.
The first 65 channels, row mean and variance are unchanged within a set.

The [physical archive](../silicon/m1_layernorm_swaps.npz) passed the
original fixture, command, request, bootstrap and constant checks. Both
fills agreed on all 24,576 words (output SHA-256
`81409032540a029fff9718f1d6eaae7a9f76d8748f0ce5b081d81ca965fe7c23`).
Verify offline with:

```sh
python3 -m silicon.layernorm_capture silicon/m1_layernorm_swaps.npz --swaps
```

Four swaps moved the zero channel by one position. After undoing the
swap on output, all other 24 rows matched their baselines bitwise,
including all four controls. Row and channel indices start at zero.

| Row | Channels exchanged | Zero channel | Changed words | Leader predicting invariance |
|---|---|---|---:|---|
| 4 | 99, 131 | 33 → 34 | 96 | Interleaved |
| 21 | 100, 132 | 30 → 31 | 95 | Interleaved |
| 22 | 106, 138 | 30 → 31 | 95 | Interleaved |
| 26 | 420, 612 | 33 → 34 | 104 | Contiguous |

The contiguous leader matched 8/32 positions and 17/28 signed shifts;
the interleaved leader matched 9/32 and 13/28. Both specific models
fail. These witnesses exclude direct commutative pairing of each listed
pair before any position-dependent processing, assuming identical row
execution. They do not rule out either memory layout in general.

With centers inferred from zeros and scales fitted to channels 65 and
66, the extended product model matches every word. Direct rounding misses
16 words in rows 16–23. These repeat two signed products: the inferred
scale `0x24bb` times `±3/1024` gives `±908.25` subnormal steps. Hardware
returns magnitude 909, consistent with rounding to 908.5 then 909.
This concerns the normalized output with identity gain and zero bias.

##### Joint GPT-2 reduction rejection

`python3 -m silicon.layernorm_joint > build/layernorm-joint.json` verifies
both dual-fill archives and checks 10,140 post-merge and 91,260 pre-merge
scaling configurations. A swap within a direct commutative pair must leave
the result unchanged under these models. This excludes 13,910 configurations
before joint scoring. The replay also checks this invariance numerically.

Of the remaining 87,490 configurations, 220 predict a change on all four
witnesses. Only 14 predict all four signed center differences exactly
(including the negative ladder on row 26). Those 14 match at most two of
the four absolute witness centers and at most 29/64 positions across
the two archives. Even the best absolute score among all structurally
eligible configurations is 40/64. Counts include sign mirrors.

The following short test also rejects the entire family directly, without
structural pruning. Each row is compared with its own eight-row baseline.

| Swap row | Baseline | Measured zero-channel shift | Configurations left |
|---|---|---:|---:|
| 4 | 0 | +1 | 4,863 |
| 21 | 16 | +1 | 705 |
| 22 | 16 | +1 | 210 |
| 26 | 24 | +1 | 14 |
| 3 | 0 | 0 | 13 |
| 5 | 0 | 0 | 2 |
| 6 | 0 | 0 | 0 |

Given the four changed rows, no two unchanged rows suffice to reject
all 14. This seven-comparison test is specific to the enumerated family.
It does not identify the hardware grouping or measure a standalone mean.

##### GPT-2 partial reduction boundaries

`python3 -m silicon.layernorm_boundaries > build/layernorm-boundaries.json`
tests a different order: restart reduction within each tile of a
192-channel group, merge corresponding tiles across the four groups,
then sum the merged tiles in binary64. For widths 16, 24, 32, 48, 64
and 96, every possible leading zero count below the width was tested.
Zero padding at both edges keeps each operand exactly once within its
own group. The search covers contiguous and interleaved groups, adjacent
and interleaved octets within a tile, and forward and reverse accumulation
of octet partials at 11, 12 or 24 significant bits. Two-partial sums
need only one direction. The 26 four-group merge variants use the
descriptor reciprocal either on each tile before merging (FP16 or FP32
product) or on the final total (FP32).

Of 509,184 configurations, the seven signed comparisons above left
22,561 → 1,893 → 728 → 65 → 40 → 22 → 16. All 16 were replayed on
both full archives. An independent scalar implementation reproduced
their 1,024 predicted FP16 center words. The report indexes original
rows 0–31 and swap rows 32–63 in `misses`; `failed_controls` uses
the swap archive's own row indices.

The strongest finalist uses contiguous groups, 24-channel tiles with
one leading zero, interleaved octets, forward 12-bit accumulation,
`(0+2)+(1+3)` at 12 bits and final scaling. It matches 26/28 shifts
but only 8/32 original and 22/32 swap centers. No finalist matches
original row 0 (zero channel 31), its sign mirror, or swap rows 16–23.
Thus one absolute center after the seven shifts rejects this family.
Using shifts alone, four additional unchanged swaps (2, 23, 27, 29)
reject the finalists; no three suffice given the original seven.
These results constrain the tested tree and tile rules only.

##### Alternative GPT-2 octet trees

`python3 -m silicon.layernorm_trees > build/layernorm-trees.json` keeps
the boundary search above and changes only the eight-input reduction.
For each balanced tree the three digits give the XOR distances between
paired lanes at successive levels. For example `214` pairs 0 with 2
and 1 with 3, combines those results, then merges the two halves.
All six permutations of 1, 2 and 4 and both serial directions round
each addition to 11 significant bits with ties away.

| Filter | Configurations remaining |
|---|---:|
| Eight trees × 509,184 | 4,073,472 |
| Original row 0 absolute center | 158,116 |
| Signed shifts on swap rows 4, 21, 22, 26 | 27 |
| Unchanged swap rows 3, 5, 6 | 9 |
| All 64 centers | 0 |

All nine finalists used contiguous groups and interleaved octets.
The best absolute score was 14/32 original and 19/32 swap centers
(`214`, width 32, offset 20, reverse 11-bit accumulation, FP16
scaling before the `02_11_11` merge). A different finalist matched
25/28 shifts. All nine missed original rows 4 and 12 and swap rows
19 and 20. Original row 4 therefore suffices after the first eight
comparisons. These counts include equivalent predictions. The search
does not exhaust arbitrary trees or establish descriptor semantics.

##### Sparse GPT-2 cancellation

```sh
python3 -m silicon.layernorm_capture silicon/m1_layernorm_sparse.npz --sparse stride
python3 -m silicon.layernorm_capture silicon/m1_layernorm_folded.npz --sparse folded
```

Both T8103 replays passed the original fixture bitwise and retained the
same request, command, bootstrap and constants. Destination fills agreed
on 24,576 FP16 words per archive. Each row contains +64, −64 and a
residual of magnitude 1/64. The 765 zero-input channels in each row
all returned the same word, either `0x0000` or `0x8068` (−104 subnormal
steps). With identity affine parameters, the latter indicates a positive
center. A zero response is scored as zero; this readout cannot exclude
an intermediate too small to register at the output.

The [stride sweep](../silicon/m1_layernorm_sparse.npz) uses the descriptor's
384-byte and 1,536-byte strides (192 and 768 FP16 channels). Rows 0–27
put +64 at channel 192 and −64 at 767. The positive residual disappeared
at offset −1, offsets 1–7, and offsets 191, 192 and 384. It survived at
every sampled offset from 8 through 128. Four controls move the cancelling
pair, probe channel 766 or reverse the residual sign. Of 21 frozen
predictions, contiguous eight-channel sums rounded to FP16 and merged
widely scored highest (27/32), missing rows 0, 25, 26, 27 and 31.

Summing corresponding channels across four groups in binary64 before
applying the axis-2 octet tree matched 32/32 retrospectively. The
[follow-up](../silicon/m1_layernorm_folded.npz) froze that prediction
before replay. It put +64 at 192, −64 at 384 + k and +1/64 at 576 + d.

| k | Predicted surviving d | Measured surviving d |
|---|---|---|
| 0 | 0–7 | 6, 7 |
| 1 | 0–7 | 6, 7 |
| 3 | 6, 7 | 6, 7 |
| 7 | none | 6, 7 |

The proposed order matched 18/32 signs. The three controls predicting
uniform survival matched 8/32 each. The six-plus-two split is specific
to these placements. The two archives constrain the order of additions
without establishing native octet grouping or exposing a standalone mean.

##### Sparse anchor rotation and group exchange

```sh
python3 -m silicon.layernorm_capture silicon/m1_layernorm_rotated.npz --sparse rotated
python3 -m silicon.layernorm_capture silicon/m1_layernorm_translated.npz --sparse translated
```

Both M1 captures passed the original fixture, request and mapped payload
checks. The two fills agreed on 49,152 output words across the captures.
In each row all 765 zero-input outputs had the same bits: `0x8068` for
detected positive residuals or `0x0000` otherwise. Group indices start
at zero and each group spans 192 channels. Sweep the +1/64 residual at
channel `base + d` for `d = 0…7` with the other two operands as follows:

| Capture | +64 | −64 | Residual base | Detected d |
|---|---:|---:|---:|---|
| Rotated | 199 | 384 | 576 | 6, 7 |
| Rotated | 384 | 199 | 576 | 6, 7 |
| Rotated | 583 | 384 | 192 | none |
| Rotated | 199 | 576 | 384 | none |
| Translated | 199 | 384 | 0 | none |
| Translated | 7 | 384 | 576 | 6, 7 |
| Translated | 207 | 392 | 584 | 6, 7 |
| Translated | 383 | 568 | 760 | 6, 7 |

The [rotation](../silicon/m1_layernorm_rotated.npz) rejected all seven
frozen predictions. Fixed lanes 6 and 7 scored 28/32, rotating with
the positive anchor scored 26/32, and exchanging the two large operands'
signs left the response unchanged. Moving the residual out of group 3
removed the detectable response even at lanes 6 and 7.

The [translation](../silicon/m1_layernorm_translated.npz) tested the
precommitted rule `residual_channel >= 576 and residual_channel % 8 >= 6`.
It predicted 32/32 signs, including the sweeps at the second and last
octets. The other four predictions scored 26–30/32. The rule also fits
the earlier folded and rotated captures retrospectively (64/64).
This result concerns aligned octets with three distinct groups, one
small positive operand and two cancelling large operands. It does not
establish a general summation order or cover the unaligned stride sweep.

##### Sparse octet boundary crossing

```sh
python3 -m silicon.layernorm_capture silicon/m1_layernorm_crossing.npz --sparse crossing
```

The [crossing archive](../silicon/m1_layernorm_crossing.npz) moves one
operand by eight channels from translated rows 16–23, keeping its lane
and 192-channel group unchanged. The reference has +64 at 207, −64
at 392 and +1/64 at 584 + d for d = 0…7. All three share local octet
index `(channel % 192) // 8 = 1`. The reference detects only d = 6, 7.

| Rows | Operand moved | Local octets (+64, −64, residual) | Detected d |
|---|---|---|---|
| 0–7 | +64 forward | 2, 1, 1 | none |
| 8–15 | −64 forward | 1, 2, 1 | none |
| 16–23 | Residual forward | 1, 1, 2 | 0–7 |
| 24–31 | Residual backward | 1, 1, 0 | 0–7 |

The nine predictions and inputs were frozen before replay (SHA-256
`362527279baf9d9f37c92978ffcec541c48f976d7eaca78f5b69e08b96dbc1bb`).
The original fixture and request checks passed and both fills agreed
across 24,576 words. Only `isolated` matched all 32 signs: the residual
was detectable when its local octet differed from both large operands.
The fixed lane rule matched 16/32. Isolation alone fails on the aligned
reference. This experiment establishes dependence on relative alignment
for these positions; it does not determine the internal reduction order.

As a post-capture check, using zero or FP16-rounded `1/(64×768)` for
the center according to isolation, FP16-rounded reciprocal standard
deviation from the input population variance plus epsilon, and extended
product rounding reproduces all 24,576 output words without a fitted
gain. The center and gain remain inferred.

##### Three distinct local octets

```sh
python3 -m silicon.layernorm_capture silicon/m1_layernorm_distinct.npz --sparse distinct
python3 -m silicon.layernorm_capture silicon/m1_layernorm_precision.npz --sparse precision
```

Both guarded M1 captures passed the original fixture bitwise and retained
the request and mapped payloads. Both destination fills agreed over all
49,152 output words. Place +64, −64 and a positive residual at channels
`199 + 8p`, `384 + 8n` and `576 + 8r` respectively. Each occupies a
different local octet. The group and lane of each operand stay fixed.

The [order sweep](../silicon/m1_layernorm_distinct.npz) uses all six
permutations of each of `(0,1,2)`, `(1,2,3)`, `(3,4,8)`, `(7,8,16)`
and `(0,12,23)`, followed by `(21,22,23)` and `(17,22,23)`.
The residual `1/64` survived in all 32 rows: every zero-input channel
returned `0x8068`. The frozen sign predictions scored as follows.

| Merge of the 24 local octet totals | Matches / 32 |
|---|---:|
| Wide sum | 32 |
| FP16 serial forward / reverse | 12 / 10 |
| FP16 adjacent pairs / paired halves | 10 / 10 |
| FP16 interleaved accumulators, then wide sum (2, 3, 4, 6, 8, 12 lanes) | 10, 23, 20, 27, 28, 28 |

The [precision sweep](../silicon/m1_layernorm_precision.npz) uses
`(p,n,r)` = `(0,1,2)`, `(1,2,0)`, `(2,1,0)` and `(1,0,2)`.
Each set sweeps the residual from `2^-6` through `2^-13`. In every set
the zero-input channels returned negative subnormals of magnitude
104, 52, 26, 13, 6, 3, 2 and 1 FP16 subnormal steps. Both serial
directions at 19 or 20 significant bits and the wide sum matched all
32 frozen signs. At 18 bits each direction matched 30/32.

Post-capture reconstruction uses the same input-derived gain and
extended product rule as the crossing experiment. At 19 bits, adding
`2^-13` to +64 is a tie. Rounding away leaves `2^-12` after cancellation.
The predicted response is two steps instead of one on all 765 blank
channels of row 15 (forward) or 31 (reverse). Only 20 bits among the
tested 12–20 bit ties-away serial models reproduces every output word
in both directions. The wide sum also reproduces all 49,152 words.
This constrains those models given the assumed output arithmetic.
It does not identify a physical accumulator width or distinguish a
wider serial accumulator from an exact tree on these inputs.

##### Multiple residuals in distinct octets

```sh
python3 -m silicon.layernorm_capture silicon/m1_layernorm_multiple.npz --sparse multiple
python3 -m silicon.layernorm_capture silicon/m1_layernorm_multiple_bias.npz --sparse multiple_bias
```

Both guarded M1 captures passed the original fixture and preserved the
request and mapped payloads. Fills agreed bitwise on 49,152 words.
Each row occupies all 24 local octets once: +64 at `199 + 8p`, −64
at `384 + 8n`, and equal positive residuals at `576 + 8j` for the
other 22 indices. Both archives include full predictions frozen before
their respective submissions. The model uses the input-derived gain,
FP16 center and subtraction, and extended product rounding as above.

The [power sweep](../silicon/m1_layernorm_multiple.npz) uses `(p,n)`
= `(0,23)`, `(23,0)`, `(0,1)`, `(22,23)` with residuals `2^-13`
through `2^-20` in each set. The wide sum matched numerically but
predicted −0 where hardware returned +0 at all 744 zero-input channels
in rows 6, 14, 22 and 30. This prediction stopped at the product.

The [follow-up](../silicon/m1_layernorm_multiple_bias.npz) includes
addition of +0 in the prediction. Hardware bias remained +0 throughout.
Use `(0,22)`, `(22,0)`, `(1,23)`, `(23,1)` and residuals
`[1,2,3,4,5,6,7,9] × 2^-20`. At `3 × 2^-20`, blank channels return
`0x0000` with +64 earlier and `0x8001` with −64 earlier in both
placements. These rows have identical mathematical sums and variances.

| Model | Power sweep numerical errors | Follow-up bit errors |
|---|---:|---:|
| Wide | 0 | 1,488 |
| Forward 20 significant bits, ties away | 6,960 | 16,984 |
| Reverse 20 significant bits, ties away | 7,682 | 16,984 |
| Forward 24 significant bits, ties away | 66 | 264 |
| Reverse 24 significant bits, ties away | 66 | 3,240 |

Forward 24-bit accumulation matched all 23,808 blank channels in the
follow-up. Its 264 errors are all 22 residuals on 12 rows. No frozen
model matches every bit. The two 20-bit serial rules fail under this
reconstruction. The measurements leave both the internal merge and
the arithmetic on small normalized values unresolved.

##### Joint blank and residual center constraints

`python3 -m silicon.layernorm_centers > build/layernorm-centers.json`
verifies the two multiple-residual archives and enumerates every finite
FP16 center, collapsing signed zeros after the final +0 bias. The fixed
input-derived gain is `0.30615234375`. For every accepted center, FP16
subtraction preserves ±64 and the corresponding measured outputs equal
±64 times this gain. The power-of-two product is exact at this magnitude.

Filter candidates by the 744 blank outputs, then by the 22 equal residual
outputs. Every retained center reproduces all 768 words of its row.
Direct and extended product rounding admit identical sets. Ten rows
have unique centers (four power, six follow-up); the other 54 admit two
or three. Reported center values are in units of `2^-24`.

| Follow-up rows | Forward 24-bit center | Compatible centers |
|---|---:|---|
| 1, 2, 9, 17, 18, 25 | 0 | 1 |
| 3, 4, 19, 20 | 4 | 2 or 3 |
| 13, 29 | 2 | 3 or 4 |

These 12 incompatible centers account for all 264 errors. On the power
sweep rows 5, 6 and 14 account for 66 numerical errors. The residual
subtractions are exact for the blank-compatible FP16 centers. At the
forward model's FP16 centers, switching subtraction among ties-away,
ties-even and binary64 and testing both product rules leaves the counts
unchanged. Even retaining the unrounded quotient and subtracting widely
leaves at least 242 follow-up errors. Under this gain and output model,
the forward merge's predicted centers need correction. The experiment
does not distinguish the two product rules or directly measure a center.

An exploratory search sums consecutive blocks of 1–12 octets exactly,
testing every starting offset with zero padding, then merges the blocks
in either direction at 20–27 significant bits, ties away. Of 1,248
configurations, 48 satisfy the center sets and reproduce all 49,152
multiple-residual words. All 48 also reproduce the 49,152 words of the
earlier distinct and precision captures. Five run forward and 43 backward.
These correlated sparse probes leave the physical grouping ambiguous.

##### Irregular signed residuals

`python3 -m silicon.layernorm_irregular > build/layernorm-irregular.json`
reconstructs the 48 models from the four earlier archives and verifies
the [new M1 capture](../silicon/m1_layernorm_irregular.npz). Select
32 rows from 8,192 seeded candidates by favoring model pairs separated
on the fewest rows so far. Each row retains one operand per local octet:
+64 and −64 at two distinct indices and 22 signed residuals with
magnitudes 1–512 FP16 subnormal steps. All 1,128 model pairs differ on
at least eight rows after output rounding. An independent integer test
reproduces the 1,536 predicted centers.

Both Python environments reproduced the frozen input, model, center
and full-output hash before submission:
`8e59eadb7870c868e5c42cfff5f3e19ab79939aee6e676eecf25f317e40d2e47`.
The original fixture passed bitwise, request and mapped payload checks
passed, and the two fills agreed on all 24,576 words (output SHA-256
`e8641e5373515919734895200d6b12115a3e658faa9ca44f789377b94a786d05`).

All 48 configurations failed. Rows 0, 8 and 29 suffice to reject them;
no two rows suffice. The fewest word errors were 1,558 (1,488 blank
and 70 residual) for reverse 23-bit accumulation with width 9 and
offset 8. The most complete rows matched by any model were 22/32.
The verifier reports every model's error count and failing rows.

After capture, enumerate finite FP16 centers using the input-derived
gain, FP16 subtraction and final +0 bias. Extended product rounding
admits exactly one numerical center in every row and reproduces every
word. Direct rounding admits an exact center on only 16 rows and misses
at least 21 words across the archive. These inferred centers constrain
future reduction predictions under the stated arithmetic assumptions;
they were obtained from the measured outputs, not independently captured.

##### Interleaved octet accumulation

`python3 -m silicon.layernorm_interleaved` verifies the irregular,
multiple, multiple_bias, distinct and precision captures. Each has at
most one nonzero operand per local octet. Assign octet `j` to lane
`j % L` for 2–12 lanes, pad missing terms with zero, and accumulate
in either direction at 20–27 significant bits with ties away or in
FP32 with ties to even. For two terms only one direction is needed.
Combine lanes widely or rotate the starting lane in either direction
and test serial sums, adjacent pairs and paired halves. Rounded merges
use the lane precision, 24 bits with ties away, or FP32.

The 20,389 configurations produced 10,772 distinct numerical center
vectors across the 160 rows. Score each predicted center by the number
of mismatching FP16 words after subtraction, extended product rounding
and +0 bias. The verifier counts repeated input/output pairs with their
multiplicities and checks each reported leader against all 122,880 words.
Complete irregular row matches also agree with the 32 inferred centers.

| Selection | Irregular rows | Earlier rows | Wrong words |
|---|---:|---:|---:|
| Most complete rows | 24/32 | 126/128 | 2,294 |
| Fewest wrong words | 20/32 | 124/128 | 169 |
| Most irregular rows | 26/32 | 121/128 | 3,133 |
| Most irregular rows given exact earlier captures | 21/32 | 128/128 | 1,557 |

Three configurations match 150/160 rows. Five tie at 169 wrong words.
One of the latter accumulates even and odd octets separately in forward
order at 24 bits and combines the two totals widely. An independent
integer replay confirms its 169 errors, all on small residual channels
across 16 rows. It matches every blank and large-operand output.

Irregular rows 3, 14 and 28 reject all 604 configurations that match
the earlier captures. Rows 0, 5, 11, 22, 23 and 28 reject the entire
search even without the earlier captures. These are minimum subset
sizes for the respective pools. This excludes the tested orders under
the stated normalization model; it leaves other lane assignments and
rounding rules open.

##### Two-lane rounding and assignment search

`python3 -m silicon.layernorm_lanes` checks the same five archives.
Require exact bits on every zero-input and ±64 channel (120,704 words).
Compare the other 2,176 words to both hardware and the previous
even/odd baseline. Its 169 mistakes were all on small residuals.

Assign each of 24 octets by parity of selected bits of a cyclically
shifted index, or by alternating contiguous blocks of width 2–12.
Deduplicate assignments up to lane exchange. Test both traversal
directions, 22–26 significant bits, a wide or same-precision final
merge, and FP16 center ties away or even. Accumulation uses truncation
or nearest rounding with ties away, even, toward zero, toward positive
infinity or toward negative infinity. A direction for ties affects
only exact halfway cases.

Of 65,280 configurations on 272 assignments, 44 passed the required
channel checks. They used eight assignments and 16 arithmetic variants.
Moving one or two octets between lanes from those assignments gave
2,370 additional distinct assignments. Testing the 16 variants on
these added 37,920 configurations. In total 2,048 passed the channel
checks and none matched all five archives.

| Selection | Baseline errors fixed | New errors | Remaining |
|---|---:|---:|---:|
| Fewest errors | 160 | 41 | 50 |
| Preserve every previously correct word | 110 | 0 | 59 |

One 50-error fit uses parity of index bits 0, 1 and 3, switching lanes
at indices 7 and 22. Traverse backwards with 25 significant bits,
ties away, including the final merge; round the center to FP16 ties
even. Independent integer replay confirms all errors are confined to
irregular rows 6, 22, 24, 26, 28 and 29. The 59-error fit exchanges
indices 16 and 23 from even/odd assignment and uses forward 24-bit
nearest rounding with ties toward positive infinity, including the
merge, then FP16 center ties away. These are exploratory fits to the
same captures. The index exceptions have no independent hardware support.

##### Exhaustive binary octet assignments

```sh
mkdir -p build
c++ -std=c++17 -O3 silicon/layernorm_binary.cpp -o build/layernorm-binary
python3 -m silicon.layernorm_binary > build/layernorm-binary.json
```

For each of the 16 arithmetic variants surviving the local search,
consider all `2^23` binary partitions of the 24 octets up to exchanging
lane names, including the one-lane case. The C++ screen tabulates every
subset sum in traversal order using integer units of `2^-24`. Each mask
pairs with its complement. The four accumulator rules are forward 24-bit
nearest with ties away or toward positive infinity, and reverse 25-bit
nearest with ties away or toward negative infinity. Each uses FP16 center
ties away or even, with a wide or same-precision lane merge.

The two final merges agree exactly on these inputs. The absolute small
terms sum to at most `2^18` units per row, and each of 24 additions
contributes at most 64 units of rounding error. After cancellation the
integer sum fits both precisions. The JSON gives results once per pair
of equivalent merges and counts both variants in the totals.

| Filter | Assignment and arithmetic combinations |
|---|---:|
| Initial | 134,217,728 |
| Match irregular centers 6, 22, 24, 26, 28, 29 | 336,884 |
| Also match all 120,704 blank and large outputs | 1,960 |
| Match all 32 irregular centers | 0 |
| Match all five captures | 0 |

Python replays every six-row survivor across all 160 rows, using the
per-center word error table. Among survivors preserving all blank and
large outputs, mask `0x41aade` (bit j selects the lane for octet j)
misses 19 words on irregular rows 5, 10 and 18. It uses forward 24-bit
accumulation with ties toward positive infinity and FP16 center ties
away. A separate integer replay verifies these errors. This minimum
is conditional on the filters; discarded masks were not ranked by
total errors. Those three rows alone leave 20 of the 1,960 combinations.
The rejection applies to fixed binary assignments under these arithmetic
and normalization assumptions.

##### Paired residual rounding probes

```sh
python3 -m silicon.layernorm_pairs > build/layernorm-pairs.json
```

Both guarded T8103 captures passed the original fixture bitwise,
preserved the request and mapped payloads, and agreed across fills
on all 49,152 output words. Each archive includes its predictions
frozen before submission. All small quantities below are in units of
`2^-24`. The readout uses the output at the 48-unit input because
the blank outputs cannot distinguish centers of zero and one unit.
With the input-derived gain these centers predict 15 and 14 output
units respectively. A 15 also admits a center of −1 under the model.

**[Paired sweep](../silicon/m1_layernorm_pairs.npz).** Put +64 and
−64 at local octet indices 0 and 22. Place two 48-unit operands at
`j, j+1` for `j = 3…18`, plus 320 units at 23. Mirror all indices
about the midpoint for rows 16–31. At +64 the 24-bit spacing is 128
units. Adding 48 twice separately loses both, while adding 96 once
adds 128. After cancellation, the 320-unit offset puts these two
totals on opposite sides of the 384-unit center rounding threshold.

All 49 frozen predictions were distinct. Test an exact sum or exact
consecutive blocks of 1, 2, 3, 4, 6 or 8 octets with every starting
offset, then forward or reverse 24-bit serial addition with ties away.
Both 48-unit channels returned 15 on rows 0–4 and 16–19, and 14
elsewhere. Individual forward and reverse rounding missed 30 and 34
words respectively. The best frozen score still missed 18 words.

**[Region sweep](../silicon/m1_layernorm_regions.npz).** Move a single
48-unit probe across indices `0,6,7,8,15,16,17,23`. Change the offset to
352 units. Each triple lists the indices of +64, −64 and the offset.

| Triple | Probe indices returning 15 (all others return 14) |
|---|---|
| 3, 21, 12 | none |
| 10, 2, 22 | 8, 15 |
| 13, 21, 3 | none |
| 20, 2, 11 | 16, 17, 23 |

The 17 frozen controls included a wide sum, rules based on sharing a
region with either large operand, and serial accumulation within
regions followed by a wide merge. None matched; the minimum was 10
wrong words. Sharing an eight-octet region with +64 alone does not
explain the first and third sweeps.

After capture, test all eight serial direction choices within three
eight-octet regions and all three first pairings of the region totals.
Round each addition to 24 significant bits, ties away. Two orders fit
both new captures: first region forward, last reverse, middle either
way, merging `(0+1)+2`. Both fail the irregular, multiple and
multiple_bias captures, including 1,576 errors each on multiple_bias.
The seven-archive comparison rejects all 24 exploratory orders.

##### Regional tree and independent M1 replay

```sh
python3 -m silicon.layernorm_regional > build/layernorm-regional.json
python3 -m silicon.layernorm_capture silicon/m1_layernorm_regional.npz --sparse regional
```

**Scope.** Each local octet has at most one nonzero operand across the
four 192-channel groups. Channel `c` belongs to local octet `(c % 192) // 8`.
The 24 octet values split into consecutive regions 0–7, 8–15 and 16–23.
The measured graph uses the original GPT-2 LayerNorm program, gain one
and bias zero. The native mean itself remains unobserved.

One tree reproduces all eight archives within the tested family. Let
`a + b` below mean addition rounded to 24 significant bits, ties away.
For each region, number its octets locally from 0 through 7:

```text
even = ((x0 + x2) + x4) + x6
odd  = ((x1 + x3) + x5) + x7
region = even + odd
total = (region0 + region1) + region2
```

The two accumulators restart at each region. Divide the total by 768
and round to FP16 ties away. Use the same input-derived normalization
gain, FP16 subtraction, extended product and +0 bias as before. These
inputs do not test the order of additions inside an occupied octet or
determine the physical reciprocal and variance implementation.

**Search.** Allow an independent binary tree in each region. There are
135,135 trees per region after identifying exchanged children. Test
all three first pairings of regions and 20–27 significant bits, uniform
across additions. For every subset of leaves, monotone rounded addition
gives bounds by combining the extrema of every disjoint bipartition.
Measured words outside the attainable interval eliminate 23 of the
24 precision/merge choices. Only 24 bits with `(0+1)+2` remains.
Enumerate local trees and group identical regional output vectors.
At most two regions vary per row on these inputs, so pairwise checks
can prune incompatible triples. Require zero bit errors in the final
full-row lookup for each surviving triple.

| Evidence | Exact tree triples | Distinct regional vector triples | Repeated trees |
|---|---:|---:|---:|
| Seven prior archives, 172,032 words | 27,437 | 2,941 | 1 |
| Including holdout, 196,608 words | 1 | 1 | 1 |

The sole repeated tree has enumeration ID 108578. No triple of perfect
three-level trees fits. The ID is local to `silicon.layernorm_regional`.
An independent integer implementation verifies the reduction on all
256 rows and reproduces every word with the same normalization model.

**Prospective check.** From 4,096 fresh signed-residual candidates,
select the first 32 for which the repeated tree and a wide sum predict
different centers. The predicted outputs differ on every row. Both
Python environments reproduced plan SHA-256
`cd17240314859186328545829d523e7b1d5cf02149173dcfff2ebd9b8f463e35`
before submission. The [T8103 holdout](../silicon/m1_layernorm_regional.npz)
passed fixture, request and mapped payload checks. Both fills agreed
on 24,576 words. The repeated tree missed zero words; the wide sum
missed 7,657. The holdout was used to narrow the region-specific
alternatives only after checking the frozen repeated-tree prediction.

**Public evidence.** Apple's [planar reduction patent, figures 7–8](https://patents.google.com/patent/US11537864B2/en)
describes reducing work units and accumulating results across cycles,
which motivates testing a repeated tree. Its illustrative sizes do
not specify the T8103 ordering. The [ANE guide's cancellation probe](https://github.com/sbryngelson/ane-guide/blob/5af1ce4710ba550059ac65e5bdaa1479717942d5/part-1-machine/03-numerics.md)
uses matmul against ones. Its reported grouping cannot be transferred
directly to this planar reduction. The [H13 width-64 compiler record](https://github.com/joshuaswarren/mil-hwx-compiler/blob/2d0814fec2ea808680cea1ba76f3b68c216c9116/research/oracles/h13/reduce_probe_sum_ax3_1x1x1x64.json)
provides descriptors but no independent hardware output for that task.

##### Within-octet overlap and external grouping hypotheses

`python3 -m silicon.layernorm_local` fixes the regional arithmetic and
tests the five earlier stride, folded, rotated, translated and crossing
archives. Each local octet receives 32 potential inputs: eight lanes
from each of four 192-channel groups, ordered by group then lane.

Two references suggest distinct experiments:

* [AArch64-Explore-ANE, volume 7](https://github.com/allbilly/AArch64-Explore-ANE/blob/6b26963e23a844b3d6cdc6fd2c5d94a3ba3bd7da/vol7_ANE.md#L5275-L5329)
  describes a planar reduction tree and register 508. Its 8×8 work
  unit and pipeline are explicitly an interpretation of patent figures.
  Test a balanced pairwise tree on the 32 local inputs with FP16
  ties-away rounding at each level.
* [ANE guide, chapter 20](https://github.com/sbryngelson/ane-guide/blob/5af1ce4710ba550059ac65e5bdaa1479717942d5/part-6-silicon/20-datapath-mac.md#radix-4-reduction-and-wide-accumulator)
  reports FP16-rounded groups of four entering a wide accumulator for
  the MAC path. Test summing groups of four exactly, rounding each
  subtotal to FP16 and summing the eight results widely.

For each experiment, permute the three lane and two group address bits
in all 120 orders. Some permutations are equivalent. The balanced
models miss at least 18 of 160 rows, and groups of four miss at least
85. These tests concern transfer to this LayerNorm graph; they do not
evaluate the original MAC measurements. Two contiguous serial FP16
chains followed by a rounded addition miss at least 26 rows across
all 31 splits.

**Exploratory fit.** Test all 465 positive three-way contiguous splits
of the 32 inputs. Sum each segment widely, then round to FP16. Combine
the first two subtotals, then add the third, rounding each addition to
FP16 ties away. Only lengths **16, 14, 2** match every one of the
122,880 overlap words. This split was motivated by the measured group 3
lane 6/7 effect. The captures contain only three nonzero operands per
row and cannot identify the full tree inside either large segment.
On the dense nonzero-mean and swap archives the model predicts only
8/32 and 9/32 measured zero positions respectively. The segment
boundaries and internal rounding therefore need independent probes.

##### Local cancellation holdout

```sh
python3 -m silicon.layernorm_capture silicon/m1_layernorm_boundary.npz --sparse boundary
```

The [M1 capture](../silicon/m1_layernorm_boundary.npz) uses local octet
11 throughout. Positions are `8*group + lane`. The regional tree stays
fixed. Nine distinct full-output predictions were frozen before replay
(plan SHA-256 `22129c83f59d84c0f1b9c087b6d583b780db3f758cbd0bf4667b4f37a6cb5cfe`).
The original fixture, request and mapped payload checks passed. Both
fills agreed on all 24,576 words.

| Rows | +64, −64 positions | Residual positions | Residual | Measured blank output in units of 2⁻²⁴ |
|---|---|---|---|---|
| 0–7 | 3, 22 | 12–19 | 1/32 | −418 × 4, −209 × 4 |
| 8–15 | 18, 4 | 24–31 | 1/64 | 0 × 6, −104 × 2 |
| 16–23 | 0, 15 | 1–8 | 1/64 | 0 × 8 |
| 24–31 | 16, 29 | 17–24 | 1/64 | 0 × 8 |

At +64, adding 1/32 is an FP16 tie; at −64 it is exact. The 16/14/2
model predicts every word in the first two sweeps, including transitions
at 15/16 and 29/30. In both interior sweeps an exact segment sum would
preserve the residual after cancellation. The model misses 12,256 words
across those 16 rows. All nine predictions fail, including four nearby
splits, a wide sum and FP16-rounded blocks of 2, 4 or 8 followed by a
wide merge. The observed transitions alone cannot establish a fixed tree.

##### Nested FP16 segment trees

`python3 -m silicon.layernorm_nested` replays all six overlap archives
and the dense nonzero and swap captures with the regional tree fixed.
For each of the 16- and 14-position segments independently, pad to 16
with zeros and permute the four address bits in all 24 orders. Test
zero, one or two balanced pairwise levels followed by a forward or
reverse serial sum, plus a fully balanced tree. Round every addition
to FP16 ties away. Add the two segment totals, then add the rounded
sum of positions 30 and 31, with the same rounding.

Of 168² = 28,224 configurations (including equivalent permutations),
8,192 reproduce all 147,456 sparse words. None reproduces all 64 dense
centers inferred from output zero positions. Each center individually
has a match somewhere in the search. Only one sparse-exact configuration
reaches the overall maximum of 52: 22/32 nonzero and 30/32 swap centers.
It uses address bits `0132` (fastest first) with one pairwise level
then forward accumulation, and `1023` with two levels then reverse
accumulation. A scalar implementation independently checks these local
additions in `oracle/test_layernorm_local.py`. This retrospective score
rejects the family under the fixed reconstruction assumptions.

```sh
PYTHONPATH=~/ane python3 -B -m silicon.whisper_scratch silicon/m1_whisper_small_scratch.npz \
  --payloads ~/ane/whisper/build/pr3905-asahi-small-20261008/payloads
# Optional on the pinned Asahi setup:
python3 -B -m silicon.whisper_scratch build/small-repeat.npz --model small --capture ~/ane
```

#### GPT-2 scratch visibility

`silicon.gpt2_scratch` checked the pinned ANEForge and Orion HWX and
task-stream hashes, parsed 90 tasks across 18 chains, and resolved the
live ports against BAR addresses. Per backend:

| Program | Tasks | Additional mapped scratch |
|---|---:|---|
| Three linear bias gradients and LayerNorm beta gradient | 2 each | BAR 3, `64*N` bytes |
| LayerNorm forward, input gradient, gain gradient | 8, 12, 7 | None |
| Softmax forward and backward | 7, 3 | None |

The ten chains without scratch have `0x17800=0xc0` and zero `0x17810`
before their final task, which writes the logical output size. They
expose no separate host buffer for mean, max, rsqrt, exp or sum.
The other eight chains share two distinct task streams. Their first
task references BAR 3 and programs a 64-byte stride, but `0x17800=0xc0`
there too. The final task writes BAR 5.

The [M1 scratch archive](../silicon/m1_gpt2_scratch.npz) covers both
streams with row markers, column markers and finite encodings (all
63,488 at N=3072). After the original fixture check, the probe filled
both BAR 3 and BAR 5 with `0x55` then `0xaa`, using the existing Linux
replay and checking command and bootstrap hashes after each submit.
All 368,640 scratch word pairs retained their respective fills. No
intermediate was visible after completion. This cannot rule out transient
use during execution. No task was split or edited to expose internal data.

Both fills agreed on all 11,520 output words. The previous exact merge
missed two words, columns 2504 and 2505 of the wider finite sweep:
`±43727.99865722656` rounds to `±43728` at 24 bits and then `±43744`
at FP16 precision (`7957`, `f957`). The revised Python and RTL models
match all 55,296 dual-fill outputs across the four sum archives.

```sh
python3 -m silicon.gpt2_scratch ~/ane --audit
python3 -m silicon.gpt2_scratch silicon/m1_gpt2_scratch.npz
# Optional physical capture on the pinned Asahi setup:
~/ane/gpt2/.venv/bin/python -B -m silicon.gpt2_scratch build/scratch.npz --capture ~/ane
```

#### Independent width-64 sum traces

Use this offline path for one or more independent base-M1 captures. Keep
the three files outside the repository. No local ANE or compiler is needed.

```sh
python3 -m silicon.import_sum64 rows.json descriptor.bin placement.json \
  --reviewed-sha256 "$REVIEWED_MANIFEST_SHA256"
```

Have the reviewer inspect the original descriptor and profiler records
for a one-input native sum with ANE placement, no fallback and one
completed submission per fill. The reviewer supplies the SHA-256 of
the exact `rows.json` bytes independently. Hashes bind files to that
review; the importer cannot authenticate the operator or prove placement
from self-reported metadata.

`rows.json` has the following structure (replace placeholders; repeat
rows as needed). Hashes are lowercase SHA-256 hex. `input_hex` encodes
128 bytes in logical width order, without surface padding. Each output
encodes two bytes. For example `0054` represents FP16 word `0x5400`.
Fill the full output allocation before each run.

```json
{
  "schema":"freeane-sum64-v1", "device":"apple,t8103", "placement":"ANE",
  "op":"reduce_sum", "inputs":1, "shape":[1,1,1,64], "axis":3,
  "output_shape":[1,1,1,1], "dtype":"fp16-le",
  "descriptor_sha256":"D", "placement_sha256":"P",
  "rows":[{"input_hex":"X", "runs":[
    {"event_id":"A","input_sha256":"H","fill":85,"submissions":1,"output_hex":"Y"},
    {"event_id":"B","input_sha256":"H","fill":170,"submissions":1,"output_hex":"Z"}
  ]}]
}
```

`D` hashes the exact descriptor file, `P` hashes `placement.json`, and
`H` hashes the decoded bytes of `X`. Use unique event IDs from the trace
for `A` and `B`. Normalize the corresponding placement records as follows:

```json
{
  "schema":"freeane-placement-v1","device":"apple,t8103","descriptor_sha256":"D",
  "events":{
    "A":{"placement":"ANE","op":"reduce_sum","inputs":1,"status":"completed","input_sha256":"H","fill":85},
    "B":{"placement":"ANE","op":"reduce_sum","inputs":1,"status":"completed","input_sha256":"H","fill":170}
  }
}
```

Unmatched events, changed files and disagreement between fills fail the
import. Differences from either reference are diagnostic. For a first
capture, include 64 ones as a control and `[4096] + [1]*63` to distinguish
the paper MAC (`6c0f`) from the FP64 wide sum (`6c10`). Width 64 cannot
answer the original 1,025-element question.

#### Public reduction evidence search

Checked 2026-12-19. No independently reviewable T8103 width-64 sum
capture was found in these sources:

* [Issue #2](https://github.com/123-code/Apple-Neural-Engine/issues/2)
  had zero comments. The author reports M1 Max H13G only and offers
  `opt_probe.py` without attaching it. Their `nuschpl/Apple-Neural-Engine`
  fork and upstream shared `57c9eb1e9e86`; neither had a release containing
  the probe. The author's four public gists were unrelated.
* The [Aurora](https://github.com/aurora-silicon/mil-hwx-compiler/blob/49d3941b383b559bdb6808f816365d1e1937350f/research/oracles/h13/reduce_probe_sum_ax3_1x1x1x64.json)
  and [Joshua Warren](https://github.com/joshuaswarren/mil-hwx-compiler/blob/2d0814fec2ea808680cea1ba76f3b68c216c9116/research/oracles/h13/reduce_probe_sum_ax3_1x1x1x64.json)
  records share SHA-256 `1a5005960869c02bef0bb85d745256ab4ae59be30a7b0e3e414a7242439cd208`.
  They describe the correct graph but contain no measured scalar or runtime
  events. They count as one compiler record.
* Searched the `receipts`, `evidence`, `fixtures`, `docs`, `reports`,
  `results`, `traces` and `research/hardware` directories where present
  in Aurora's `hardware-validation`, `omarchy-ane`, `mil-hwx-compiler`,
  `omarchy-mlx` and Joshua Warren's `omarchy-ane`. Text and byte searches
  covered `reduce_sum` spelling variants, the probe name, importer schema
  prefix and width-64 ANEC/HWX digest prefixes. This does not rule out
  unlabeled compressed data. The [MLX row-sum receipt](https://github.com/aurora-silicon/omarchy-mlx/blob/358f926182befb60e52d88929c75c2500336c131/receipts/2026-10-17-row-reduce-default/README.md)
  used M2 Max Vulkan; the [H13 mask note](https://github.com/aurora-silicon/omarchy-mlx/blob/358f926182befb60e52d88929c75c2500336c131/docs/2026-09-13-h13-boolean-mask-fp16.md)
  describes a control chain without per-run ANE placement for this sum.

The [draft issue comment](issue-2-base-m1.md) requests both the original
probe and a separate base-M1 control. No results were imported.

#### Width-64 standalone reduction adapter

```sh
bash silicon/build_h13_probe.sh --export-reductions build/reduction-packages
python3 -m pytest -q oracle/test_anec_reduction.py
```

The export requires a new directory. From the repository root the tests
use the three exported ANEC packages when present and synthetic layouts
otherwise. They intercept every ioctl. The 32 KiB command allocation
holds the 504-byte task, eight alignment bytes and 16 KiB of zeros.
The bootstrap contains the first 504 bytes. Every request places 64 raw
FP16 words at the start of BAR 5, clears the rest, and fills all 16 KiB
of BAR 4 with `0x55` or `0xaa`. Only the first two output bytes hold
the logical scalar; the padded output row spans 64 bytes.

The adapter validates the pinned package digest, header, selectors,
register packets, DMA bounds and operation before device access. The
[driver gate](#driver-compatibility-gate) currently blocks
`python3 -m silicon.anec_reduction capture sum build/reduction-packages/sum.anec build/sum64.npz`
before allocation. Choose `mean` or `max`
with the corresponding package for the other operations. Inspect saved
results offline with `python3 -m silicon.anec_reduction compare build/sum64.npz`.
Both fills are saved before comparison. A fill disagreement or incorrect
lane, ones or negative-row control fails validation. Other differences
from the wide reference and the sum-only paper MAC are diagnostic.

Each operation uses 1,096 rows per fill: 64 lane impulses, eight numerical
probes and 1,024 rows spanning all FP16 encodings. The two cancellation
orders are zero-padded to width 64. This fixed-width probe cannot establish
the behavior of a native 1,025-element reduction or the three-axis corpus.
No physical execution has been verified.

#### Verilator reduction comparison

```sh
make test-reduction-rtl
python3 -m silicon.reduction compare build/reduction-rtl.json --expect paper-mac
```

The test builds `rtl/m1/mac_engine.sv` with the other `rtl/m1` sources.
The host gathers each reduction axis in logical order and packs four FP16
lanes per beat, low lane first, padding only the final beat with positive
zeros. Weights and gain are one, bias is zero and activation is bypassed.
The checker verifies `mac_valid` and `mac_last` for every beat and compares
the final `mac_result` bits. The two fills initialize host result buffers.
One pass streams continuously; the second inserts seeded input bubbles.
This tests arithmetic and stream boundaries. Native descriptor addressing
and device destination writes are outside the simulation.

Verilator 5.046 accepted 42,456 beats per pass. Across 240 cases, all
960 words matched `paper-mac`, with no differences between passes.
`wide-sum` differed on 402 words (134 per axis). Issue #2 returned
`0x6cff`, `0x4400`, `0x4400` (5116, 4, 4). The simulation bundle
records `source.kind=simulation`, the revision, RTL hash and simulator
version. `build/reduction-rtl-comparison.json` lists discrepancies by
case, axis and output index with expected and actual raw bits. Both files
are separate from hardware receipts. `--require-hardware` rejects the
RTL bundle.

**Adapter contract for future captures.** After reviewing a base M1
adapter and independently verifying its one-input command, layout and
ANE placement, use:

```sh
python3 -m silicon.reduction capture --adapter "$ADAPTER" --sha256 "$REVIEWED_SHA256" build/reduce-h13.json
python3 -m silicon.reduction compare build/reduce-h13.json --require-hardware --report build/reduce-h13-report.json
```

The harness checks the adapter executable hash, device-tree ID and
accelerator access and holds `~/ane.lock` for the run. The adapter must
not reacquire this lock. Each invocation reads one JSON request from
stdin (`silicon.reduction.request`): schema, op, input count, name,
axis, logical shape and byte strides, `fp16-le` input hex and SHA-256,
fill byte, initial destination hex and output shape. It must pack the
reviewed physical layout, fill the entire device destination, submit
once, and extract the four raw words in row-major order of the remaining
axes. Return one JSON object on stdout echoing `schema`, `op`, `inputs`,
`shape`, `axis`, `input_sha256`, `fill`, `output_shape`, plus:

- `device: "apple,t8103"`, `placement: "ANE"`, `submissions: 1`
- `descriptor_sha256` and `placement_sha256` for the reviewed command
  template and placement evidence, stable across fills
- `output_hex` containing exactly eight bytes, with no numeric conversion

The adapter is trusted to perform the device access. Receipt validation
checks consistency; retain the descriptor, physical stride mapping and
placement trace for independent review. `--require-hardware` rejects
simulation records. A fill disagreement or bad endpoint control fails
the check. Predictions are compared to the first fill by raw FP16 word;
use `--expect` to require a particular model. A disagreement with a
hypothesis alone does not invalidate a hardware measurement.

### Exhaustive FP16 activation probes

#### Standalone H13 ANEC loader validation

Run `bash silicon/build_h13_probe.sh --unary > build/h13-unary.json`
with the [local compiler and libane](#independent-anec-binding-check).
This checks 12 pinned unary compiler records. SiLU, tanh, GELU (`EXACT`),
exp and rsqrt (`epsilon=1e-6`) each cover `[1,C,1,1]` for C=64 and 512.
SiLU also covers `[1,1024,375]` and `[1,375,4096]`. The compiler declined
13 other `env_act` SiLU/GELU geometries as outside its unary envelope.

Both loaders agreed on input BAR 5, output BAR 4, a 628-byte bootstrap
and constants starting at byte 640 of the payload. The checker validates
the 16 kernel DMA offset/size pairs against the constants region and the
128-byte lookup table against its compiler digest. For the channel cases,
each surface spans 4,096 or 32,768 bytes. The larger SiLU surfaces span
786,432 and 3,072,000 bytes. Each case tests swapped selectors, a cleared
command NID, excess source and destination extents, and a lookup-table
offset beyond the region. All 24 host requests were intercepted and all
60 altered packages rejected. These checks do not measure numerical
outputs, physical transfers or fusion.

#### Dual-fill standalone ANEC capture

`bash silicon/build_h13_probe.sh --unary --export-unary build/activation-packages`
exports the 12 checked packages into a new directory. Run
`python3 -m pytest -q oracle/test_anec_activation.py` from the repository
root to exercise them with intercepted ioctls. In a clean checkout the
tests use synthetic packages with test-local digests.

`silicon.anec_activation` accepts only the 12 pinned SHA-256 digests.
It validates the complete selector word, packet sequence, lookup-table
bounds and both surface layouts before allocating device buffers. The
test checks every input byte, including padding, for all 65,536 patterns
per shape. It flips sign bits in a mock output and deliberately skips
the first word of every batch to verify detection of unwritten output.

**Currently blocked by the [driver gate](#driver-compatibility-gate):** `python3 -m silicon.anec_activation
capture silu_c512 build/activation-packages/unary_silu_c512.anec
build/silu-c512.npz`. The command holds
`~/ane.lock`, initializes the full BAR 4 allocation before every request
and saves both raw standalone tables before checking for disagreement.
`python3 -m silicon.anec_activation compare build/silu-c512.npz` rechecks
the file offline. The comparison uses M2 standalone tables or an FP64
rsqrt reference with epsilon 1e-6. Reference differences are diagnostic;
fill disagreement fails. This adapter has no fused command. The host tests
do not establish safe device execution or numerical parity.

#### Numerical comparisons

##### Measured M1 elementwise square

On `apple,t8103`, Linux `7.1.13+`, module `1c5abd6718070306f325c2c1d5908556eb0d2334`,
the [reviewed example](https://github.com/allbilly/ane/blob/ec00e48bb3312b5df4a63dfd2fa48a9a42334ac2/examples/elementwise.py)
ran unchanged `mul` and `sq` descriptors. Each of the three sweeps used
1,024 batches of 64 channels per destination fill (`55` and `aa` hex).
Both fills agreed across all 65,536 FP16 encodings in each sweep.
The [capture](../silicon/m1_elementwise.npz) stores one copy per pair.

```sh
python3 -m silicon.m1_elementwise silicon/m1_elementwise.npz
make test-pe-square
# Optional physical recapture on base M1 with ~/ane checked out:
python3 -m silicon.m1_elementwise build/fresh-square.npz --capture
```

`x*x` and `(x+0)²` agreed bit for bit. Against a single ties-to-even
FP16 conversion, 798 finite inputs rounded one encoding higher and
all 2,046 NaN inputs returned positive infinity. Rounding the magnitude
to 11 significant bits with ties upward, then rounding subnormals again
to the FP16 grid, reproduces every result. The independent integer
[RTL](../rtl/m1/pe_square.sv) matches the full table. This model applies
to these square operations only.

`silicon.norm_probe` reports `simulated_with_m1_square` by substituting
only this table into the half-buffer RMSNorm model. On 32 seeded rows
per width, 46, 170 and 997 square words changed at widths 192, 768 and
4096. Only width 4096 changed the rounded mean square (2 of 32 rows)
and final RMSNorm (8,192 of 131,072 words). This is a simulation of how
square rounding propagates, pending native normalization measurements.

Multiplying `x` by the saved M1 sigmoid output on the ANE differed from
host FP16 multiplication on 16,170 inputs and from M2 standalone SiLU on
36,118. This measures a composed operation with a stored intermediate.
Standalone and fused M1 SiLU still need independent captures.

##### Additional H13 compiler probes

[Apple run 50497593710](https://github.com/allbilly/Apple-Neural-Engine/actions/runs/50497593710)
at `e936bea` decoded 28 graphs. All used bindings 1/2, FP16 element
stride 2 and 64-byte aligned rows. All 18 reductions used one 504-byte
task, BARs 4/5 and zero-filled constants. Square used two 504-byte tasks,
erf and rsqrt one 628-byte task each, and softplus three tasks (628,
628, 504 bytes). These compiler reports do not establish hardware safety.
The 14 matmul graphs failed MIL validation because the compact reconstruction
header omitted Apple's FP16 type field. Archive SHA-256: `40e2e91dd904a252645b6cc1ee510886ca19ccb836a78ab335917f65bb58b236`.

[Run 50500212939](https://github.com/allbilly/Apple-Neural-Engine/actions/runs/50500212939)
at `abfc1d3` verified the corrected `<IIQQ>` header. Both compilers decoded
42/42 graphs, one H13 image each. MIL and weight hashes were checked
against the local generator. Both emitted the reference task bytes for
width-64 sum, mean and max. Verified ZIP digests:

| macOS | ANECompiler | Artifact | SHA-256 |
|---|---|---|---|
| 15.8.3 | 8.5.5 | 17315061019 | `7c939ef06afe5dae18f6c842711dfcddf7d363a13ca5ad1bb7dffb2d574e0320` |
| 26.7.3 | 9.510.0 | 17314502616 | `15f8c9f468fabb908d6a122e6c2e870f24d2f047eafe519e86366bfd760fb967` |

At both widths the plain controls emit 504 and 628 byte tasks. The latter
has the [H13 matmul configuration](https://github.com/joshuaswarren/mil-hwx-compiler/blob/6f46c6a4d1af617cb190de38f14e444a66f2448f/docs/ane/transformer-layer.md)
`0x00101c00` at `0xc804`. SiLU, tanh, exact GELU, exp and erf keep both
tasks and set the lookup bit (`0x00121c00`). The scalar weight 1 moves
from FP16 index 0 to 64; kernel DMA size at `0x1f888` grows from 64 to
192 bytes, or 8192 to 8320 at K=256. Exp also changes `0xc810` from
`0x3c00` to `0x3dc5`. This supports a retained multiply with a fused
lookup in all ten chains. BARs 4/5 swap between plain and activated
graphs; row strides remain 64 and 512 bytes for K=1 and 256 respectively.
Physical execution and intermediate precision remain unverified.

Softplus starts with the same lookup and scale as exp, then requires
additional work. Total task counts at K=1/K=256 were 5/4 on macOS 15
and 4/4 on 26. Both square graphs dropped from two tasks to one on 26.
Across all 42 candidates, tensor descriptors and constant sections matched
between versions. Task descriptors differed in ten cases: seven K=256
programs, scalar softplus and both squares. Use version-specific descriptors.

`silicon.h13_candidates` generates 42 offline graphs. The 28
standalone and reduction probes cover erf, softplus,
square and rsqrt (epsilon 0 and 1e-6) at 64 and 512 channels, plus sum,
mean and max at widths 48, 63, 65, 1023, 1024 and 1025. Compiler `87e8db1`
rejected all 28 for missing schedules. Reconstruction `6f46c6a` decoded
both squares and both epsilon 1e-6 rsqrt controls. A nonzero epsilon
changes the operation. The hosted H13 workflow collects Apple diagnostics
and decoded descriptors under `candidates/`; it never submits them.

The other 14 are two plain matmul controls and 12 matmul chains. Each
uses 64 FP16 rows and a constant identity matrix of width 1 or 256.
The scalar case tests `x @ [[1]]`. Each product feeds SiLU, tanh,
exact GELU, exp, erf or softplus. Reports include MIL and weight hashes,
control names and every decoded HWX image. Check whether the compiler
removed the identity multiply, split the graph, or emitted a fused task.
Compilation alone leaves `fusion_verified=false`.

Local `87e8db1` rejected all 14. Reconstruction `6f46c6a` decoded
64 images for the scalar control and one for width 256. It rejected the
12 chains: four unsupported chains, four unsupported programs and four
unary geometries outside its supported range. Apple's successful results
above establish that these rejections are local compiler limitations.

##### Activation controls

```sh
python3 -m silicon.activation_probe offline
python3 -m silicon.activation_probe capture relu build/relu.npz
python3 -m silicon.activation_probe capture sigmoid build/sigmoid.npz
python3 -m silicon.activation_probe compare build/sigmoid.npz
```

The offline check compares all 65,536 raw words, including signed zeros,
infinities and NaN payloads. The M2 model changes 20,479 words through
`x @ [[1]]`. All eight archived M2 fused tables match standalone lookup
at that modeled MAC output. Direct fused versus standalone differences
for SiLU, tanh, GELU, exp, erf and softplus are respectively 15,066,
16,378, 16,276, 83, 16,096 and 1,058. The M1 standalone ReLU and sigmoid
controls use reviewed Asahi examples and must match their archived M1 tables.

#### H13 activation descriptor inventory

With `build/activation-packages/unary_*.anec` from the unary reconstruction
and both `build/h13-50500212939-{15,26}.zip` compiler artifacts:

```sh
python3 -m silicon.activation_audit > build/activation-audit.json
python3 -m pytest -q oracle/test_activation_audit.py
```

The offline audit pins the files by SHA-256. It reconstructs task words
from Apple packet records, checks next pointers, sizes, termination,
kernel constant bounds and destination configuration, and records selector
order, task hashes and layouts. `arithmetic` lists `0xc800` through
`0xc810` in address order; `reduction` lists `0x4800`, `0x8800`, `0x880c`.
The 22 reports per OS include two controls and both rsqrt variants.
They contain 45 tasks on macOS 15 and 44 on 26. The 12 reconstructed
packages add one 628-byte task each, including two rsqrt controls.

| Operation | First 128 constant bytes, SHA-256 prefix | Local standalone ANECs | Apple K=1 and K=256 |
|---|---|---:|---|
| SiLU | `0d48f9b9a9` | 4 | lookup candidate |
| tanh | `f4a38468b2` | 2 | lookup candidate |
| exact GELU | `34540958c4` | 2 | lookup candidate |
| exp | `b7b6085a1e` | 2 | lookup candidate |
| erf | `664f489823` | 0 | lookup candidate |
| softplus | `b7b6085a1e` | 0 | additional tasks |
| rsqrt | `182158a2cb` | 2 | standalone controls only |

For the first five operations the entire 128-byte prefix digest agrees
between standalone and matmul implementations across inspected shapes
and OS versions. Local channel layouts have 64-byte row and plane strides.
Apple matmul tensors are `[1,1,64,K]` with 64/512-byte rows. External
bindings and internal selectors must be interpreted per stream: the local
unary packages use BAR 5 to 4, whereas Apple standalone erf selects 4,
5 and 1. A shared constant prefix does not establish equivalent rounding.

**Softplus:** standalone C=64/512 uses 628, 628, 504 bytes. The first
lookup shares exp's prefix and `0xc810=0x3dc5`. The second sets
`0xc80c=0x3c00` (FP16 one) and reads 128 bytes at constant offset 2048.
For matmul plus softplus that second lookup starts at 192 for K=1 and
133120 for K=256. The reports do not supply the raw second table.
Nonfinal Apple tasks set `0x17800=0xc0`; only the last sets `0x40000c1`
with the external tensor span. No intermediate capture follows from this.

**Rsqrt:** the complete constant sections match between epsilon zero and
`1e-6` at each channel count. The pair `(0xc804, 0xc80c)` changes from
`(0x121c0c, 0)` to `(0x121c08, 0x11)`. The latter matches the local
packages; `0x0011` is FP16-rounded `1e-6`. The arithmetic precision of the
actual epsilon addition remains unmeasured.

**Qualification:** no listed local package has an admitted driver/package
tuple. The audited set contains no matmul activation execution packages.
Apple erf and softplus standalone reports are compiler evidence only.
The six target operations still lack exhaustive standalone and physically
fused M1 tables. The real-artifact regression skips when the local inputs
are absent; synthetic chain corruption checks run independently.

#### Activation acquisition

For a future reviewed base M1 adapter:

```sh
python3 -m silicon.activation_probe capture silu build/silu.npz --adapter "$ADAPTER" --sha256 "$REVIEWED_SHA256"
```

For the six research operations the default is `--mode paired`. ReLU and
sigmoid controls remain standalone only. When the two paths are reviewed
separately, capture them independently:

```sh
python3 -m silicon.activation_probe capture silu build/silu-direct.npz --mode standalone --adapter "$DIRECT" --sha256 "$DIRECT_SHA256"
python3 -m silicon.activation_probe capture silu build/silu-fused.npz --mode fused_after_matmul --adapter "$FUSED" --sha256 "$FUSED_SHA256"
python3 -m silicon.activation_probe compare build/silu-direct.npz
python3 -m silicon.activation_probe compare build/silu-direct.npz build/silu-fused.npz
```

Single-mode archives explicitly declare their mode and geometry. `passed`
on one archive covers only its supplied tables. Two archives must provide
complementary modes for the same operation on T8103, with the exact raw
input order, fills and direct or scalar identity geometry. The report
retains each adapter digest and computes `fused_vs_raw` only when both
tables pass the fill check. Legacy paired archives and standalone controls
remain readable. A missing table in a legacy pair is an error.

The probe holds `~/ane.lock`. It invokes the executable with operation,
`standalone` or `fused_after_matmul`, and decimal fill byte (85 or 170).
Read 131,072 bytes of little-endian FP16 from stdin in ascending bit order,
initialize each device destination with the requested byte, and return
exactly 131,072 raw output bytes on stdout. Use `x @ [[1]]` before the
activation for the fused command. Review descriptor layout and ANE placement
independently: the executable hash identifies the adapter but cannot prove
fusion. Both passes are saved before comparison. A pass requires stable
fills; cross-chip and direct fused differences are diagnostic. The six
new operations still require hardware commands.

`silicon/study_epilogues.py` measures the effect of half-buffer boundaries
on RMSNorm and softmax and compares composed SiLU with the M2 reference.
For half inputs in [-8,8], multiplying the measured sigmoid by its input
and rounding to half differed from the M2 standalone SiLU table on
35,814 of 36,866 patterns. Across the three seeded shapes the maximum
absolute RMSNorm and softmax differences were 0.00407 and 0.0000748.
These offline experiments do not authorize fused offload. Fused execution,
native reduction and FPGA timing remain unverified.

### Linux ANE experiments: composed controls

The [Parakeet receipt](https://github.com/joshuaswarren/ane-linux-experiments/blob/dc901d0346aefc5e65218d8d75205088fd451d84/receipts/2026-09-22-m1-host-feeder-levers/receipt.md#addendum-3-full-encoder-hwx-decoded-b-c--c-o-byte-source)
points to `encoder-v10-tasks.ndjson` and `encoder-v10-softmax-ln-windows.json`.
All 35 register maps agree with the 13,701-task stream on descriptor
length. Task 335 reads and writes 375 rows of 2,048 bytes each. Tasks
545 and 548 read 2,256,000 bytes each. None of the 35 maps contains
the GPT-2 reduction reciprocal `0x3aaaaaab` at `0x880c`. These are
descriptor records without intermediate tensor values. The receipt's
operation labels alone cannot establish the reduction order.

The [runtime](https://github.com/joshuaswarren/ane-linux-experiments/blob/dc901d0346aefc5e65218d8d75205088fd451d84/tools/softmax-runtime.py)
and both encoder files have identical Git blobs at the local `a15bb23`
and upstream `dc901d0` revisions. Reproduce the software comparison
with the local checkout's `FakeElementwise` backend:

```sh
.venv/bin/python -B - <<'PY'
import runpy
from pathlib import Path
import numpy as np

d = runpy.run_path(str(Path.home()/'ane-linux-experiments/tools/test_softmax_runtime.py'))
m, backend = d['MODULE'], d['FakeElementwise']
f = backend()
x = np.arange(65536, dtype='u2').view('f2')
x = x[np.isfinite(x)]
y = m.Activations(f).silu(x)
z = x.astype('d')
ref = (z*np.exp(-np.logaddexp(0, -z))).astype('f2')
i = abs(y.astype('d')-ref).argmax()
print(len(x), len(f.modes)*64//len(x), np.count_nonzero(y.view('H') != ref.view('H')))
print(float(x[i]), float(y[i]), float(ref[i]))
f = backend()
scores = np.full(128, -64, 'f2')
scores[0] = 0
print(float(m.Softmax128(f)(scores)[0]), len(f.modes))
PY
```

SiLU takes 74 elementwise calls per 64 lanes. Of 63,488 finite FP16
patterns, 34,990 differ bitwise from the FP64 reference rounded to
FP16. Clamping the exponential argument at −16 leaves a small positive
sigmoid tail that multiplication by −65,504 amplifies to about −0.02342
instead of −0. Softmax takes 129 calls for one 128-element row and
returns 0.99951171875 for the leading probability here. These are
NumPy FP16 results; neither test measures native M1 activation accuracy
or device latency.

### Offline RMSNorm and softmax traces

```sh
python3 -m silicon.norm_probe build/norm.npz > build/norm.json
python3 -m silicon.norm_probe build/norm.npz --verify
```

The first command creates a new archive and checks it by recomputing every
tensor. Both paths start at the same FP16 inputs. `wide` uses FP64 throughout;
`half` rounds each operation's result to FP16 before its next use. Both use
FP64 within last-axis reductions. Each trace stores raw FP16 snapshots.
The JSON compares snapshots by bit pattern and reports finite absolute errors
and transitions from finite to nonfinite values. NaN payloads may depend on
the local NumPy implementation. These models make no H13 placement claim.

Square and reciprocal square root cover every FP16 encoding. Twelve widths
around 4, 32, 128 and 1024 test cancellation, overflow, subnormals, tied
maxima, signed zeros, infinities and NaNs. The three normal batches reuse
the seed and dimensions of `study_epilogues.py`. With all intermediate
rounding enabled, 48,551 of 161,792 RMSNorm outputs and 106,524 softmax
outputs changed bits. Maximum absolute differences were 0.00390625 and
0.00006103515625 respectively. At zero, rounding epsilon before reciprocal
square root changes the scale from 1000 to 993.5. Storing the square of
256 overflows to infinity and drives the scale to zero.

#### Measured GPT-2 graph outputs

Using the same pinned training replay as the [axis-2 sum](#measured-axis-2-sum-over-32-rows),
three more ANEForge programs each passed their original fixture followed
by two identical input runs with different full destination fills. All
135,168 logical output words agreed between fills. Differences below
compare the first fill to FP64 formulas rounded once to FP16.

| Graph | Words | Different words | Max absolute error |
|---|---:|---:|---:|
| 32-way softmax after scaling by 1/8 and adding a zero mask | 12,288 | 7,932 | 0.000244140625 |
| Width-768 LayerNorm, paired opposite signs, unit gain, zero bias, epsilon `0x00a8` | 24,576 | 11,686 | 0.00390625 |
| Tanh approximation to GELU | 98,304 | 37,067 | 0.001953125 |

Softmax outputs stayed bit-identical across twelve exactly representable
input offsets. Equal logits gave 1/32; maximum absolute row-sum error was
0.0009699464. GELU repeated all 36,866 FP16 encodings in [-8,8] with
zero repeat differences. These observations cover whole programs. They
cannot isolate exp, tanh, exact GELU, rsqrt or individual reduction stages.
The zero-mean LayerNorm input provides a control for RMSNorm comparisons;
the graph still explicitly centers its input and uses a different epsilon.

```sh
python3 -m silicon.gpt2_epilogues silicon/m1_gpt2_epilogues.npz
# Optional fresh physical capture:
~/ane/gpt2/.venv/bin/python -B -m silicon.gpt2_epilogues build/fresh-graphs.npz --capture ~/ane
```

#### Softmax gradient axis-3 readout

`python3 -m silicon.softmax_readout` verifies the [dual-fill T8103 capture](../silicon/m1_softmax_readout.npz).
The validated `softmax_12_32_backward` program has three tasks and no
external scratch. Its MIL computes `t0 * (t1 - sum(t0*t1, axis=3)) / 8`.
Use synthetic `t0 = 8` and `t1 = x/8` with at least one zero in each
32-element row. Negating the output at that lane gives an indirect
numerical readout of the sum. Its zero sign is ambiguous.

Before replay, freeze five sum predictions for 32 counting controls,
32 impulses, 96 rotated cancellation triples and 224 seeded rows.
Plan SHA-256: `222f81e90eb03de392cce5b466155c28cda3122a6ef9bd8975321831d212d1c2`.
The fixture passed, commands and input bytes remained unchanged, output
padding retained its fill, and both fills agreed on 12,288 words.
The axis-2 model matched 384/384 inferred sums. Wide, forward serial,
reverse serial and balanced pairwise sums missed 214, 221, 221 and 156
rows respectively. A subsequent reconstruction rounding `t1 - predicted_sum`
to FP16 ties away matched every output bit, including zero signs.

This tests transfer to a 32-way axis-3 reduction inside a two-input
gradient graph. It neither exposes the intermediate buffer directly
nor qualifies standalone width-64 sum or forward softmax stages.

#### LayerNorm gradient scale readout

`python3 -m silicon.layernorm_dx` verifies the [T8103 capture](../silicon/m1_layernorm_dx.npz).
The pinned 12-task `layernorm_32_768_backward_dx` graph returns
`(g - mean(g) - z*mean(g*z))*s` for unit gain, normalized input `z`
and reciprocal scale `s`. Repeat `x = a*[1,1,-1,-1]` and upstream
gradient `g = [1,-1,1,-1]` across 768 columns. Swap the sign patterns
for a second pass through the same 16 amplitudes in rows 16–31.
Each quartet has zero sums for x, g and their product. The correction
terms vanish mathematically, leaving `g*s`.

Five distinct predictions were frozen under plan SHA-256
`4584dcc5713c079a152f1f21379085d0bfee9ba1a7b4a566c47e39252c2f1d56`.
The fixture, command and input checks passed. Both fills agreed on
24,576 words. Removing the gradient sign gave one positive FP16 scale
per row, identical across both layouts. For `1/sqrt(a²+epsilon)` with
final FP16 rounding, errors in the 16 distinct amplitudes were:

| Intermediate rounding | Mismatched scales |
|---|---:|
| Wide with stored epsilon `0x00a8` | 6 |
| Wide with decimal `1e-5` | 11 |
| FP16 square only | 8 |
| FP16 argument only | 9 |
| FP16 square and argument | 10 |

Unless indicated, use the stored epsilon. At amplitudes 1 and 8 the
readouts are `0x3bff` and `0x2fff`, one FP16 step below 1 and 1/8.
This measures effective gradient scaling. It cannot distinguish variance
accumulation, epsilon handling and reciprocal-root approximation by itself.

#### Matched forward and backward scales

```sh
python3 -m silicon.layernorm_capture silicon/m1_layernorm_matched.npz --matched
```

For the [forward replay](../silicon/m1_layernorm_matched.npz), reuse the
verified backward input bytes, unit gain and positive-zero bias. Freeze
six distinct predictions before submission (plan SHA-256
`9f6355d2d8e76970e2c8ab9bcb107c50486310f0c89e7f6e1cef22b3d2b9ce78`).
Multiply each input by either the sign-corrected measured gradient or
one of the five calculated scales above, using extended product rounding
and adding positive zero. The original fixture, command and input checks
passed. Both fills agreed on all 24,576 words.

The backward readout predicted every forward bit. The wide, decimal,
square-only, argument-only and staged alternatives missed 7,680, 13,824,
10,752, 12,288 and 13,824 words respectively. At amplitudes 1 and 8,
all 3,072 forward magnitudes were `0x3bff` versus `0x3c00` from all five
alternatives. Multiplication by these powers of two is exact here.
The deviation therefore also occurs without gradient corrections.
Neither graph exposes the rsqrt input, and zero input cannot distinguish
forward scales.

#### Equal-variance gradient controls

`python3 -m silicon.layernorm_dx` verifies the [distribution sweep](../silicon/m1_layernorm_variance.npz)
and [row relocation](../silicon/m1_layernorm_relocated.npz). Both passed
fixture, command, input and dual-fill checks (49,152 output words).
Each group of eight zero-mean rows has identical mathematical RMS:
`2^-13`, `2^-11`, 1 or 8. Keep the gradient signs fixed. For three
irregular distributions compare cycling eight quartet magnitudes 24
times with repeating each quartet 24 times before moving to the next.

The frozen constant-scale prediction from the earlier gradient capture
missed rows 20 and 28. Wide arithmetic, FP16 squares and serial FP16
32- and 192-element blocks missed 24, 25, 25 and 23 rows respectively.
For magnitudes `[59,209,8,171,147,44,28,174] * RMS/128`, cycling gave
`0x3bfe` and `0x2ffe` at RMS 1 and 8; clustering gave `0x3bff` and
`0x2fff`. Moving all rows by three within each group transferred every
word exactly under a second frozen prediction. Fixed row effects missed
3,072 words. Plan hashes are `VAR_PLAN` and `MOVE_PLAN` in the verifier.

Identical multisets produce different scales. A deterministic rsqrt
approximation applied to exact variance plus fixed epsilon cannot alone
explain this. The graph still hides centering, variance reduction and
gradient corrections, so the responsible operation remains unresolved.

#### Equal-variance forward replay

`python3 -m silicon.layernorm_capture silicon/m1_layernorm_equal_forward.npz --equal-variance`
verifies the [forward capture](../silicon/m1_layernorm_equal_forward.npz).
Reuse the distribution sweep's input bytes with unit gain and positive
zero bias. Both Python environments reproduced the six-prediction plan
`dc0ebdd745cf6479b8c044afc5fdb44b329668afe1b22442b4c142e2d1e8b091`
before submission. The original fixture, command and input checks passed.
Both fills and the measured gradient scale prediction agreed on all
24,576 words. The invariant-scale control missed 768 words.

Undo the quartet permutation for each of three distributions at each
of four RMS values. All 12 input pairs match bitwise. Only rows 20 vs
23 and 28 vs 31 differ in output, exactly as predicted. At both RMS 1
and 8, clustering increased 384 magnitudes by one FP16 step and left
384 unchanged. Sorting by signed input independently confirms the counts.
The forward graph has no gradient corrections, so they cannot explain
the effect. The graph does not directly expose its center or variance.

#### Zero-input centering witnesses

`python3 -m silicon.layernorm_capture silicon/m1_layernorm_witness.npz --witness`
checks the [T8103 replay](../silicon/m1_layernorm_witness.npz). For each
of the eight magnitudes in the sensitive distribution replace four
equal sign-balanced quartets with one doubled quartet and three zero
quartets. This preserves zero mean and RMS 1 or 8. Freeze five predictions
(`silicon.layernorm_witness.PLAN`) before running both layouts.

Both fills agreed on 24,576 words. All 384 zero inputs produced positive
zero. All 16 aligned pairs differed (6,048 words total), exactly as
predicted by the previous cycling and clustered scales with zero center.
Centers of ±RMS/2048 each missed 18,496 words. No observable center
shift is needed. The witnesses cannot exclude offsets lost to rounding
or directly identify the variance or rsqrt implementation.

#### LayerNorm affine arithmetic (Batch A)

Both frozen `32×768` affine layouts ran on the validated
`layernorm_32_768_forward` program with full fixture, request, payload,
input-preservation and dual-fill (`0x55`, `0xaa`) guards:

```sh
/home/asahi/ane/gpt2/.venv/bin/python -B -m silicon.layernorm_capture \
  silicon/m1_layernorm_affine_discovery.npz --capture /home/asahi/ane --affine discovery
/home/asahi/ane/gpt2/.venv/bin/python -B -m silicon.layernorm_capture \
  silicon/m1_layernorm_affine_holdout.npz --capture /home/asahi/ane --affine holdout
```

| Split | Family | Plan SHA-256 | Output SHA-256 | Identity errors | `staged_extended_away` | `staged_extended_away_poszero` |
|---|---|---|---|---:|---:|---:|
| Discovery | `gpt2_ln_matched` | `3be46bafc887b6a7c934fb29af8940c2fc97efa92a2128dca8bea97aba419f21` | `0ec386ea302d4db596317ecff3bebb622009993c0c6018b3a6925b201be78535` | 0 / 3,072 | 19 / 24,576 | 0 / 24,576 (retrospective) |
| Holdout | `gpt2_ln_equal_variance` | `81df99b2a401c3490bbda71d2a899335927d9377d97e3c53d32bd4dd6bc79d38` | `0bbf360fecb12d7253e6372cf286958e2007eb081270826c1d30541994e31e9a` | 0 / 3,072 | 4 / 24,576 | 0 / 24,576 (prospective) |

Discovery separated all 10 pre-frozen models (`min_pair_differences = 668`).
`staged_extended_away` had zero errors in every non-signed-zero block
(`subnormal_gain`, `unrounded_folded`, `fusion_bias`, `stress`, and both
identity controls) and 19 errors in `cancellation_sz`, all `0x8000`
(`-0.0`) observed as `0x0000` (`+0.0`). Canonicalizing `-0.0 -> +0.0`
matched all 24,576 discovery words and then prospectively matched all
24,576 unseen holdout words (pre-frozen `staged_extended_away` had 4
`-0.0 -> +0.0` differences; all other 9 models missed 382–3,560 words).
Scope applies to `layernorm_32_768_forward`; Whisper needs independent
confirmation.

```text
p = round_fp16_ties_away(round_11bit_ties_away(z_fp16 * gain))
y = round_fp16_ties_away(p + bias)
y = +0.0 if y == -0.0
```

#### Additional verified base-M1 RTL modules

```sh
make test-m1-oracles
```

Runs all nine bit-exact base-M1 Verilator targets (`test-pe-square`,
`test-sum32`, `test-pe-relu`, `test-pe-affine`, `test-ln-regional`,
`test-pe-sigmoid`, `test-gpt2-gelu`, `test-h13-exp2`, `test-m1-pipe`).

- [`rtl/m1/sum32.sv`](../rtl/m1/sum32.sv) — now also replays all 384
  indirect width-32 axis-3 sums from `silicon/m1_softmax_readout.npz`
  (`65,664` exact sums across seven archives).
- [`rtl/m1/pe_affine.sv`](../rtl/m1/pe_affine.sv) — exact integer affine
  datapath implementing the measured rule above; Verilator matches
  `24,576/24,576` discovery and `24,576/24,576` holdout hardware words.
- [`rtl/m1/pe_relu.sv`](../rtl/m1/pe_relu.sv) — measured standalone ReLU
  (`x[15]` -> `0x0000`, `exp==31` -> `0x7c00`, else `x`); Verilator
  matches `65,536/65,536` encodings from `silicon/m1_activations.npz`.
- [`rtl/m1/ln_regional.sv`](../rtl/m1/ln_regional.sv) — exact integer
  24-bit ties-away Tree 108578 plus exact `/768` ties-away packing;
  `ln_regional_tb` matches `256/256` sparse/regional rows, and chained
  `ln_regional_full_tb` (`ln_regional` + two `pe_affine` stages) matches
  `196,608/196,608` physical output words across all eight archives.
- [`rtl/m1/h13_exp2.sv`](../rtl/m1/h13_exp2.sv) — exact integer H13
  33-knot `2^x` LUT (`[-25, 16]`, `shift=5`); Verilator matches
  `65,536/65,536` LUT encodings and `12,288/12,288` GPT-2 softmax
  `exp2 + mul` words with the isolated per-row reciprocal.
- [`rtl/m1/m1_epilogue_pipe.sv`](../rtl/m1/m1_epilogue_pipe.sv) —
  2-stage clocked pipeline wrapping `pe_square`, `pe_relu`, `pe_sigmoid`,
  `pe_affine`, `gpt2_gelu`, and `h13_exp2`; `m1_epilogue_pipe_tb` verifies
  initial reset, back-to-back mixed-op streaming, mid-stream synchronous
  reset recovery, and `4,096/4,096` oracle words across `1,417` seeded
  input bubbles with garbage payloads.
- [`silicon/oracle_rtl_coverage.py`](../silicon/oracle_rtl_coverage.py) —
  audits all `54` local M1 archives: `47` archives
  (`8,867,690` counted hardware words) verified bit-exact in their RTL
  scopes, one prefill scratch diagnostic and six timing files.

#### Native H13 replay after physical capture

```sh
make test-h13-rows  # includes reduction, activation and isolated stage checks
.venv/bin/python -m silicon.h13_stages
.venv/bin/python -m silicon.oracle_rtl_coverage --summary
```

**B — reductions.** Python and streaming RTL reproduce 3,290 width-64
words, 66 other width probes and 1,716 words across 141 axis/shape combinations.
The width-64 model uses the existing sum32 `(3+3)+2` tree, 11-bit significands
with ties outward, alternating 24-bit accumulators and final FP16 packing.
It also reproduces both width-48 cancellation orders. Direct axis-3 sums
can retain exponent-31 fraction bits: `7c01 fc00 4000` followed by zeros
at width 32 returns 66. Axes 1 and 2 return 2 after canonicalizing the
first word to `7c00`.

The large-width rules are **effective models**. The Apple common
block at offset `0x2c` distinguishes `0x09` (wide single row) from
`0x25/0x26` (four rows in the folded reduction probes). For example, the
single-output `sum_w1024` uses `4 × 256`, whereas `B_sum_ax3_1x2x2x1024`
uses `1 × 1024`. The schedule selector in `graphs()` is scoped to the
captured shapes. The earlier serial-four and serial-triple fits failed
dense transfer; the replacement trees are described below.

**C — activations.** `silicon.h13_activation` calibrates only from the six
standalone C64 sweeps. The 64-word block directory and 3,134 unique blocks
occupy 410,368 packed bytes. Verilator checks 393,216 calibration words and
1,310,720 other words (C512, both controls and both fused shapes).
These are exhaustive replays of previously observed graphs. The table
represents the measured function; internal Apple ROM organization is unknown.
For biased exponent `e`, round the unsigned magnitude encoding to a multiple
of `2^clamp(9-e,0,8)`, ties upward. Map `e >= 30` to infinity, restore
the sign except at zero, and apply the standalone function to that result.
This gives both K=1 and K=256 controls and all six fused sweeps exactly.

**D — stage boundaries.** Verilator checks 1,956,024 words using measured
upstream tensors, including C64 calibration and C512 replay for inverse
and both rsqrt graphs. The two rsqrt sweeps differ on 8,438 encodings.
Explicitly adding FP16 epsilon and then using zero-epsilon rsqrt reproduces
64/64 LayerNorm and 216/216 RMSNorm scale words. With measured squares,
the original model missed 18/64 LayerNorm variances and 36/216 RMSNorm
mean squares. The new trees reproduce all of them. The short
RMSNorm graphs (widths 3, 4, 5) rematerialize the operand with exponent-31
payloads cleared; the other tested widths use the raw operand.

Using the measured sum, standalone inverse and an extended rounded multiply
reproduce all 197,432 staged softmax outputs. Within the original `[1,32]`
domain, the GPT-2 reciprocal differs from inverse on 8/124 sums and misses
1,962/28,980 products. This is a deliberate cross-graph negative control.
Whole softmax uses the GPT-2 table with exponent adjustment. The revised
trees reproduce all 216 staged sums. All 1,152 LayerNorm centering errors
were `-0` instead of `+0`; the subtract output canonicalizes zero.

#### Measured reduction trees and fused gain

[`m1_h13_tree.npz`](../silicon/m1_h13_tree.npz) contains selected hardware
words from 2,260 additional dual-fill submissions on the pinned driver.
The three unmodified Batch D graphs were `D_mean_normal768`,
`D_layernorm_staged` and `D_rmsnorm_normal768_whole`. Their HWX and
relocated command hashes were compared to the original physical receipt.
The runner used `h13_capture.run_case` with different input tiles and
retained one output per row after checking both fills. The archive stores
the command digests, module build ID, prediction arrays and capture hashes.
[`h13_tree.py`](../silicon/h13_tree.py) reconstructs the sparse inputs.

1. Move one unit between opposite 4096 anchors. Its loss identifies the
   32 contributing positions at the start of each row. The folded case
   uses octets starting at 0, 192, 384 and 576.
2. For each of the 4,960 unordered triples, rotate `[1,4096,-4096]`.
   Only one rotation preserves the unit: the large terms canceled first.
   Count third positions for which each pair wins. A count of `32−n`
   identifies a shared subtree of size `n` under the binary-tree model.
   All 14,880 observations per layout match `h13_reduction.partials`.
   The folded witness is the centered output at zero-valued channel 766.
3. Single-row patches span up to 512 values. For patches over 256 use
   32 contiguous lanes, combining groups of 9, 9, 9 and 5. Shorter
   patches use octets. Folded patches span 256 values in groups of four
   interleaved octets. Merge local terms at 11 bits and alternate two
   24-bit accumulators per patch, then combine patch totals at 24 bits.
   `h13_reduce.sv` encodes the per-lane binary merge counts, low nibble
   first. This is a numerical model, not a physical timing assertion.
4. On 1,024 fresh uniform rows, the first candidate missed one direct
   mean and no folded witnesses. The failing mean was 645⅓ subnormal
   units. Rounding to 11 significant bits before FP16 storage gives
   645½ then 646. Those rows became regression inputs.
5. Calibrate fused RMSNorm on 2,048 dyadic mean squares in `[1,4)` with
   input channel zero set to one. The first output directly exposes gain.
   Normalize the rounded variance-plus-epsilon by powers of four, index
   by exponent parity and fraction, then rescale gain by powers of two.
   Retain the extended exponent range through squaring and accumulation;
   round mean and epsilon addition separately. No Whisper outputs enter
   the calibration. The final holdout used 256 rows of scaled integers
   with channels 0 and 766 fixed at one and zero. Frozen prediction SHA-256
   `9e75a544ada051adaa41d0d9d9a8dc06a66d1eb4256c9d423c7ae9dbc78c2017`:
   all 768 selected outputs matched with no further model changes.

`make test-h13-rows` checks 44,379 rows and 5,187,794 comparisons in
addition to the isolated checks. It includes all 24 LayerNorm archives
(the three gradient fixtures have unit gain and orthogonal gradients),
GPT-2 forward LayerNorm, and final Whisper affine from normalized scratch
for all three sizes. Whisper small also reconstructs block 1 from blocks
4 and 5 with the single-row tree: 1,500/1,500 rows and 1,152,000/1,152,000
words. Tiny and base lack the same residual evidence. Counts overlap
across tests; the coverage inventory counts each declared scope once.

#### Planar reduction evidence and discriminating probes

**Architecture references.** Apple's [US11537864B2, figures 7–8](https://patents.google.com/patent/US11537864B2/en)
describes optional input transposition, a work-unit reduction tree,
accumulation across cycles in register 508, and a further per-channel
merge across patches in line buffer 510. A single patch can bypass that
last merge. [US12124943B2](https://patents.google.com/patent/US12124943B2/en)
also describes line-buffer adders and inversion at higher precision than
the output. This motivates testing whether an intermediate is rounded
when exposed as a graph output. [US12762385B2](https://patents.google.com/patent/US12762385B2/en)
describes retaining results for multiple post-processing operations, but
its 2021 priority date postdates M1. None of these establishes T8103
adder widths, lane order or cycle count. The [8×8 interpretation in
Volume 7](https://github.com/allbilly/AArch64-Explore-ANE/blob/6b26963e23a844b3d6cdc6fd2c5d94a3ba3bd7da/vol7_ANE.md#L5280-L5329)
is explicitly an assumption. Earlier balanced pairwise tests already
failed on the local LayerNorm archives.

**Compiler evidence.** The [H13 descriptor survey](https://github.com/joshuaswarren/mil-hwx-compiler/blob/6f46c6a4d1af617cb190de38f14e444a66f2448f/research/h13-td-fields.md#L304-L332)
identifies `0x880c` as the FP32 reciprocal of the reduced extent and
reports `0x2c` behavior for specific graph families. In compiler run
`50530535184`, all 15 `batch/bundles/D_mean*/0.json` first tasks satisfy:

| Word | Observed relation to last-axis width W |
|---|---|
| `0x880c` | raw FP32 bits of `1/W` |
| `0x2c` | `clamp(ceil(log2(W)), 4, 9)` |
| `0x480c` | `min(16 * ceil(W/8), 1024)` |

The last relation is consistent with a byte span capped at 512 FP16
values. It does **not** prove a 512-element arithmetic group. At width
768, zero-based task indices in the same compiler run show:

| Graph | First reduction (`task: geometry, 0x2c`) | Second reduction |
|---|---|---|
| `D_layernorm_staged` | `1: 4×192, 0x26` | `4: 1×768, 0x09` |
| `D_layernorm_whole` | `1: 4×192, 0x26` | `3: 4×192, 0x26` |
| `D_softmax_normal768_staged` | `1: 4×192, 0x26` | `4: 1×768, 0x09` |
| `D_softmax_normal768_whole` | `1: 4×192, 0x26` | `4: 4×192, 0x26` |

Geometry is the high and low halves of common word `0x0`. Both
LayerNorm variance tasks carry `0x3aaaaaab` at `0x880c`. Exposing stages
changes the compiled reduction layout even when the scale is unchanged.
Model staged and whole variants independently.

**Offline counterexamples.** Replacing division in `h13_reduction.reduce`
with `float32(total) * float32(1/W)` before the final ties-away pack
changed zero predictions for `D_mean` and staged RMSNorm mean squares
at W = 192, 768, 1023, 1024, 1025 and 4096. Also tried zero-padding
each dense mean row to a chunk multiple, running the existing `reduce`
sum independently per chunk, packing each subtotal to FP16, summing in
binary64 and dividing once with ties-away packing. At chunk sizes
64/256/512 the mismatches were 20/20/20 of 32 at W768 and 24/20/25
of 32 at W4096. Neither change alone solves the discrepancy.

**Original counterexample.** At W1023, W1024 and W1025 the only failing staged
RMSNorm mean-square row is index 5 in each graph. Its measured `square`
is `W−1` copies of `0x5d10` (324) followed by one zero. The old model returned
`0x5d0f` (323.75); hardware returns `0x5d10` at all three widths.
At W1024, division by 1024 is an exact binary shift and the mathematical
mean is 323.68359375. This rules out FP32 reciprocal representation error
as a sufficient explanation.

**Optional further discrimination.** Compare all-18 rows with one zero moved across
positions 7/8, 31/32, 255/256, 511/512 and the final element. For each
position predict the raw sum and mean of the squares under competing
lane orders, cycle-accumulator precisions and patch merges. Vary the
amplitude in a separate holdout family. Use matched descriptors when
comparing graph variants; freeze predictions before qualified collection.

#### H13 33-knot LUT engine: sigmoid and GPT-2 tanh-GELU

Inspecting the reviewed base-M1 descriptor payloads in
`~/ane/examples/sigmoid.py` and the `__KERN_0` segments of
`gelu_32_3072_forward` and `softmax_12_32_forward` exposes a shared
42-halfword H13 nonlinear LUT layout: clamp bounds `(x_lo, x_hi)`, clamp
outputs `(y_lo, y_hi)`, 33 FP16 knots, linear tail slopes and intercepts
`(s_lo, b_lo, s_hi, b_hi)`, and step exponent `shift`.

Exact measured hardware arithmetic ([`silicon/h13_lut.py`](../silicon/h13_lut.py)):

1. Exponent 31 (`±inf`, `±NaN`) maps to `y_lo` (negative) or `y_hi` (positive).
2. `x <= x_lo` maps to `y_lo`; `x >= x_hi` maps to `y_hi`.
3. Linear tails compute `round_fp16_ties_away(round_11bit_ties_away(x * slope) + intercept)`.
4. Interior intervals index outward from zero (`u = |x| * 2^shift`,
   `seg = floor(u)`, `frac = u - seg`), compute
   `dy = round_fp16_ties_away(k1 - k0)`,
   `delta = round_11bit_ties_away(frac * dy)` **without** subnormal
   truncation before addition, and finish with
   `y = round_fp16_ties_away(k0 + delta)`.

Verified bit-exact results in Python and Verilator:

- **Standalone M1 Sigmoid** ([`rtl/m1/pe_sigmoid.sv`](../rtl/m1/pe_sigmoid.sv)):
  `65,536/65,536` exact against `silicon/m1_activations.npz['sigmoid']`,
  including `x = -8.0` (`0xc800 -> 0x0d80`, left linear tail) and
  `x = -7.50390625` (`0xc781 -> 0x1083`, unclamped 11-bit `delta` witness).
- **GPT-2 tanh-GELU** ([`rtl/m1/gpt2_gelu.sv`](../rtl/m1/gpt2_gelu.sv)):
  `98,304/98,304` exact against `silicon/m1_gpt2_epilogues.npz`
  (`gelu_32_3072_forward`) using the exact 6-task HWX register order:
  `t2 = x*x`, `t4 = (t2 * 0x29b9) * x`, `t6 = (x + t4) * 0x3a62`,
  `t7 = tanh_lut(t6)` (odd-symmetric `[0, 4]` 33-knot LUT, `shift=3`),
  `t8 = t7 + 1`, `t10 = (x * 0.5) * t8` (`-0.0 -> +0.0`).
- **GPT-2 softmax `exp2` observation**: `softmax_12_32_forward` uses the
  same 33-knot LUT on `[0, 1]` (`2^f`, `shift=5`) after scaling shifted
  logits by `log2(e) = 0x3dc5`. Combining `h13_exp2` with `sum32` and
  exact `1/sum` matches `348/384` rows (`11,172/12,288` words) bit-exact;
  the remaining 36 rows (3 unique rows across 12 offsets) match `0/32`
  errors when `inv_sum` shifts by `+1` ULP.

#### GPT-2 softmax reciprocal sweep

`make test-softmax-raw` verifies the [dual-fill capture](../silicon/m1_softmax_reciprocal.npz)
and replays raw zero-mask logits. The [frozen design](../silicon/softmax_reciprocal.py)
uses a zero logit in lane zero and negative logits producing powers of two
under the exp2 model. Two terms of `2^-8` replace `2^-7`. Thus the
predicted sums cover all 1,024 FP16 words in `[1,2)` exactly. Duplicating
terms in 128 additional rows doubles the denominator.

Three input batches passed fixture, mapped payload, request, padding and
dual-fill checks. With ordinary reciprocal rounding the first lane differs
by −1, 0 and +1 ULP in 19, 1,012 and 121 rows respectively (946 word
errors overall). Store the first 1,024 lane-zero readouts in a ROM indexed
by fraction and adjust the exponent for larger sums. All 128 doubled
rows transfer exactly. Python and Verilator reproduced 36,864 sweep
words and the earlier 12,288 GPT-2 outputs, including the 36 discrepant
rows, with no per-row scales. The sweep includes calibration data; the
earlier archive was already known. This is an effective model of the
validated graph, not direct observation of an internal LUT or proof of
standalone inverse semantics.

#### Importing independent base M1 normalization traces

```sh
python3 -m silicon.norm_probe capture.npz --hardware-manifest capture.json \
  --reviewed-sha256 "$REVIEWED_MANIFEST_SHA256" > build/norm-h13-comparison.json
```

Use a digest obtained from an independent review of the capture process,
descriptor set, ANE placement trace and archive. The importer checks the
manifest against that digest and the archive against the manifest. Hashes
alone cannot establish physical execution or detect a fabricated receipt
approved by the reviewer. Keep the original evidence with the manifest.

The JSON object requires exactly `schema: "freeane-norm-v1"`,
`source: "hardware"`, `device: "apple,t8103"`, `placement: "ANE"`,
`epsilon: 1e-6`, `axis: -1`, `fills: [85,170]` and lowercase SHA-256
hex strings `archive_sha256`, `descriptor_set_sha256`, `placement_sha256`.
The archive must contain 396 little-endian uint16 arrays. For each
`wide/<case>/<stage>` in the offline archive use the same shape and
logical order under `55/<case>/<stage>` and `aa/<case>/<stage>`.
For example, `55/normal192/mean_square` has shape `(32,1)`. Record raw
device results after initializing each destination with the indicated
byte. Include the exact input bits for each pass. Do not substitute host
calculations for missing stages.

Both fills must agree bitwise. Missing, extra or duplicate arrays, altered
inputs and invalid layouts fail validation. A valid capture produces 198
stage reports, each comparing the observed words against both predictions.
Differences include the first differing flat index and raw words. A valid
capture can disagree with both models. No native capture has been verified.

#### Incremental normalization traces

For a subset of measurements, use the same provenance and digest fields
as above with `schema: "freeane-norm-partial-v1"` and two additional fields:

- `graph_kind`: `primitive`, `staged` or `end-to-end`. Keep these separate
  because exposing a stage can introduce an extra rounding boundary.
- `stages`: a nonempty list of distinct output names from the corpus, e.g.
  `["edge4/scale", "edge4/mean_square"]`. Omit input names from this list.

For this example the NPZ must contain `edge4/input`, `edge4/scale` and
`edge4/mean_square` under **both** `55/` and `aa/` (six arrays). Each case
requires its original corpus input. `epsilon` remains the corpus RMSNorm
constant; the independent `rsqrt` stage is the zero-epsilon operation.

```sh
python3 -m silicon.norm_probe first.npz --partial-manifest first.json \
  --reviewed-sha256 "$FIRST_SHA256" \
  --also second.npz second.json "$SECOND_SHA256"
```

Omit `--also` for a single archive or repeat it for more parts of the same
experiment. Each manifest needs independent review. Combining reports
requires identical graph kind, descriptor-set digest and placement digest.
Analyze separate experiments individually. Only verified input arrays may
overlap. The report retains each manifest and its digest, compares observed
stages to both models and lists `missing_stages`, including absent inputs.
`full_capture_verified` stays false even with complete coverage. Use the
strict `--hardware-manifest` path for a reviewed full archive.
