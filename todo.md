# Base M1 ANE: remaining work

**Two independent blockers:** T6 needs safe per-submission telemetry on Linux.
FPGA validation needs a dedicated board runner. Neither requires a new Mac run.
Keep the 64 MiB padded FP16 weight cap. On Linux, splitting 72 MiB into
64 + 8 MiB reduced the summed final task-manager (TM) intervals from
[4.09 to 1.76 ms](docs/freeane-driver-scope.md#controlled-weight-cliff-experiments)
(2.32×). The cause remains open.

## T6 attribution blockers

[Batch E](silicon/oracle_batch.py) is `blocked-telemetry`: zero submissions
with the required evidence. Host time and final TM intervals alone cannot
separate DMA, compute and stalls. The [Asahi 7.3.9 inventory](asahi-run.md#asahi-739-inventory)
found no suitable event. [macOS DMA measurements](docs/macos-measurements.md#paired-results)
cannot establish Linux overlap or stall timing.

- [x] **Physical mapping:** the T8103 macOS device tree places the H13
  counters at `0x26b90c000`–`0x26b90c0c8`, inside the ANE's 32 MiB aperture
  at `0x26a000000` ([decode](silicon/adt_ane.py)). Linux maps only the
  144 KiB engine subrange, so no Linux mapping covers them.
- [ ] **Map the aperture on Linux and verify readiness.** The macOS node names
  ANE clock IDs `0x140`–`0x142` and clock gate `0x12e`; this kernel has no
  PMGR clock driver for them, and macOS loads firmware through RTBuddy, which
  Linux lacks. The five power domains do have a genpd equivalent. Keep MMIO
  disabled until each prerequisite has a verified equivalent and the
  [mapping, access sequence and predictions](docs/freeane-driver-scope.md#counter-access-review)
  are reviewed. A supported per-job event on a future kernel could bypass
  the driver work.
- [x] **Collector:** the [driver](asahi-run.md#2-if-the-driver-needs-instrumentation)
  records start and end reads per TM submission, an idle read pair for reset
  semantics and an unverified status bit. Descriptor offsets are translated
  into the mapped counter page (at probe the resource must be page-aligned,
  large enough and outside the engine mapping), the pair holds a runtime-PM
  reference, the end snapshot precedes the F marker, and the pair dump reads
  the config register first, so `perf_mask=0` is config-only. The dump parser
  enforces the descriptor table, 64-bit range and paired/error rules. Host
  mock tests pass and it builds cleanly for 7.3.9. MMIO stays gated at
  compile time.
- [x] **Frozen predictions:** the [trial package](docs/ane-counter-trial.md#frozen-predictions)
  records pair, config, DMA volume, split-recovery and rate predictions with
  abort rules before any counter data exists.
- [ ] **Approve a specific trial.** The [review package](docs/ane-counter-trial.md)
  records the exact diff, overlay, load procedure and rollback plan. Verify the
  matching kernel, module hashes, settings and rollback procedure, that dmesg
  reports the counter block (`0x26b90c000`), and that the first access is
  config-only (`perf_mask=0`). Obtain explicit approval before loading.
  Loading the current gated build would yield no counter samples.
- [ ] **Linux calibration:** [join physical samples to TM](asahi-run.md#3-join-and-calibrate),
  measure overhead and verify units, resets and scaling against controls.
- [ ] **Batch E:** choose a [measurable hypothesis](docs/freeane-driver-scope.md#counter-measurement-matrix)
  and [freeze and test predictions](asahi-run.md#4-run-batch-e).
  Close T6 only when the same event explains both the onset above 64 MiB
  and recovery after splitting. Report misses against the original bounds.

## Physical FPGA

- [ ] Provision an isolated `freeane-ypcb` runner with XC7K480T YPCB, DLC10,
  Vivado and `hw_server`. Confirm `xc7k480t_0` on JTAG. Dispatch the
  [workflow](.github/workflows/freeane.yml) on `main` with `fpga=true` and
  `hardware` environment approval. Archive timing, utilization, bitstream
  identity and the [VIO result](fpga/ypcb_m1/program_read.tcl):
  `pass=1`, `done=1`, `test_idx=9`. The Verilator board simulation already
  passes 9/9 locally (`make test-board`); only the physical run remains.
- [ ] Follow the [`feat/fpga` board checklist](https://github.com/allbilly/Apple-Neural-Engine/blob/feat/fpga/todo.md#p3--fpga-accelerated-rtl-verification)
  for `freeane-bulk` timing closure, bit-exact JTAG replay, paired Verilator
  benchmarks and the private layer replay. The smoke test covers nine vectors.

## Constraints and pins

Treat `~/ane`, `~/freeane`, `~/coreglass` and `~/llama.cpp` as read-only.
Limit `~/ane_driver` to T6 research. Preserve historical `92f1005` and the
[current kernel's rollback module](asahi-run.md#asahi-739-inventory). Keep
`anec_compat.QUALIFIED == frozenset()`. Separate compiler reports, simulation,
physical measurements and hypotheses. Use hosted macOS CI for compiler work
and local tools for oracle and Verilator checks.

Keep the GGML CPU reduction fallback. For changes requiring fresh validation,
see [Linux and GGML prerequisites](asahi-run.md#independent-validation).
Integration pins: `allbilly/freeane` `2fb695284a5e3935ee5d0cda830c4332d1551bc6`,
`allbilly/llama.cpp` `7c36cef952d9fbb9c6041d88e5c613237d904ddc`.
Compiler artifact `50530535184` ZIP SHA-256:
`d2e2624a3205409dc9e0f853038065513dab7585d6e9718ae0fd97ad1a80ceb9`.
