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

- [ ] **Establish safe access offline.** The [review](docs/freeane-driver-scope.md#counter-access-review)
  found the H13 offsets outside the 144 KiB engine mapping. Prove the register
  base and resource bounds from platform evidence. Document Linux equivalents
  for subblock clocks, power and firmware readiness through suspend and failure.
  Keep MMIO disabled if any prerequisite is unknown, and review the mapping,
  access sequence and frozen predictions before any register access. A
  supported per-job event on a future kernel could bypass the driver work.
- [x] **Collector:** the [driver](asahi-run.md#2-if-the-driver-needs-instrumentation)
  records start and end reads per TM submission, an idle read pair for reset
  semantics and an unverified status bit. The dump parser enforces the
  descriptor table, 64-bit range and paired/error rules. Host mock tests pass
  and it builds cleanly for 7.3.9. MMIO stays gated at compile time.
- [ ] **Approve a specific trial.** Verify the matching kernel, module hashes,
  settings and rollback procedure. Obtain explicit approval before loading.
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
