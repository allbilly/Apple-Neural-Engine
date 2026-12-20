# Base M1 ANE: remaining work

**Next: [review the counter evidence](docs/freeane-driver-scope.md#counter-access-review).**
Enabling counter MMIO needs an approved mapping extension plus verified power
and firmware sequencing; loading a trial module needs explicit approval.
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

- [x] **Access review:** [offline](mac-run.md#counter-access) conclusion is
  MMIO stays disabled. The counter block is outside the 144 KiB engine
  mapping, and Linux has no verified equivalent of Apple's subblock-clock or
  firmware-ready prerequisites. Read/reset predictions are recorded.
- [x] **Measurement choice:** [matrix](docs/freeane-driver-scope.md#counter-measurement-matrix)
  maps each descriptor to a hypothesis. Per-submission aggregates can test
  weight re-fetch, compute, stall and throttle classes; overlap, bank
  conflicts and stall reasons still need intervals or dependency traces.
- [x] **Driver:** [opt-in snapshot ring](asahi-run.md#2-if-the-driver-needs-instrumentation)
  in `~/ane_driver` (`ane_perf.c`), keyed by TM submission ID, with lost,
  reset, overflow and read-error reporting. Host mock tests pass, the
  debugfs dump parser is covered by the TM tests, and it builds cleanly for
  7.3.9. MMIO is gated at compile time.
- [ ] **Approval:** review the driver diff and enrol a trial build before any
  physical capture. Loading a trial module needs explicit approval.
- [ ] **Linux calibration:** [join physical samples to TM](asahi-run.md#3-join-and-calibrate),
  measure overhead and verify units, resets and scaling against controls.
- [ ] **Batch E:** [freeze and test predictions](asahi-run.md#4-run-batch-e).
  Close T6 only when the same event explains both the onset above 64 MiB
  and recovery after splitting. Report misses against the original bounds.

## Physical FPGA

- [ ] Provision an isolated `freeane-ypcb` runner with XC7K480T YPCB, DLC10,
  Vivado and `hw_server`. Run the approved [smoke workflow](.github/workflows/freeane.yml)
  on `main`; require VIO `pass=1`, `done=1`, index `9`.
- [ ] Follow the [`feat/fpga` board checklist](https://github.com/allbilly/Apple-Neural-Engine/blob/feat/fpga/todo.md#p3--fpga-accelerated-rtl-verification)
  for timing closure, exact JTAG replay and paired Verilator benchmarks.
  This work is independent of T6.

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
