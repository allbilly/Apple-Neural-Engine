# Base M1 ANE: remaining work

**Next: [verify counter access offline](mac-run.md#counter-access).**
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

- [ ] **Access safety:** map Apple's power, clock and firmware prerequisites
  to Linux and verify counter read/reset behavior [offline](mac-run.md#counter-access).
  Keep MMIO disabled if any prerequisite is unknown.
- [ ] **Measurement choice:** identify an event that meets the
  [evidence requirements](asahi-run.md#3-join-and-calibrate) for at least
  one hypothesis. DMA totals alone cannot establish overlap.
- [ ] **Driver:** after both checks, add [opt-in per-submission telemetry](asahi-run.md#2-if-the-driver-needs-instrumentation)
  in `~/ane_driver`. Pass mock tests and obtain approval before loading.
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
