# Base M1 ANE: remaining work

**Next: [inspect the root-only tracefs inventory](asahi-run.md#asahi-739-inventory).**
Keep the 64 MiB padded FP16 weight cap. On Linux, splitting 72 MiB into
64 + 8 MiB reduced the summed final task-manager (TM) intervals from
[4.09 to 1.76 ms](docs/freeane-driver-scope.md#controlled-weight-cliff-experiments)
(2.32×). The cause remains open.

## Oracle batches

### T6 attribution blockers

[Batch E](silicon/oracle_batch.py) is `blocked-telemetry`: zero submissions
with the required evidence. Host time and final TM intervals alone cannot
separate DMA, compute and stalls.

- [x] Inventory Asahi 7.3.9 PMUs, ANE driver and visible tracepoint symbols.
  No supported per-submission counter found in these sources.
- [ ] **Asahi:** identify a supported event with per-submission attribution.
  Resolve the tracefs permission gap before deciding whether a driver change is needed.
- [ ] **Only if no suitable source exists:** [establish safe access offline](mac-run.md#counter-access)
  before [implementing opt-in telemetry](asahi-run.md#2-if-the-driver-needs-instrumentation).
  Stop if the power or register requirements remain unknown.
- [x] Test the offline TM join on synthetic split and unsplit submissions,
  including lost, duplicate, out-of-window and mismatched data.
- [ ] **Capture and analysis:** [collect and calibrate on Linux](asahi-run.md#3-join-and-calibrate).
- [ ] **Batch E:** [freeze and test predictions](asahi-run.md#4-run-batch-e).
  Close T6 only when the same event explains both the onset above 64 MiB
  and recovery after splitting. Report misses against the original bounds.

## Physical FPGA

- [ ] Use `feat/fpga` and the
  [board checklist](https://github.com/allbilly/Apple-Neural-Engine/blob/feat/fpga/todo.md#p3--fpga-accelerated-rtl-verification)
  for physical implementation and board measurements. Keep numerics,
  Verilator and GGML on `main`. This work is independent of T6.

## Constraints and pins

Treat `~/ane`, `~/freeane` and `~/llama.cpp` as read-only. Limit `~/ane_driver`
to T6 telemetry research and preserve `92f1005` for rollback. Keep
`anec_compat.QUALIFIED == frozenset()`. Separate compiler reports, simulation,
physical measurements and hypotheses. Use hosted macOS CI for compiler work
and local tools for oracle and Verilator checks.

Keep the GGML CPU reduction fallback. For changes requiring fresh validation,
see [Linux and GGML prerequisites](asahi-run.md#independent-validation).
Integration pins: `allbilly/freeane` `2fb695284a5e3935ee5d0cda830c4332d1551bc6`,
`allbilly/llama.cpp` `7c36cef952d9fbb9c6041d88e5c613237d904ddc`.
Compiler artifact `50530535184` ZIP SHA-256:
`d2e2624a3205409dc9e0f853038065513dab7585d6e9718ae0fd97ad1a80ceb9`.
