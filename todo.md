# Base M1 ANE: remaining work

Keep the **64 MiB padded FP16 weight cap** until the slowdown is explained.

## T6 attribution blockers

Follow the [verification gates](docs/t6-verification.md). Keep
`ANE_PERF_MMIO_VERIFIED=0` in normal builds. No config writes.

- [ ] **Trace counter activation with m1n1.** The [one-shot read](docs/ane-counter-trial.md#single-config-experiment)
  returned Stop-like `0xfff`; the separate [DMA probe](docs/ane-counter-trial.md#two-read-dma-review)
  returned `0 → 0`. Do not repeat either; no Linux access is currently
  justified. Prepare a supported macOS test guest and USB tracing host, then
  [observe Apple's accesses](mac-run.md#observe-apples-h13-accesses-with-m1n1)
  for Start/Stop, clocks and firmware. Boot changes need separate approval.
  Record what the trace cannot show and any unmanaged DART latch.
- [ ] **Connect live Batch E capture** to the [offline preflight and raw join](docs/t6-verification.md#5-attribute-the-slowdown--pending-calibration)
  after access review. Convert joined intervals using independently verified
  calibration before scoring. Keep C excluded from matched execution.
- [ ] **[Review a new trial](docs/ane-counter-trial.md).** Verify the exact
  access sequence, kernel, hashes and rollback. Obtain separate approval
  before loading or accessing any additional registers.
- [ ] **[Calibrate on Linux](asahi-run.md#3-join-and-calibrate).** Establish
  units, scope, reset/clear behavior and overhead per event.
- [ ] **[Test attribution](asahi-run.md#4-run-batch-e).** Require one event
  to predict both onset above 64 MiB and split recovery on holdouts. Report
  misses without widening bounds.

## Physical FPGA

- [ ] Provision an isolated `freeane-ypcb` runner with XC7K480T YPCB, DLC10,
  Vivado and `hw_server`. Confirm `xc7k480t_0` on JTAG. Dispatch the
  [workflow](.github/workflows/freeane.yml) on `main` with `fpga=true` and
  `hardware` environment approval. Archive timing, utilization, bitstream
  identity and the [VIO result](fpga/ypcb_m1/program_read.tcl):
  `pass=1`, `done=1`, `test_idx=9`.
- [ ] Follow the [`feat/fpga` board checklist](https://github.com/allbilly/Apple-Neural-Engine/blob/feat/fpga/todo.md#p3--fpga-accelerated-rtl-verification)
  for `freeane-bulk` timing closure, bit-exact JTAG replay, paired Verilator
  benchmarks and the private layer replay.

## Constraints and pins

Treat `~/ane`, `~/freeane`, `~/coreglass` and `~/llama.cpp` as read-only.
Limit `~/ane_driver` to T6 research. Preserve historical `92f1005` and the
[current kernel's rollback module](docs/ane-counter-trial.md#build-identity). Keep
`anec_compat.QUALIFIED == frozenset()`. Separate compiler reports, simulation,
physical measurements and hypotheses. Use hosted macOS CI for compiler work
and local tools for oracle and Verilator checks.

Keep the GGML CPU reduction fallback. For changes requiring fresh validation,
see [Linux and GGML prerequisites](asahi-run.md#independent-validation).
Integration pins: `allbilly/freeane` `2fb695284a5e3935ee5d0cda830c4332d1551bc6`,
`allbilly/llama.cpp` `7c36cef952d9fbb9c6041d88e5c613237d904ddc`.
Compiler artifact `50530535184` ZIP SHA-256:
`d2e2624a3205409dc9e0f853038065513dab7585d6e9718ae0fd97ad1a80ceb9`.
