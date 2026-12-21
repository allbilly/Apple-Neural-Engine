# Base M1 ANE: remaining work

Keep the **64 MiB padded FP16 weight cap** until the slowdown is explained.

## T6 attribution blockers

Use the [verification steps and test cases](docs/t6-verification.md) to
track pass/fail evidence. The current trial build is rejected.

- [ ] **Verify access offline.** Resolve [clock and firmware prerequisites](docs/freeane-driver-scope.md#counter-access-review)
  for the H13 counter window at `0x26b90c000`. Keep `ANE_PERF_MMIO_VERIFIED=0`.
- [ ] **Guard the first read.** Check device readiness under the engine lock
  before config MMIO. Verify the exact window and Apple's config read width.
  Test that a wedged or removed device causes zero reads.
- [ ] **Rehearse capture offline.** Bind the reviewed build and both raw
  rings to one manifest. Test sweep joins, ring budgets and rejection of
  mismatched captures without changing historical build pins.
- [ ] **Review a replacement [trial build](docs/ane-counter-trial.md).**
  Verify kernel, module hashes and rollback. Obtain explicit approval before
  loading. Start config-only (`perf_mask=0`); no config writes.
- [ ] **[Calibrate on Linux](asahi-run.md#3-join-and-calibrate).** Check idle
  behavior, units, width, resets, clearing, scaling and collection overhead.
  Join each sample to its TM submission and retain split tile IDs.
- [ ] **Add the [weight controls](docs/freeane-driver-scope.md#counter-measurement-matrix)
  to a versioned [Batch E](silicon/timing_audit.py) plan.** Freeze numerical
  bounds and holdouts before capture. Compare 64 MiB, 72 MiB, 64+8 MiB,
  matched compute and reshaped weights.
- [ ] **[Test attribution](asahi-run.md#4-run-batch-e).** Require the same
  event to explain onset above 64 MiB and recovery after splitting on holdouts.
  Report misses without widening bounds. Require synchronized evidence for
  overlap or a specific stall mechanism.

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
