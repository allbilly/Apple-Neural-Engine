# Remaining work

Keep the **64 MiB padded FP16 weight cap** until the slowdown is explained.

## Deferred by scope (not actionable on this FPGA)

- Native ANE command execution.  This FPGA is not a native ANE and no
  descriptor compatibility is claimed (see `docs/rknpu_lessons.md` and
  `docs/ane_native_reference.md`).  Closing it would require a base M1
  (T8103) on Asahi Linux with `allbilly/ane_driver`; that route programs the
  ANE registers directly from Python/numpy and needs no `.hwx` file or
  compiler.

## T6 attribution blockers

Follow the [verification gates](docs/t6-verification.md). Keep
`ANE_PERF_MMIO_VERIFIED=0` in normal builds. No config writes.

- [ ] **Prove the first read is safe.** [Trace Apple's accesses](mac-run.md#observe-apples-h13-accesses-with-m1n1)
  on a supported test guest. Confirm the H13 counter clock source,
  firmware prerequisites and pre-Start access. Verify the full 16 KiB mapping and kernel
  power/lock failure paths.
- [ ] **Run Batch E.** The [plan](silicon/batch_e.py) is frozen offline
  (`freeane-m1-batch-e-plan-v1`, `plan_sha256`
  `55dd99f519f78e431eef617ffd0496ce06825bc7e68adb17d84309b06aab0ce9`):
  B/T/W/S/C/F + D density control, discovery/holdout, device-tick bounds,
  order and rejection rules. Capture on the Asahi T8103 host and report
  misses without widening bounds.
- [ ] **[Review a replacement trial](docs/ane-counter-trial.md).** Verify
  kernel, hashes and rollback. Obtain explicit approval and privileged access
  before loading. Start config-only (`perf_mask=0`).
- [ ] **[Calibrate on Linux](asahi-run.md#3-join-and-calibrate).** Establish
  units, scope, reset/clear behavior and overhead per event.
- [ ] **[Test attribution](asahi-run.md#4-run-batch-e).** Require one event
  to predict both onset above 64 MiB and split recovery on holdouts. Report
  misses without widening bounds.

## Physical FPGA

Local YPCB qualification is complete and committed: VIO smoke 9/9 vectors
(`pass=1 done=1 test_idx=9`), the M1 DMA board batches (`ones`, `negative`,
`cancel` with matching surface hashes), the 534/534 corpus replay, the
transport measurements and the DDR BIST receipts
(`fpga/ypcb_m1/build/`).  What remains is automation only:

- [ ] Provision an isolated `freeane-ypcb` runner with XC7K480T YPCB, DLC10,
  Vivado and `hw_server`. Confirm `xc7k480t_0` on JTAG. Dispatch the
  [workflow](.github/workflows/freeane.yml) on `main` with `fpga=true` and
  `hardware` environment approval, archiving the same evidence the local
  runs produced.
- [ ] Private layer replay from the [`feat/fpga` board checklist](https://github.com/allbilly/Apple-Neural-Engine/blob/feat/fpga/todo.md#p3--fpga-accelerated-rtl-verification).
  The other checklist items — `freeane-bulk` timing closure, bit-exact JTAG
  replay and paired Verilator benchmarks — are done locally.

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