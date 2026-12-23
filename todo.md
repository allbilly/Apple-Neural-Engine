# Remaining work

Keep the **64 MiB padded FP16 weight cap** and the **GGML CPU reduction
fallback**. The Linux slowdown above the cap and the recovery after splitting
weights remain unexplained.

**Next:** collect the H13 access trace with a second computer. FPGA runner
setup can proceed independently.

## T6 attribution blockers

**Blocked at Gate 1.** The [static H13 analysis](docs/freeane-driver-scope.md#counter-access-review)
is complete. Offline Gate 2 page review and Gate 3 rehearsal also passed on
2026-12-23; no Linux counter samples exist. Follow the [verification gates](docs/t6-verification.md)
in order for hardware. Keep `ANE_PERF_MMIO_VERIFIED=0` in normal builds.
No unverified MMIO reads or config writes.

- [ ] **Gate 1 · Establish when a read is safe.** Use a supported M1 guest
  and a second computer running the [m1n1 proxy](mac-run.md#observe-apples-h13-accesses-with-m1n1).
  Trace first power-up, resume, active use and shutdown. Confirm the counter
  clock source, firmware prerequisites and which reads are safe before Start.
- [ ] **Gate 4 · [Calibrate on Asahi](asahi-run.md#3-join-and-calibrate).**
  Preflight the approved replacement build: freeze its v2 manifest and exact
  hash, verify baseline and rollback identity, and test the kernel
  PM/removal/concurrent-teardown and exclusive-lock paths. Obtain explicit
  approval for the exact build, mapping, access sequence and rollback before
  a privileged load. Start with config-only reads (`perf_mask=0`). Stop on
  the first failed check. Establish units, scope, reset and clear behavior,
  and overhead for each event.
- [ ] **Gate 5 · [Run Batch E](asahi-run.md#4-run-batch-e) on Asahi.**
  Bind the capture to the [frozen plan](silicon/batch_e.py) below. Run discovery
  (B, T, W) and freeze event predictions before viewing holdouts
  (P63, P65, S, C, F, D). Report misses without widening bounds.
- [ ] **Close T6 only if one calibrated event predicts both effects** on
  holdouts: slowdown above 64 MiB and recovery when the same weights are
  split. Otherwise report the measurements and keep attribution open.

Batch E plan: `freeane-m1-batch-e-plan-v1` · `plan_sha256`:
`55dd99f519f78e431eef617ffd0496ce06825bc7e68adb17d84309b06aab0ce9`.

## Physical FPGA

**Local YPCB qualification complete:** VIO smoke 9/9, DMA surface hashes
matched for `ones`, `negative` and `cancel`, corpus replay 534/534.
Transport measurements and DDR BIST receipts are in `fpga/ypcb_m1/build/`.

- [ ] Provision an isolated `freeane-ypcb` runner with XC7K480T YPCB, DLC10,
  Vivado and `hw_server`. Confirm `xc7k480t_0` on JTAG.
- [ ] Dispatch the [workflow](.github/workflows/freeane.yml) on `main` with
  `fpga=true` and `hardware` environment approval. Verify `freeane-smoke`
  and `freeane-read` pass.
- [ ] Verify and retain the `freeane-ypcb` CI artifact (revision, Vivado
  version, logs and validated VIO receipt). Separately archive DMA hashes,
  corpus replay, transport and DDR BIST evidence to match local qualification.
- [ ] Run the private layer replay on the YPCB runner using the
  [`feat/fpga` board checklist](https://github.com/allbilly/Apple-Neural-Engine/blob/feat/fpga/todo.md#p3--fpga-accelerated-rtl-verification).
  Timing closure, bit-exact JTAG replay and paired Verilator benchmarks
  are already complete locally.

## Deferred by scope (not actionable on this FPGA)

Native ANE command execution requires a base M1 running Asahi Linux with
`allbilly/ane_driver`. The FPGA makes no claim of native descriptor
compatibility. See [native ANE scope](docs/ane_native_reference.md) and
[RKNPU lessons](docs/rknpu_lessons.md).

## Constraints and pins

Treat `~/ane`, `~/freeane`, `~/coreglass` and `~/llama.cpp` as read-only.
Limit `~/ane_driver` to T6 research. Preserve historical `92f1005` and the
[current kernel's rollback module](docs/ane-counter-trial.md#build-identity). Keep
`anec_compat.QUALIFIED == frozenset()`. Separate compiler reports, simulation,
physical measurements and hypotheses. Use hosted macOS CI for compiler work
and local tools for oracle and Verilator checks.

For changes requiring fresh validation,
see [Linux and GGML prerequisites](asahi-run.md#independent-validation).
Integration pins: `allbilly/freeane` `2fb695284a5e3935ee5d0cda830c4332d1551bc6`,
`allbilly/llama.cpp` `7c36cef952d9fbb9c6041d88e5c613237d904ddc`.
Compiler artifact `50530535184` ZIP SHA-256:
`d2e2624a3205409dc9e0f853038065513dab7585d6e9718ae0fd97ad1a80ceb9`.
