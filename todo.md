# FreeANE on base M1 (`apple,t8103`)

**Goal:** reverse-engineer the Apple M1 Neural Engine sufficiently to reproduce
its numerical behavior bit-for-bit in SystemVerilog RTL (`main`), then integrate
with GGML and validate on physical FPGA (`feat/fpga`).

**Current state:** all **318/318** compiled Apple H13 HWX graphs (**45,250**
physical M1 submissions, **4,159,344** raw FP16 output words, dual fills
`0x55`/`0xaa`, zero DART faults) are captured on Fairydust `7.1.13+`
(`~/ane_driver` `92f1005`). Hardware acquisition for Batches B–D is complete.
**Numerical replay:** all captured Batch B–D outputs and the 1,500 Whisper
small normalization rows match. See [replay methods and limits](docs/freeane.md#native-h13-replay-after-physical-capture).
**Open:** T6 timing evidence is complete and Apple's compiler now emits the H13
debug section (`0f6a4a1`), but no validated independent counter source reaches
the ANE from Linux; GGML reductions stay on CPU. Hosted macOS compiler work is
listed below, ANE execution on macOS is in [macos-run.md](macos-run.md), and
FPGA work stays on `feat/fpga`.

## Scope and rules

- Keep numerical research, Verilator, and GGML work on `main`; keep physical
  FPGA implementation on `feat/fpga`.
- Treat `~/ane`, `~/freeane`, and `~/llama.cpp` as read-only dependencies.
- `~/ane_driver` is open for [T6 telemetry research only](docs/freeane-driver-scope.md#t6-telemetry-only).
  Preserve `92f1005` as the validated capture and rollback baseline.
  Do not modify `/lib/modules/7.1.13+/extra/ane/ane.ko` unless explicitly
  installing the validated build (`previous-7.1.13+/` holds rollback copies).
- Separate discovery and holdout splits by input family; freeze predictions
  before viewing holdouts. Label compiler reports, simulations, physical
  measurements, and hypotheses distinctly.
- Use GitHub Actions for Apple's compiler (macOS 26 default); run Verilator
  and oracle tests locally. Compiler-only and runtime-macOS steps are listed in
  [macos-run.md](macos-run.md).
- Keep standalone ANEC allowlist empty (`anec_compat.QUALIFIED == ()`);
  Apple HWX captures ran via `silicon/h13_capture.py` on the confined driver.

## Milestones

| ID | Question | Status | Headline evidence |
|---|---|---|---|
| T1 | How does Apple compile matmul + activation? | ✅ Complete | 318/318 HWX graphs decoded, 760/760 ports, 22,625 tiles verified. |
| T2 | What does native width-64 `reduce_sum` return? | ✅ Complete | `[4096]+[1]*63` → **`0x6c10` (`4160.0`, wide sum)** on both fills; 1,096-row follow-up captured in `m1_reduce_w64.npz`. |
| T3 | Which reduction arithmetic generalizes? | ✅ Captured schedules exact | Two measured 32-lane trees, octet tails and separate patch merges. |
| T4 | How do standalone and fused activations differ? | ✅ Bit-exact RTL | All six ops and both controls pass; fused equals `A(M(x))`. |
| T5 | How do RMSNorm, LayerNorm, and softmax round? | ✅ Captured graphs exact | Fused gain calibration, graph-specific reciprocals and input-only Whisper small. |
| T6 | Which internal events explain the bandwidth drop above 64 MiB? | TM spans measured; debug HWX confirmed; attribution blocked | 24 MHz fits both lines; the slowdown lies inside first-to-terminal spans above 64 MiB. No validated DMA, compute or stall counter source; the compiler debug section is no longer the blocker. |

## Oracle batches

| Batch | Status | Archives / scope |
|---|---|---|
| A · T5 affine | ✅ Bit-exact RTL | `m1_layernorm_affine_{discovery,holdout}.npz` — `49,152/49,152` in `rtl/m1/pe_affine.sv`. |
| B · T2/T3 reductions | ✅ Bit-exact replay | `m1_reduce_w64.npz`, `m1_reduce_widths.npz`, `m1_reduce_batch_b.npz` (162 graphs). |
| C · T4 activations | ✅ Bit-exact RTL | `m1_activations_batch_c.npz` (26 graphs, 1,703,936 words). |
| D · T5 normalization | ✅ Bit-exact replay | `m1_norm_batch_d.npz` (130 graphs, 2,450,336 words, isolated and chained checks). |
| E · T6 internal timing | Blocked on hardware counters | TM spans measured; `0f6a4a1` emits `__DEBUG,__debug_info` (2,232 bytes, +16 KiB); no validated independent DMA, compute or stall counter source on base M1. |

Current archive coverage (`silicon/oracle_rtl_coverage.py`): **73 total** —
**47** bit-exact in their stated RTL scopes (`8,867,690` counted words),
**1** prefill layout diagnostic and **25** timing. Includes calibration data.
Tiny and base Whisper replay starts at normalized scratch; small also
reconstructs the normalized tensor from residual inputs.

## Mismatch regression checks

| Check | Previous errors | Current errors |
|---|---:|---:|
| Dense mean | 46 | 0/216 |
| RMSNorm mean square | 36 | 0/216 |
| Softmax sum | 30 | 0/216 |
| LayerNorm variance | 18 | 0/64 |
| LayerNorm centered words (signed zero) | 1,152 | 0/49,152 |
| Whisper small normalization | 631,270 | 0/1,152,000 |
| New frozen holdout, three selected outputs per row | — | 0/768 |

The GPT-2 reciprocal applied to **staged** softmax remains a negative
control (8/124 sums differ). Staged softmax uses standalone inverse;
whole softmax uses the GPT-2 table.

## Remaining work

### GGML integration

- [x] Pinned RTL declines 15 SUM_ROWS, 61 NORM and 121 RMS_NORM cases.
- [x] At the pinned `llama.cpp` revision, run a mixed graph with FreeANE
  RTL first and CPU last. Include a supported matrix product as a placement
  control. After `ggml_backend_sched_graph_compute`, assert placement with
  `ggml_backend_sched_get_tensor_backend` and compare unsupported reduction
  and normalization outputs against CPU-only execution. Cover strided views.
- [x] [Benchmark native SUM_ROWS, CPU and projection on identical inputs](docs/freeane.md#ggml-scheduler-fallback-and-physical-sum_rows-comparison).
  Native FP16 differs from CPU on two cancellation rows and its ioctl alone
  costs more than CPU graph execution. Leave offload disabled.

### macOS compiler experiments (hosted CI; no ANE)

The [H13 stats probe](silicon/h13_stats_probe.py) at `0f6a4a1` confirmed that
`CompileANEProgramForDebugging=YES` in the flags dictionary adds
`__DEBUG,__debug_info` to the H13 HWX: the width-64 sum grew 49,152 → 65,536
bytes, with a 2,232-byte debug section at offset 16,384 and no other section
changed (both images decode as one program and one task, zero decode errors).
The first run at `67a90bd` emitted nothing because the keys were in the I/O
dictionary. The 16 KiB growth matches the public report that the debug flag
grows an H13 program by one page.

- [ ] Compiler option matrix: the option probe recovered
  `enable-summary-performance-stats`/`EnableSummaryPerformanceStats` from
  ANECompiler on macOS 15 and 26. Test one flag set per compile against a
  debug baseline: default; debug (`CompileANEProgramForDebugging=YES`,
  `DebugMask=0x7fffffff`); debug with `DebugMask=0xffffffff`;
  `EnableSummaryPerformanceStats`; debug + `EnableSummaryPerformanceStats`;
  `DumpStatusDictionaryToFile`; `GenerateStaticPerfAnalytics`;
  `GenerateAnalyticsBuffer`. The extra keys come from freedomtan's
  `mil_to_hwx.cc` flags dictionary and the maderix option mapping (via
  omarchy-mlx), both on other compiler versions. Defer
  `PerfTracer1Config`/`PerfTracer2Config` until a valid config string is known.
  Record per run: HWX size, section table, debug-section size and hash,
  status-plist presence and `ModelMaxDramUsage`, decode errors. Implemented in
  `silicon/h13_stats_probe.py`, `silicon/h13_bridge.mm` and the workflow; the
  result closes after the next pushed run.
- [ ] Archive every compiled HWX image (not just the section table) in the CI
  artifact so the debug payload can be parsed offline. The workflow now passes
  `--keep-hwx`; awaiting the run.
- [ ] Parse `__DEBUG,__debug_info`: header, record count, record types,
  strings and any counter descriptors. Compare against the 24-counter list in
  the ANE-REFERENCE gist.
- [ ] If two runs of the same request return identical debug payloads, repeat
  with a per-trial MIL salt to rule out the ANECompiler cache.
- [ ] Dump ANECompiler strings around `EnableSummaryPerformanceStats` to find
  sibling keys and the `h13g` options-plist structure.
- [ ] Compare macOS 15 and 26 payloads for the same graph (compiler drift).
- [ ] Kernel extension (needs a real T8103 macOS install; the CI VM cannot
  supply it): the option probe at `2c6d6cb` found
  `BootKernelExtensions.kc` (204 entries) and `SystemKernelExtensions.kc`
  (172 entries), both `MH_FILESET`, but no ANE kext among their entries, and
  the plain `kernel.release.*` files are `MH_EXECUTE`. The probe now uses
  [silicon/kernelcache_ane.py](silicon/kernelcache_ane.py), which checks the
  file type instead of comparing the magic against `0xcafef00d`. On the M1's
  macOS (or an IPSW kernelcache), archive `AppleH11ANEInterface` and dump
  `ANEH13_PerfCtr`, `initStatsBufferSection`, `StartPerformanceCounters`,
  `ReadPerformanceCounters`, `statsMask` and `__debug_info`.

Public workflow artifacts can be fetched without a token through
`https://nightly.link/allbilly/Apple-Neural-Engine/actions/artifacts/<id>.zip`;
verify the SHA-256 against the GitHub artifact `digest` before use.

### Independent hardware work
- [x] **T6 · Mitigation:** [FreeANE caps padded FP16 weight tiles at 64 MiB](https://github.com/allbilly/freeane/commit/1f6a92b).
  [Independent split tests](docs/freeane.md#large-weight-buffers-on-base-m1) confirm the benefit above the threshold.
- [x] **T6 · Reference review:** [local telemetry sources and host tests](docs/freeane-driver-scope.md#local-telemetry-references).
- [x] **T6 · Offline tests:** simulate both IRQ lines, stale pre-launch events,
  overflow, ring wrap, concurrent reads and profiling disabled. Verify identical
  MMIO ordering and completion decisions against `92f1005`.
- [x] **T6 · Driver:** `~/ane_driver` `8626092` adds opt-in per-device records
  with loss counts and Coreglass statistics. [Trial procedure](docs/freeane-driver-scope.md#coreglass-integration-and-bounded-trial).
- [x] **T6 · First physical trial:** [30 submissions, 165 records, no overwrites](docs/freeane-driver-scope.md#first-physical-tm-trial).
  Both lines support 24 MHz. Baseline restored.
- [x] **T6 · Calibration:** [suspend, wrap and five interleaved recording trials](docs/freeane-driver-scope.md#matched-runtime-comparison-and-physical-calibration)
  passed with 19 recorded jobs and no lost records.
- [x] **T6 · Matched event spans:** both IRQ lines agreed on 16 jobs.
  The slowdown appears inside first-to-terminal TM spans above 64 MiB.
- [x] **T6 · Interleaved repeat:** two repeats of the interleaved E1 sweep are
  archived as `silicon/m1_tm_sweep_interleaved.json` and the split
  `silicon/m1_tm_sweep_interleaved_r2_{a,b}.json` (12 measured submissions per
  module load). Medians agree within 1.0% at all seven sizes and both halves
  pass `analyze-sweep`.
- [ ] **T6 · Attribution:** the final TM interval carries most of each span
  (over 99% for 64–72 MiB tiles, over 90% for 4–8 MiB remainder tiles) and its
  cost per MiB is flat to 64 MiB (573–590 ticks) then rises (951–956 at
  68 MiB, 1359–1369 at 72 MiB). A frozen sweep and experiment matrix with
  decision rules is in [docs/freeane-driver-scope.md](docs/freeane-driver-scope.md#controlled-weight-cliff-experiments);
  `capture-sweep`/`analyze-sweep` implement E1 on the uncapped runtime within
  the 256-record ring, `capture-density`/`analyze-density` implement E3, and
  E2 runs by editing `SWEEP_SHAPES`. Host-timed E4/E5 evidence is archived in
  `silicon/m1_weight_composition.json`: 64+8, 36+36 and 4×18 MiB splits took
  2.63–2.83 ms versus 4.50 ms for one 72 MiB call, and alternating two
  identical buffers was 1.10× slower in all eight paired rounds.
  `silicon/m1_weight_factorization.json` shows the runtime splits K > 4096 and
  N > 16384, and that a 72 MiB single tile (5.41 ms) is slower than the
  automatically split 64+8 MiB form (3.62 ms). A fine host-timed sweep
  (`silicon/m1_weight_sweep.json`) puts the slope knee at 64 MiB (≤72 µs/MiB
  below, 262–316 above), supporting H1. The K = 3072 sweep
  (`silicon/m1_weight_sweep_3072.json`) keeps the knee at the same byte size
  (≤41 below, 122–419 above). Host-timed input density
  (`silicon/m1_input_density.json`) is 0.992 dense/single-row, so there is no
  measurable zero-row skipping. The first physical TM sweep
  (`silicon/m1_tm_sweep.json`) confirms the knee location at 64 MiB
  (576–585 ticks/MiB through 64, then 664 at 65 and 994 at 68). H1's sharp
  threshold is supported in location but not magnitude: 65 MiB is 1.14× the
  63–64 mean, short of the frozen 1.25×, and the 68 MiB value is 4% above its
  frozen range (reported, not widened). The K = 3072 TM sweep, E2
  factorizations and E3 density are also captured and agree (knee at 64 MiB;
  64 MiB factorizations within 4%; 72 MiB split 2.2× cheaper; density ratio
  0.996). The TM reuse and composition captures agree: alternating buffers show
  no on-device penalty (ratio 0.996) and 72 MiB split three ways costs
  0.430–0.441 of one tile, additive per part.
  Hardware-counter attribution stays blocked: the ANE counter block exists but
  is gated behind a stats-descriptor section and macOS `aned`, with no
  reachable independent source from Linux. The compiler-side prerequisite is
  now confirmed: at `0f6a4a1` the debug compile adds `__DEBUG,__debug_info`
  (2,232 bytes, +16 KiB; the first run at `67a90bd` emitted none because the
  flags were in the I/O dictionary), and the option probe recovered
  `enable-summary-performance-stats`. Remaining compiler steps are under
  [macOS compiler experiments](#macos-compiler-experiments-hosted-ci-no-ane);
  runtime steps are in [macos-run.md](macos-run.md).
- [ ] **FPGA (`feat/fpga`):** physical implementation and [board checklist](https://github.com/allbilly/Apple-Neural-Engine/blob/feat/fpga/todo.md#p3--fpga-accelerated-rtl-verification) stay on `feat/fpga`.

## Offline verification

```sh
.venv/bin/python -m silicon.h13_stages
.venv/bin/python -m silicon.oracle_rtl_coverage --summary
.venv/bin/python -m pytest -q oracle/
make test-m1-oracles test-reduction-rtl
git diff --check
```

## Pins
- `allbilly/freeane`: `2fb695284a5e3935ee5d0cda830c4332d1551bc6`
- `allbilly/llama.cpp`: `7c36cef952d9fbb9c6041d88e5c613237d904ddc`
- `~/ane_driver`: `92f1005` (Fairydust `7.1.13+`, build ID `46e9cc2b70e1c4949554e69d556865e735bd5482`)
- Compiler artifact ZIP (`50530535184`): `d2e2624a3205409dc9e0f853038065513dab7585d6e9718ae0fd97ad1a80ceb9`
