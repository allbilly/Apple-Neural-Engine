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
Next: T6 hardware attribution is blocked pending a validated independent
base-M1 counter source; keep GGML reductions on CPU.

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
  and oracle tests locally.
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
| T6 | Which internal events explain the bandwidth drop above 64 MiB? | TM spans measured; attribution blocked | 24 MHz fits both lines; the slowdown lies inside first-to-terminal spans above 64 MiB. No validated DMA, compute or stall counter source; intermediate codes unresolved. |

## Oracle batches

| Batch | Status | Archives / scope |
|---|---|---|
| A · T5 affine | ✅ Bit-exact RTL | `m1_layernorm_affine_{discovery,holdout}.npz` — `49,152/49,152` in `rtl/m1/pe_affine.sv`. |
| B · T2/T3 reductions | ✅ Bit-exact replay | `m1_reduce_w64.npz`, `m1_reduce_widths.npz`, `m1_reduce_batch_b.npz` (162 graphs). |
| C · T4 activations | ✅ Bit-exact RTL | `m1_activations_batch_c.npz` (26 graphs, 1,703,936 words). |
| D · T5 normalization | ✅ Bit-exact replay | `m1_norm_batch_d.npz` (130 graphs, 2,450,336 words, isolated and chained checks). |
| E · T6 internal timing | Blocked on hardware counters | TM spans measured; no validated independent DMA, compute or stall counter source on base M1. |

Current archive coverage (`silicon/oracle_rtl_coverage.py`): **71 total** —
**47** bit-exact in their stated RTL scopes (`8,867,690` counted words),
**1** prefill layout diagnostic and **23** timing. Includes calibration data.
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
  0.430–0.441 of one tile, additive per part. The interleaved E1 sweep is
  captured at one repeat; two repeats still needs splitting across module
  loads. Hardware-counter attribution stays blocked: the ANE counter block
  exists but is gated behind a stats-descriptor section and macOS `aned`, with
  no reachable independent source from Linux. Resume it only with one.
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
