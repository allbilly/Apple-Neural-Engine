# FreeANE on base M1 (`apple,t8103`)

**Goal:** reverse-engineer the Apple M1 Neural Engine sufficiently to reproduce
its numerical behavior bit-for-bit in SystemVerilog RTL (`main`), then integrate
with GGML and validate on physical FPGA (`feat/fpga`).

**Current state:** all **318/318** compiled Apple H13 HWX graphs (**45,250**
physical M1 submissions, **4,159,344** raw FP16 output words, dual fills
`0x55`/`0xaa`, zero DART faults) are captured on Fairydust `7.1.13+`
(`~/ane_driver` `92f1005`). Hardware acquisition for Batches B–D is complete.
Work is now purely offline reverse engineering and RTL verification.

The previous 2,931-line `plan.md` (including the historical planning
transcript) is preserved in Git history at commit `3dbb2ce`.

## Scope and rules

- Keep numerical research, Verilator, and GGML work on `main`; keep physical
  FPGA implementation on `feat/fpga`.
- Treat `~/ane`, `~/freeane`, and `~/llama.cpp` as read-only dependencies.
- `~/ane_driver` is frozen at `92f1005` now that Batches B–D are captured.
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
| T3 | Which reduction arithmetic generalizes? | 🟡 Oracles captured | `m1_reduce_w64.npz`, `m1_reduce_widths.npz`, `m1_reduce_batch_b.npz` captured. `sum_w48` = `0x4400` (`4.0`), `sum_w1025` = `0x6cff` (`5116.0`). |
| T4 | How do standalone and fused activations differ? | 🟡 Oracles captured | `m1_activations_batch_c.npz`: **`fused == A(M(x))` with `0/65,536` mismatches** on all 6 ops (`erf`, `exp`, `gelu`, `silu`, `softplus`, `tanh`); `c64 == c512`, `K=1 == K=256`. |
| T5 | How do RMSNorm, LayerNorm, and softmax round? | 🟡 Oracles captured | `m1_norm_batch_d.npz`: 130 graphs incl. 5-stage `D_layernorm_staged`, `D_rmsnorm_*`, `D_softmax_*`, `rsqrt`, `inverse`, `square`. |
| T6 | What causes DMA overlap, SRAM conflicts, and >64 MiB slowdown? | 🔴 Telemetry blocked | Independent of T2–T5; wall-clock sweeps paused until internal ANE counters/tracepoints exist. |

## Oracle batches

| Batch | Status | Archives / scope |
|---|---|---|
| A · T5 affine | ✅ Bit-exact RTL | `m1_layernorm_affine_{discovery,holdout}.npz` — `49,152/49,152` in `rtl/m1/pe_affine.sv`. |
| B · T2/T3 reductions | ✅ Captured | `m1_reduce_w64.npz` (3 graphs, 6,580 subs), `m1_reduce_widths.npz` (18 graphs, 132 subs), `m1_reduce_batch_b.npz` (141 graphs / 429 cases, 858 subs). |
| C · T4 activations | ✅ Captured | `m1_activations_batch_c.npz` (26 graphs, 28,216 subs, 1,703,936 words). |
| D · T5 normalization | ✅ Captured | `m1_norm_batch_d.npz` (130 graphs, 9,464 subs, 2,450,336 words). |
| E · T6 internal timing | 🔴 Blocked | Needs internal ANE counters/tracepoints; no hardware submissions scheduled. |

Current archive coverage (`silicon/oracle_rtl_coverage.py`): **51 total** —
**22** bit-exact in RTL (`544,896` verified words), **29** captured / partial /
unresolved / diagnostic / timing.

## Checklist

### Completed
- [x] **T1 compiler & offline I/O:** 318/318 HWX graphs compiled, 760/760 callback ports verified, 22,625 dual-fill tiles validated.
- [x] **Driver safety backend (`~/ane_driver` `92f1005`):** ported `aurora-7.3.0-6` per-job DART confinement, `dart1`/`dart2` TLB flushes, latch-first fault containment, two-line completion matching, and fail-closed wedge protection on Fairydust `7.1.13+`. Passed 10/10 `smoke.py` ops, runtime autosuspend, and FreeANE hardware regressions.
- [x] **T2 admission & Batches B–D capture:** executed all 318/318 graphs via `silicon/h13_capture.py` (45,250 submissions, 4,159,344 raw FP16 words, zero DART faults).
- [x] **Existing bit-exact RTL (`make test-m1-oracles`):** `pe_square.sv`, `pe_relu.sv`, `pe_sigmoid.sv`, `pe_affine.sv`, `sum32.sv` (`65,664` sums), `ln_regional.sv` (`196,608` chained words), `gpt2_gelu.sv` (`98,304`), `h13_exp2.sv` (`65,536` LUT + `12,288` softmax), raw softmax (`49,152`), `m1_epilogue_pipe.sv` (`4,096`).

### Remaining — offline reverse engineering & RTL
- [ ] **T3 · Reductions:** reverse-engineer `m1_reduce_w64.npz` (1,096 rows `sum`/`mean`/`max`), `m1_reduce_widths.npz` (`sum_w48` = `0x4400`, `sum_w1025` = `0x6cff`, `w63`/`w65`/`w1023`/`w1024`), and `m1_reduce_batch_b.npz` (141 shapes / 429 cases across axes). Verify exponent-31, NaN, and cancellation behavior; implement generalized reduction RTL and test via Verilator.
- [ ] **T4 · Activations:** derive compact RTL/models for standalone `erf`, `exp`, `gelu`, `silu`, `softplus`, and `tanh` from `m1_activations_batch_c.npz` (all 65,536 encodings per op), and document the `fused == A(M(x))` finding (`0/65,536` mismatches) and matmul control `M(x)`.
- [ ] **T5 · Normalization stages:** analyze `D_layernorm_staged`, `D_rmsnorm_*_staged`, `D_softmax_*_staged`, `rsqrt` (`eps=0` vs `eps=1e-6`), and `inverse` in `m1_norm_batch_d.npz`. Separate variance rounding from `rsqrt`, resolve dense within-octet LayerNorm centering, verify transfer of the GPT-2 softmax reciprocal model, and predict all 1,500 Whisper rows (`m1_whisper_small_scratch.npz`).
- [ ] **Coverage & verification:** update `silicon/oracle_rtl_coverage.py` as each archive reaches bit-exact RTL; run `make test-m1-oracles`, `make test-reduction-rtl`, `.venv/bin/python -m pytest -q oracle/`, and `git diff --check`.
- [ ] **GGML integration:** before enabling `SUM_ROWS` or normalization offload, require bit-exact native replay, fallback checks, and CPU/projection benchmarks.

### Remaining — blocked / separate branch
- [ ] **T6 · Internal timing:** obtain internal ANE counters or tracepoints separating DMA overlap, SRAM banking, and tile stalls (explain the >64 MiB slowdown).
- [ ] **FPGA (`feat/fpga`):** physical implementation and [board checklist](https://github.com/allbilly/Apple-Neural-Engine/blob/feat/fpga/todo.md#p3--fpga-accelerated-rtl-verification) stay on `feat/fpga`.

## Pins
- `allbilly/freeane`: `2fb695284a5e3935ee5d0cda830c4332d1551bc6`
- `allbilly/llama.cpp`: `7c36cef952d9fbb9c6041d88e5c613237d904ddc`
- `~/ane_driver`: `92f1005` (Fairydust `7.1.13+`, build ID `46e9cc2b70e1c4949554e69d556865e735bd5482`)
- Compiler artifact ZIP (`50530535184`): `d2e2624a3205409dc9e0f853038065513dab7585d6e9718ae0fd97ad1a80ceb9`
