# FreeANE base-M1 research plan

This is the execution plan for the five open questions in [todo.md](todo.md).
Keep measurements and reproduction commands in [the research guide](docs/freeane.md).
Update this plan when a result changes the next experiment or removes a blocker.

**Resume here:** Resolve [loader requirements for B–D](todo.md#shared-preparation-for-bd).
The [macOS workflow](.github/workflows/h13-compiler.yml) uploads `build/reports/`.
The [reference](silicon/compare_h13.py), [candidate](silicon/h13_candidates.py)
and [batch](silicon/h13_batch.py) probes retained 318 decoded Apple outputs.
The [offline audit](docs/freeane.md#hosted-h13-compiler-comparison) found missing
status plists, padded surfaces and multi-output graphs. [Static layout checks](docs/freeane.md#offline-h13-surface-validation)
agree on all 760 ports across both runs. [Callback metadata and batch I/O](docs/freeane.md#batch-input-packing-and-stage-extraction)
confirmed every static layout. The [T2 source and image review](docs/freeane-driver-scope.md#apple-width-64-offline-review)
passed the static envelope. [Standalone guard and private-buffer DMA host tests](docs/freeane-driver-scope.md#standalone-guard-host-tests)
passed (including ASan/UBSan and an isolated `7.3.8+` compile) with
simulated events and mappings. Further `~/ane_driver` expansion is frozen
outside minimal T2 qualification. Priority order: (1) safe oracle
acquisition path, (2) Batches B–D capture, (3) offline reverse
engineering, (4) bit-exact RTL verification, (5) GGML integration and T6
characterization. Execution still needs physical qualification on a
matching kernel or an independent T8103 receipt.
A compiler report does
not qualify an HWX for local replay. The [ANEC gate](silicon/anec_compat.py)
covers standalone ANEC packages only.

**RTL baseline:** `make test-m1-oracles` includes the following targets:
`sum32.sv` (`65,664` sums across 7 archives including axis-3
`m1_softmax_readout.npz`), `pe_square.sv` (`65,536/65,536`), `pe_relu.sv`
(`65,536/65,536`), `pe_sigmoid.sv` (`65,536/65,536`), `pe_affine.sv`
(`49,152/49,152` Batch A discovery + holdout), `ln_regional.sv`
(`256/256` rows; `196,608/196,608` chained words), `gpt2_gelu.sv`
(`98,304/98,304`), `h13_exp2.sv` (`65,536/65,536` LUT + `12,288/12,288`
softmax with per-row rcp), [raw softmax with measured reciprocal](docs/freeane.md#gpt-2-softmax-reciprocal-sweep)
(`49,152/49,152` without per-row scales), and clocked `m1_epilogue_pipe.sv`
(`4,096/4,096` streamed with bubbles and mid-stream reset).
[oracle_rtl_coverage.py](silicon/oracle_rtl_coverage.py) accounts for all
46 local archives (`22` bit-exact / `544,896` words; `24`
partial/unresolved/timing). All remaining oracle batches (B, C, D, E) wait
on qualified execution paths, stage-exposing captures, or internal
telemetry. T2 takes priority when a qualified width-64 path or independent
capture becomes available.
T3 [raw-word replay](docs/freeane.md#raw-exponent-31-and-signed-zero-probes)
is complete for the two validated axis-2 programs. Check for independently
qualified execution or new captures before extending to other geometries.

The [softmax gradient readout](docs/freeane.md#softmax-gradient-axis-3-readout)
matched 384 inferred width-32 axis-3 sums. The [LayerNorm gradient](docs/freeane.md#layernorm-gradient-scale-readout)
isolated 16 effective scales that [predicted every matched forward word](docs/freeane.md#matched-forward-and-backward-scales).
[Equal-variance controls](docs/freeane.md#equal-variance-gradient-controls)
show channel-order sensitivity at RMS 1 and 8. The [forward replay](docs/freeane.md#equal-variance-forward-replay)
confirmed the effect without gradient corrections. [Zero-input witnesses](docs/freeane.md#zero-input-centering-witnesses)
show no visible center shift. Separate variance accumulation from rsqrt
using independent stage evidence before accepting a native model.

T5 checkpoint: [nested FP16 trees](docs/freeane.md#nested-fp16-segment-trees)
match six overlap archives but at most 52/64 dense GPT-2 centers.
Pause broad searches. Resume with a discriminating measurement tied to
an unresolved normalization stage. Keep Whisper evidence separate.

## Scope and evidence

- Start with local observations. Consult reference repositories and patents
  for architecture ideas only when a candidate fails a specific measured
  case. State the mismatch first and derive a testable prediction from
  any new hypothesis. Keep experiment history in the research guide.

- Use `main` for numerical research, local Asahi M1 measurements, Verilator
  and GGML tests. Keep physical FPGA work and board validation on `feat/fpga`.
- Treat `~/ane`, `~/freeane`, `~/llama.cpp` and other reference repositories
  as read-only. Driver development belongs in `~/ane_driver`. Preserve the
  working driver and binaries.
- Use GitHub Actions for capabilities unavailable locally, primarily Apple's
  compiler. Use macOS 26 by default; request macOS 15 only for a specific
  comparison. Hosted Linux tests remain manual.
- Keep experimental submissions disabled until the exact package and
  execution path are independently qualified. Changing DRM version fields
  cannot establish compatibility. Reuse validated programs only within
  their supported geometry and preserve their descriptors.
- Label compiler observations, simulations, physical measurements and
  hypotheses separately. A complete graph result cannot establish the
  values of unobserved intermediate stages.
- Keep changes small and independently verifiable. Repeat expensive model
  replays only when relevant implementation changes warrant them.

## Progress and dependencies

| ID | Research question | Evidence and remaining gap |
|---|---|---|
| T1 · P0 | How does Apple compile matmul plus activation? | Complete. [Run 50500212939](https://github.com/allbilly/Apple-Neural-Engine/actions/runs/50500212939) decoded 42/42 graphs on each OS. Both widths retained matmul for five lookup operations; softplus used more tasks. Physical fusion remains a T4 question. |
| T2 · P1 | What does native width-64 sum return? | Highest hardware priority. No qualified one-input axis-3 path or independently reviewed T8103 capture yet. |
| T3 · P1 | Which reduction arithmetic generalizes? | [32-row axis-2 model](docs/freeane.md#measured-axis-2-sum-over-32-rows): Python and RTL match 55,296 finite-input and 9,984 raw-probe outputs. Other axes and widths remain open. |
| T4 · P1 | How do standalone and fused activations differ? | Compiler comparisons and physical controls exist. Six exhaustive operation-specific comparisons remain open. |
| T5 · P1 | How do RMSNorm and softmax round and perform? | Whole-graph controls exist. Primitive and intermediate evidence remains incomplete. Depends on relevant T3 and T4 results. |
| T6 · P2 | What causes DMA overlap, SRAM conflicts and tile stalls? | Independent of T2–T5. The slowdown above 64 MiB is reproducible; its cause remains unknown. |

## Oracle batches

Design independent cases together. Group acquisition by qualified program,
geometry and observable outputs. A batch is a collection of unchanged requests;
it does not authorize a new shape, descriptor or execution path.

| Batch | Prepare together | When to collect |
|---|---|---|
| T5 · affine | Captured on validated `32×768` forward ([discovery and holdout](docs/freeane.md#layernorm-affine-arithmetic-batch-a)). Scope findings to this graph; Whisper needs independent confirmation. | Complete (`49,152/49,152` words exact in Python and `rtl/m1/pe_affine.sv`). |
| T2 · admission | Two rows, both fills. Prepare the 1,096-row follow-up offline. | Only after independent qualification. Stop after four submissions for review before expansion. |
| T3 · reductions | [Generator](silicon/reduction.py): 240 cases, 139 shapes, 141 axis/shape pairs. [Supplement](silicon/reduction_batch.py): 189 padded and exceptional cases with family splits ready. | Group by qualified geometry. Prioritize 48, padded 64 and 1025. |
| T4 · lookup tables | [Generator](silicon/activation_probe.py): six operations × two modes × 65,536 encodings × two fills. Include matched matmul controls. | Collect each available mode independently. Classify chains separately; never fill a missing fused table from composition. |
| T5 · stages | [Generator](silicon/norm_probe.py): 16 inputs and 182 output arrays per fill. Separately request centered values, squared deviations, variance, epsilon-adjusted argument and rsqrt output for the existing order-sensitive LayerNorm pairs. | Import verified subsets as available. The existing RMSNorm corpus does not expose LayerNorm internals. |
| T6 · timing | Prepare matched traffic, pitch and tile comparisons independently of numerical fitting. | Only with independent telemetry. |

1. Inventory verified archives first. Freeze case IDs, input bytes, controls,
   candidate predictions and a discovery/holdout split by **input family**.
   Keep permutations, sign variants and both fills of a case together.
2. Collect missing eligible cases with the existing guards. Save raw words,
   provenance and both fills per case. Stop on safety or integrity failures;
   preserve stable numerical surprises. Resume only from verified receipts.
3. Analyze discovery data offline across the batch. Keep holdout outputs
   unseen until predictions are frozen. Label fits to viewed data retrospective.
   Run the relevant Python and RTL comparisons across all compatible archives.
4. Schedule another capture only for a new observable, a missing coverage
   class or a specific disagreement between surviving models. Do not wait
   for blocked batches to analyze completed ones.

### Phase 1 vs Phase 2 split across remaining work

Split all remaining plan and TODO work into **Phase 1 (difficult / design-heavy)**
and **Phase 2 (mechanical / repetitive)**:

| Area | Phase 1 — Difficult / design-heavy | Phase 2 — Mechanical / repetitive | Blocker |
|---|---|---|---|
| T2 · P1 | Offline qualification audit & 2-row admission protocol *(done)*. Driver/ABI qualification in `~/ane_driver` or independent T8103 capture review *(open)*. | Run 4-submission admission, then 1,096-row capture, archive & verify receipts. | No qualified T8103 path yet. |
| T3 · P1 | 32-row axis-2 model & `sum32.sv` *(done)*. Supplemental padded-64 & raw-exceptional matrix [reduction_batch.py](silicon/reduction_batch.py) *(done)*. Reverse-engineer width-48/64/1025 arithmetic, generalized reduction RTL & GGML `SUM_ROWS` offload design *(open)*. | Capture 240 + 189 cases grouped by qualified geometry, export Verilator vectors, run GGML latency/submission benchmarks. | Qualified native reduction paths. |
| T4 · P1 | Descriptor inventory & paired/standalone contract *(done)*. H13 33-knot LUT engine [h13_lut.py](silicon/h13_lut.py) & `pe_sigmoid.sv` *(done)*. Derive compact RTL/models for SiLU, tanh, exact GELU, exp, erf, softplus & classify fused vs composed *(open)*. | `pe_relu.sv` *(done)*. Capture 6 ops × 2 modes × 65,536 × 2 fills + matched K=1/K=256 matmul controls, generate exhaustive Verilator LUT testbenches. | Qualified 6-op M1 execution paths. |
| T5 · P1 | `pe_square.sv`, `ln_regional.sv`, Batch A affine (`pe_affine.sv`), `gpt2_gelu.sv`, stage specs [norm_probe.py](silicon/norm_probe.py) & [norm_stages.py](silicon/norm_stages.py) *(done)*. Separate variance vs `rsqrt`, resolve dense within-octet reduction, predict all 1,500 Whisper rows, native RMSNorm/softmax RTL *(open)*. | Batch A capture *(done)*. Import verified partial/full stage archives, run Verilator replay & fallback/offload benchmarks. | Stage-exposing paths / captures (dense search paused per checkpoint). |
| T6 · P2 | Telemetry inventory & matched DMA/banking/tile matrix [timing_audit.py](silicon/timing_audit.py) *(done)*. Root-cause >64 MiB slowdown from counter traces *(open)*. | Collect matched counter/trace runs & compute `busy_overlap()`. | No ANE internal perf counters / tracepoints exposed. |
| Phase C | Freeze RTL domains & GGML integration contracts per solved op *(done for 7 primitives; rest open)*. | Streaming/bubble/reset Verilator harnesses, GGML regressions, `pytest -q oracle/`, doc updates & close `todo.md` items. | Depends on T2–T6. |

## Phase A — completed preparation

1. **T2: minimal capture (implemented, simulation only).** Separate mode in
   [anec_reduction.py](silicon/anec_reduction.py) and matching receipt validation.
   Exercises exactly two rows × two destination fills. Preserves the strict
   1,096-row mode. Tests cover rejected packages, wrong control, timeout, fill
   disagreement, incomplete receipts and an unexpected stable discriminator.
2. **T3: discriminate numerical models ([offline results](docs/freeane.md#width-64-hypothesis-selection)).** Compare sequential FP16, FP32,
   FP64, paper MAC, measured linear arithmetic, pairwise, grouped,
   interleaved and hierarchical sums. Select a small set of rows that
   distinguish predictions. Reserve independent vectors before fitting.
3. **T4: separate acquisition modes (implemented, simulated transport).** Allow standalone-only, fused-only
   and paired captures in [activation_probe.py](silicon/activation_probe.py).
   Validate provenance independently and compare compatible archives later.
4. **T5: incremental trace import ([implemented and tested offline](docs/freeane.md#incremental-normalization-traces)).** Keep the strict 396-array check in
   [norm_probe.py](silicon/norm_probe.py). Validate individual stages and
   both fills, report missing stages and merge only compatible receipts.
   Never substitute simulated arrays for missing measurements.
5. **T4: inspect activation descriptors ([offline inventory](docs/freeane.md#h13-activation-descriptor-inventory)).** Inventory M1/M2 references,
   Apple and reconstructed streams, lookup constants, arithmetic registers,
   strides, BARs, intermediate writes, termination and qualification per mode.
   Account for 628-byte tasks and mixed-size chains.
6. **T6: review telemetry and design targeted tests ([completed review](docs/freeane.md#internal-timing-evidence-and-experiment-design)).** Check supported
   counters, task timestamps, tracepoints, existing driver profiling and
   published register research. Document what each source can establish.
7. Run affected local tests and negative cases. Record unresolved questions
   before adding compiler graphs or hardware probes.

## Phase B — qualified physical experiments

### T2 — first native width-64 result

Review the Apple reference and [compatibility gate](silicon/anec_compat.py):
FP16 `[1,1,1,64]`, axis 3. Apple HWX uses input BAR 4 and output BAR 5.
The reconstructed ANEC uses BAR 5 input (128 bytes), BAR 4 output (2 logical
bytes in a 64-byte row), 504-byte descriptor and 16 KiB constants. Verify
packet boundaries, strides, allocation bounds, termination, bootstrap and
hashes. Require device identity, ABI, completion, DMA containment and
failure recovery evidence before admitting a new path.

Use an already qualified native program, an independently reviewed
[capture import](silicon/import_sum64.py), or a separately qualified package.
Require ANE placement and completion without fallback. Obtain approval before
public outreach using the [draft request](docs/issue-2-base-m1.md).

| Input | Paper MAC | Wide sum |
|---|---|---|
| 64 ones | 64 (`0x5400`) | 64 (`0x5400`) |
| `[4096] + [1]*63` | 4156 (`0x6c0f`) | 4160 (`0x6c10`) |

Run each with `0x55` and `0xaa`. Retain raw inputs, outputs, hashes, fills,
device and driver identity, submission counts, completion and kernel logs.
Stop on faults, timeout, unexpected writes, incorrect control or inconsistent
fills. Preserve a third stable result. Expand only after reviewing all four
submissions.

The `minimal` command requires the same driver/package qualification as
the full capture. Use only after qualification:

```sh
python3 -m silicon.anec_reduction minimal sum.anec sum64-minimal.json
python3 -m silicon.anec_reduction verify-minimal sum.anec sum64-minimal.json
```

The JSON records the admitted driver identity, package and descriptor hashes,
ordered input bytes, fill, successful ioctl return and full 64-byte destination
row per submission. Only the first two output bytes are logical FP16 data.
The offline verifier rechecks the current allowlist and receipt consistency;
hashes alone cannot authenticate execution. Keep kernel diagnostics separately.
Failure stops the sequence without producing a successful receipt.

### T3 — reduction discovery

- Measure `[4096,-4096,1]*16` and `[4096,1,-4096]*16` at logical width
  48 and separately padded to 64. Measure `[4096]+[1]*1024` at width 1025.
  Existing projection results (16, 16, 5120) are controls.
- Use the [reduction corpus](silicon/reduction.py): 240 cases, 139 shapes,
  three axes, widths through 1027. Map logical axes to physical dimensions,
  strides, padding and output ordering for each supported stream.
- Sweep powers of two from 4 through 1024 and adjacent widths. Move signed
  cancellation triplets across boundaries. Probe midpoint rounding,
  overflow and recovery, subnormals, signed zeros, infinities and NaN payloads.
- Test whether the measured eight-row tree and 24-bit `(p0+p2)+(p1+p3)`
  merge generalize. Predict held-out words before comparison; retain
  mismatches and keep the paper MAC as a separate control.

### T4 — activation transfer functions

For SiLU, tanh, exact GELU, exp, erf and softplus, preserve every raw FP16
encoding including NaN payloads. Two modes × two fills × six functions ×
65,536 inputs gives 1,572,864 words if all modes are supported.
Verify the multiplication survives and distinguish K=1 from K=256 geometry.
Classify multi-task composition separately. Compare standalone `A(x)`,
measured matmul `M(x)`, `A(M(x))` and measured fused output. Document
unsupported fusion explicitly. Start with raw-word tables before deriving
compact arithmetic implementations.

### T5 — normalization stages

- [Training scratch](docs/freeane.md#gpt-2-scratch-visibility) retained its
  fills. [GPT-2 prefill](docs/freeane.md#gpt-2-prefill-attention-scratch-capture)
  exposed only Q and V. Do not repeat those captures without new evidence.
- PR3905 tiny zero-mel scratch exposed pre-affine LayerNorm. For other
  [Whisper encoders](docs/freeane.md#inference-scratch-candidates):
  Verify exact replay payloads and baseline fixture first. Use dual fills
  on validated paths only. Identify stable words against independent references.
- Reuse the 198-stage corpus. For RMSNorm capture square, mean square,
  epsilon addition, reciprocal square root and scaled output. Separate
  `rsqrt` epsilon 0 and `1e-6`; at zero, wide versus FP16-rounded `1e-6`
  predicts 1000 versus 993.5.
- For softmax capture max, shifted logits, exp, sum and normalized output.
  Include tied extrema, underflow, exceptional values and boundary widths.
- Compare independent primitives, graphs exposing stages and complete
  graphs separately: materializing an intermediate can change rounding.
  Compare wide, staged FP16 and measured-primitive models. Report raw
  mismatches, first difference, ULP and finite errors, sign and class changes.

### T6 — performance

The [large-buffer sweep](docs/freeane.md#large-weight-buffers-on-base-m1)
already verified 276,824,064 words over 1,344 timed submissions. Use finer
64 MiB transition or weight-reuse tests only to answer a new latency
question. For mechanism claims, vary transfer volume at fixed arithmetic,
compare legal pitches at similar traffic and correlate tile boundaries with
task timestamps. Require independent telemetry. If unavailable, leave T6
open and stop wall-clock sweeps.

## Phase C — RTL, integration and completion

1. Freeze each measured oracle and its supported domain. Compare Verilator
   against independent raw hardware words. Test reset, bubbles, back-to-back
   inputs, partial groups and output ordering where applicable.
2. Before enabling GGML `SUM_ROWS` or normalization offload, compare CPU,
   projection and qualified native alternatives. Measure cold preparation,
   packing, submissions, conversion, warm median and P95 for decode and
   prefill. Check unsupported shapes, types, fallback and execution errors.
3. Run focused regressions, `.venv/bin/python -m pytest -q oracle/`,
   applicable RTL targets such as `make test-sum32`, and `git diff --check`.
   Record revisions, commands, expected and observed results, mismatch
   counts and uncertainty. Remove an item from `todo.md` only when its
   research question is answered.

## Original planning discussion

Historical transcript from Astra Medium, in chronological order. The three exchanges below preserve the original questions, progress updates and full replies. Earlier status tables, pending work and proposed experiments reflect the time of discussion. Use the execution plan above for current priorities.

<details>
<summary>Master plan and verification policy</summary>

**Question**

review the todo and plan how to do them in super detail, u made a lot of stupid mistak and drift before

**Progress update**

I found three gaps that affect the plan: a successful compiler run can still contain rejected graphs, the width-64 adapter can’t answer the width-1025 question, and the fused activation probe expects a scalar matmul even if Apple only retains the width-256 multiply. I’ll spell out how to handle each outcome and what evidence would close each TODO.

**Astra Medium**

You're right to ask for a careful review before continuing. I previously let the work drift into CI infrastructure, external repositories, driver development and repeated verification of already completed work. Those consumed time without resolving the main numerical uncertainties.

I've reviewed [todo.md](todo.md), the implementation, hardware qualification checks, compiler reports, existing numerical probes and workflow configurations.

**There are six remaining research TODOs on `main`.** Some have legitimate blockers, but there is still useful local work available before reaching those blockers.

# 1. Current verified state

I checked the repository and GitHub again.

| Item | Current state |
|---|---|
| Local `main` | `4dfad5d` |
| Remote `main` | `e936bea` |
| Unpublished main commits | 2 |
| Working tree | Clean |
| Local `feat/fpga` | `910b048` |
| Remote `feat/fpga` | `168ef56` |
| Latest Apple compiler run | [50497593710](https://github.com/allbilly/Apple-Neural-Engine/actions/runs/50497593710) |
| Apple graphs decoded | 28/42 |
| Apple graphs rejected | 14/42 |
| Latest regression suite | 225 passed |
| Experimental driver allowlist | Empty |
| ANE internal performance counters | None exposed through Linux perf |

I independently rechecked the existing compiler artifact:

```text
SHA-256:
40e2e91dd904a252645b6cc1ee510886ca19ccb836a78ab335917f65bb58b236

Decoded:                      28
Invalid file blob properties: 14
```

I also inspected the actual numerical test generators:

```text
Reduction cases:             240
Unique reduction shapes:     139
Maximum reduction width:    1027
Width-64 probe rows:        1096
Normalization stages:        198
```

That last detail matters: the existing reduction corpus actually reaches width **1027**, despite the original research question focusing on 1025.

# 2. Rules for all subsequent work

These should remain fixed throughout the project.

| Area | Rule |
|---|---|
| Research repository | `~/Apple-Neural-Engine` |
| Numerical research | `main` |
| Physical FPGA development | `feat/fpga` |
| FreeANE | Read-only dependency |
| llama.cpp | Read-only dependency |
| `~/ane` | Existing examples and references only |
| `~/ane_driver` | Independent driver project |
| Hardware testing | Local Asahi M1 |
| RTL simulation | Local Verilator |
| Regression tests | Local Asahi |
| GGML integration | Local Asahi |
| GitHub Actions | Capabilities unavailable locally, principally Apple's compiler |
| Experimental commands | Disabled until independently qualified |
| Git history | Small, linear, independently understandable commits |

Additional rules:

- No changes to external repositories to satisfy this project's requirements.
- No new hardware runner infrastructure.
- No unnecessary kernel or module replacement.
- No changing the DRM version just to pass compatibility checks.
- No treating compiler output as evidence of physical execution.
- No treating simulation results as hardware captures.
- No repeating expensive successful model replays unless a relevant implementation changes.
- No introducing additional research directions without establishing their relevance to an existing TODO.

---

# 3. Master execution plan

| ID | Task | Priority | Local work available now | Main blocker |
|---|---|---|---|---|
| T1 | Apple matmul and activation compilation | P0 | Yes | Corrected compiler rerun |
| T2 | Native width-64 reduction | P1 | Yes | Qualified execution path |
| T3 | Reduction arithmetic and RTL | P1 | Yes | Native measurements |
| T4 | Six standalone and fused activations | P1 | Yes | Qualified operation-specific commands |
| T5 | RMSNorm and softmax | P1 | Yes | Native intermediate measurements |
| T6 | DMA, SRAM and tile timing | P2 | Limited | Internal observability |

The dependencies are:

```text
                   T1 Apple compiler
                    │             │
                    ▼             ▼
             T2 Native sum    T4 Activations
                    │             │
                    ▼             │
             T3 Reduction RTL     │
                    │             │
                    └──────┬──────┘
                           ▼
                    T5 RMSNorm
                       Softmax

             T6 Timing characterization
                  Independent research

             FPGA development
                  Separate branch
```

T2 can also proceed independently of T1 using the existing width-64 compiler references or an independently reviewed capture.

The important principle is that **a blocked hardware experiment should not block useful offline analysis**.

---

# 4. T1 — Verify Apple matmul and activation compilation

**Priority:** P0\
**Execution:** Local preparation → GitHub macOS compiler → local analysis

## Objective

Determine whether Apple's H13 compiler can produce a real matmul followed by each activation, and determine how it implements the operation.

The six activations are:

- SiLU
- tanh
- GELU, exact mode
- exp
- erf
- softplus

Each has two existing matmul geometries.

| Graph | K=1 | K=256 |
|---|---|---|
| Plain matmul control | Pending | Pending |
| Matmul + SiLU | Pending | Pending |
| Matmul + tanh | Pending | Pending |
| Matmul + GELU | Pending | Pending |
| Matmul + exp | Pending | Pending |
| Matmul + erf | Pending | Pending |
| Matmul + softplus | Pending | Pending |

Total: **14 graphs**.

## T1.1 — Recheck the corrected weight serialization locally

Files:

- [silicon/h13_candidates.py](silicon/h13_candidates.py)
- [oracle/test_h13_candidates.py](oracle/test_h13_candidates.py)

The previous mistake was using the reconstructed compiler's serialization format for Apple's compiler.

Current formats:

```python
# Apple
struct.pack_into(
    "<IIQQ", blob, 64,
    0xDEADBEEF,
    1,
    payload_size,
    128,
)

# Local reconstruction
struct.pack_into(
    "<IQQ", blob, 64,
    0xDEADBEEF,
    payload_size,
    128,
)
```

Before requesting another hosted run, verify:

- Header magic.
- FP16 type identifier.
- Logical matrix dimensions.
- Weight payload length.
- Payload offset.
- Identity matrix contents.
- All off-diagonal values.
- MIL file reference and offset.
- Matching mathematical payloads across both formats.
- Each activation's control association.

Expected sizes:

| Matrix | Payload | Total blob |
|---|---:|---:|
| 1×1 FP16 | 2 bytes | 130 bytes |
| 256×256 FP16 | 131,072 bytes | 131,200 bytes |

**Completion:** All local serialization tests pass, including malformed input detection.

## T1.2 — Prevent another misleading successful workflow result

I identified an additional weakness during this review.

The current compiler script allows ordinary compiler rejection for most candidate graphs. Consequently, GitHub can report success even if every matmul graph is rejected.

The malformed blob error now causes failure, but other rejection reasons can still occur.

Plan:

- Validate that every expected report exists.
- Require exactly 42 expected candidate names.
- Verify recorded MIL hashes.
- Verify weight hashes for each backend.
- Separate compiler rejection from tool failure.
- Separate invalid MIL from unsupported operations.
- Require explicit reporting of both matmul controls.
- Record Apple compiler and macOS environment.
- Detect missing or undecodable HWX outputs.
- Preserve diagnostics even when compilation fails.

A legitimate compiler rejection is still a useful research result. The reporting must distinguish it from a broken experiment.

## T1.3 — Run Apple's compiler

Use only:

[.github/workflows/h13-compiler.yml](.github/workflows/h13-compiler.yml)

The existing corrected commit is unpublished, so Apple's compiler has never tested the corrected serialization.

Once published:

1. Confirm workflow SHA matches the intended commit.
2. Confirm the macOS runner is ARM64.
3. Confirm compiler dependency revisions.
4. Confirm the Apple compiler bridge digest.
5. Retrieve the generated reports.
6. Verify GitHub's artifact digest.
7. Analyze the reports locally on Asahi.

No hosted x86 testing is required.

## T1.4 — Compare decoded task descriptors

For every successful graph, inspect:

| Field | Purpose |
|---|---|
| HWX image count | Detect decomposition into separate programs |
| Task count | Detect potential operation splitting |
| Input tensor bindings | Verify graph inputs |
| Output tensor bindings | Verify output location |
| Tensor dimensions | Verify logical geometry |
| Physical strides | Identify padding and layout |
| BAR selectors | Identify memory dependencies |
| Constants | Identify activation parameters and weight storage |
| Register packets | Find changed arithmetic configuration |
| Intermediate surfaces | Identify materialized products |
| Task dependencies | Establish execution ordering |
| Weight references | Determine whether multiplication remains |

Compare each activation against its matching K=1 or K=256 control.

## T1.5 — Classify each graph accurately

Every graph should receive one of these classifications:

| Classification | Meaning |
|---|---|
| Invalid experiment | MIL or weight serialization error |
| Compiler rejected | Valid input rejected by the tested compiler |
| Undecodable | Compiler emitted output our parser cannot interpret |
| Matmul eliminated | Evidence indicates the identity multiplication was removed |
| Separate operations | Product and activation execute as separate tasks |
| Possible fusion | Descriptor evidence suggests combined arithmetic |
| Unresolved | Insufficient evidence for a reliable classification |

One HWX image or one task alone cannot establish fusion.

## T1.6 — Handle identity multiplication elimination

This is an important gap in the current experiment.

Both existing controls use identity matrices. Apple's compiler may simplify them away.

If that happens, prepare a narrowly scoped second experiment using non-identity weights:

- Scalar multiplication by a representable non-unit value.
- A nonuniform diagonal matrix.
- A sparse matrix with observable channel mixing.
- A matching plain matmul control for each new geometry.

Only add these if the first results justify them.

These experiments can establish whether the compiler preserves multiplication. Their numerical outputs must subsequently be interpreted using the actual linear transformation.

## Completion criteria

- [ ] Corrected Apple weight format verified.
- [ ] All 14 previously rejected graphs accounted for.
- [ ] Both controls analyzed.
- [ ] All twelve chains classified.
- [ ] Descriptor differences documented.
- [ ] Compiler limitations separated from experimental errors.
- [ ] No unsupported physical fusion claim.

**Blocker:** Publication and one fresh macOS compiler run.

---

# 5. T2 — Obtain the first native M1 reduction capture

**Priority:** Highest hardware priority\
**Execution:** Physical base M1 or independently reviewed base-M1 evidence

This is the central unresolved numerical question.

## Objective

Determine what the physical base-M1 ANE returns for a native one-input FP16 reduction.

We already know how several alternatives behave:

| Method | What it establishes |
|---|---|
| FreeANE matmul against ones | Physical linear arithmetic |
| Existing MAC RTL | Simulated MAC arithmetic |
| FP64 sum | Wide numerical reference |
| Apple compiler descriptor | How the operation is compiled |
| Native ANE reduction | Actual target behavior |

The last row remains missing.

## T2.1 — Review the existing width-64 package offline

Relevant files:

- [silicon/anec_reduction.py](silicon/anec_reduction.py)
- [silicon/anec_compat.py](silicon/anec_compat.py)
- [silicon/audit_h13.py](silicon/audit_h13.py)
- [docs/freeane-driver-scope.md](docs/freeane-driver-scope.md)

The existing width-64 adapter already has a defined layout.

| Property | Expected |
|---|---|
| Input | `[1,1,1,64]` |
| Input type | FP16 |
| Reduction axis | 3 |
| Input bytes | 128 |
| Logical output bytes | 2 |
| Output row allocation | 64 bytes |
| Input BAR | 5 |
| Output BAR | 4 |
| Task descriptor | 504 bytes |
| Constant allocation | 16 KiB |
| Destination fills | `0x55`, `0xaa` |

Review against the existing Apple compiler output:

- Exact task bytes and digest.
- Register packet boundaries.
- Input and output allocation bounds.
- Task termination.
- Tensor element types.
- Effective input and output strides.
- Constant section.
- Bootstrap contents.
- Every referenced allocation.

This phase requires no device submission.

## T2.2 — Establish which execution paths are actually available

There are three candidate routes.

### Route A — Existing qualified Asahi path

Search the already available M1 examples, packages and hardware receipts for a previously validated native sum.

Require evidence that the command:

- Executed on `apple,t8103`.
- Used one input.
- Used native reduction arithmetic.
- Produced the requested output shape.
- Completed on the ANE.
- Had no CPU or GPU fallback.
- Matches the reviewed descriptor.

Do not repurpose an unrelated validated command merely because its packaging is similar.

### Route B — Independent physical capture

The repository already provides a capture import protocol:

[silicon/import_sum64.py](silicon/import_sum64.py)

And an existing draft request:

[docs/issue-2-base-m1.md](docs/issue-2-base-m1.md)

An independent operator can provide:

```text
rows.json
descriptor.bin
placement.json
independently reviewed manifest SHA-256
```

This avoids changing our local driver.

The original issue concerns M1 Max. Its observations are useful comparative evidence, but the base-M1 measurement still needs T8103 provenance.

### Route C — Independently qualified experimental package

The current driver gate is:

```python
QUALIFIED = frozenset()
```

The installed driver reports DRM `0.0.0`.

A properly qualified path must establish:

- Exact kernel version.
- Exact loaded module build ID.
- Actual ABI compatibility.
- Exact command package digest.
- Relevant descriptor bounds.
- Completion semantics.
- DMA mapping containment.
- Failure and recovery behavior.
- Independent review of the execution path.

A version-number change cannot supply those guarantees.

**Driver engineering stays outside this research repository.** If qualification requires driver development, that becomes a separate decision in `~/ane_driver`.

## T2.3 — Start with the smallest possible experiment

Once a path is qualified, the first experiment should contain only two input rows.

### Row A — Basic correctness control

```python
[1] * 64
```

Expected:

```text
64.0
0x5400
```

### Row B — Arithmetic discriminator

```python
[4096] + [1] * 63
```

Predictions:

| Model | Result | FP16 bits |
|---|---:|---|
| Paper MAC | 4156 | `0x6c0f` |
| Wide sum | 4160 | `0x6c10` |

I recomputed both predictions during this review.

Run each row with both destination fills:

```text
Row A, fill 0x55
Row A, fill 0xaa
Row B, fill 0x55
Row B, fill 0xaa
```

Four completed submissions would provide the minimum numerical evidence.

### Important implementation change

The current standalone reduction adapter generates **1,096 rows per fill**.

That means executing the complete existing capture immediately would attempt 2,192 submissions.

The first qualified experiment should have a dedicated minimal capture mode, with its own verification and receipt handling, before attempting the complete corpus.

## T2.4 — Validate every capture

For each submission, retain:

- Exact input bytes.
- Input SHA-256.
- Full descriptor/package identity.
- Physical device identity.
- Destination initialization.
- Event or completion evidence.
- Raw output bytes.
- Submission count.
- Relevant kernel diagnostics.

Stop immediately on:

- Timeout.
- Driver error.
- Unexpected completion.
- Device fault.
- Wrong basic control.
- Destination-fill disagreement.
- Unexpected memory modification.

If the arithmetic discriminator returns a third value, preserve it. An unexpected numerical result may be the most interesting outcome.

## Completion criteria

- [ ] Qualified base-M1 execution path.
- [ ] Verified native one-input reduction.
- [ ] Correct ones control.
- [ ] Discriminator measured twice.
- [ ] Stable raw result across destination fills.
- [ ] Independently reviewable provenance.
- [ ] Offline replay and comparison implemented.

**Blocker:** No currently qualified native reduction execution path.

**This is the most important blocker in the project.**

---

# 6. T3 — Reverse-engineer native reduction arithmetic and implement RTL

**Priority:** P1\
**Dependency:** T2 for physical conclusions\
**Offline preparation:** Available immediately

## Objective

Develop a bit-exact reduction model covering grouping, ordering, rounding, overflow, cancellation and physical layout.

The existing linear MAC model is one hypothesis. Native reduction may use different arithmetic.

## T3.1 — Establish the original issue #2 cases

I recomputed the current model predictions:

| Input | Paper MAC | Wide sum |
|---|---:|---:|
| `[4096] + [1]*1024` | 5116 | 5120 |
| `[4096,-4096,1]*16` | 4 | 16 |
| `[4096,1,-4096]*16` | 4 | 16 |

Raw words:

| Input | Paper MAC | Wide sum |
|---|---|---|
| Width 1025 | `0x6cff` | `0x6d00` |
| Cancellation first | `0x4400` | `0x4c00` |
| Cancellation last | `0x4400` | `0x4c00` |

The physical FreeANE projection produced:

```text
5120, 16, 16
```

Those are already established linear results.

The native equivalent remains unknown.

## T3.2 — Distinguish exact logical width from padding

The original cancellation sequences contain 48 elements.

The current width-64 reduction adapter pads them with zeros.

We should measure separately:

- Native width 48.
- Width 48 padded to 64.
- Native width 64.
- Native width 1025.

Padding may change grouping or compiler scheduling.

The width-1025 question cannot be closed by a successful width-64 capture.

## T3.3 — Build a local arithmetic hypothesis comparison

Before obtaining hardware results, develop a comparison framework for candidate behaviors.

Candidate models:

| Hypothesis | Question |
|---|---|
| Sequential FP16 accumulation | Does every addition round to FP16? |
| FP32 accumulation | Are partial sums maintained at wider precision? |
| FP64 reference | What is the wide numerical result? |
| Existing paper MAC | Does reduction reuse the modeled MAC arithmetic? |
| Measured linear arithmetic | Does reduction share the measured linear overflow rules? |
| Pairwise reduction | Is accumulation organized as a tree? |
| Fixed-width grouping | Are groups independently accumulated before merging? |
| Interleaved lanes | Are values distributed across parallel accumulators? |
| Hierarchical grouping | Is a second reduction performed across partial groups? |

The purpose is to identify test vectors where these models disagree.

There is no reason to run thousands of expensive hardware experiments when a small set of carefully chosen inputs can eliminate most hypotheses.

## T3.4 — Identify reduction group boundaries

Existing generator:

[silicon/reduction.py](silicon/reduction.py)

It already sweeps around:

```text
4, 8, 16, 32, 64,
128, 256, 512, 1024
```

For each suspected boundary `B`, compare:

```text
B - 1
B
B + 1
```

Also move a cancellation triplet across each position:

```python
[0] * offset + [4096, 1, -4096]
```

Test:

- Before the boundary.
- Across the boundary.
- Immediately after the boundary.
- Mirrored signs.
- Reversed order.
- Alternating signs.
- Different magnitudes.

If the result changes at a particular position, use additional nearby probes to distinguish logical grouping from physical padding.

## T3.5 — Investigate rounding

Use exact FP16 inputs around representable boundaries:

```python
[2048, 1]
[2050, 1]
[2048, 1 - 2**-11]
[2048, 1 + 2**-10]
```

Determine whether the observed behavior is consistent with:

- Round-to-nearest-even.
- Truncation.
- Rounding after each value.
- Rounding after each group.
- Rounding only at the final output.
- Fixed-point accumulation with a final FP16 conversion.

Also test positive and negative mirrors.

## T3.6 — Investigate overflow and recovery

Start with:

```python
[32752]
[32768]
[65504, 65504]
[65504, 65504, -65504]
[16384, 16384, -16384]
[-16384, -16384, 16384]
```

Check:

- Positive overflow.
- Negative overflow.
- Finite recovery after a large intermediate value.
- Infinity propagation.
- Positive and negative infinity combinations.
- Signed zero behavior.
- Subnormal preservation.
- NaN payload behavior.

Do not automatically transfer the existing linear MAC's asymmetric overflow behavior into the native reduction model.

## T3.7 — Verify physical axes and layouts

The existing corpus contains:

```text
240 cases
139 unique shapes
3 logical axes
4 output words per case
960 output words per pass
```

Its logical arrays are rank three, while the existing width-64 descriptor is rank four and reduces axis 3.

A proper adapter must explicitly map:

- Logical axis.
- Physical tensor dimensions.
- Physical input strides.
- Physical output strides.
- Padding.
- Reduction length.
- Output ordering.

The current 42 Apple graphs cover selected widths and a specific reduction axis.

They do **not** automatically provide native commands covering every shape in the 240-case corpus.

Only request additional Apple compiler shapes after determining which ones are necessary.

## T3.8 — Freeze the numerical oracle

Once the measurements distinguish the models:

1. Fit the candidate arithmetic to a designated discovery subset.
2. Reserve other shapes and values for validation.
3. Predict the held-out outputs before comparing them.
4. Record every mismatch.
5. Refine only when the evidence supports the change.
6. Preserve the old MAC model independently.

This avoids fitting a universal arithmetic claim to a small collection of special cases.

## T3.9 — Implement native reduction RTL

Proposed files, subject to the measured architecture:

```text
silicon/m1_reduction.py
rtl/m1/reduce_engine.sv
oracle/test_m1_reduction.py
```

Possible RTL components:

- Input unpacking.
- Lane distribution.
- Group accumulator.
- Partial-sum merge.
- Intermediate rounding.
- Overflow classification.
- Final FP16 conversion.
- Output-valid handling.
- End-of-reduction handling.

Verify:

- Continuous input.
- Random input bubbles.
- Back-to-back reductions.
- Different widths.
- Partial final groups.
- Reset between reductions.
- Output ordering.
- Supported exceptional values.

The existing MAC reduction simulation already passes its paper-model tests. Keep that as a regression control.

## T3.10 — Evaluate GGML `SUM_ROWS`

Only after physical and RTL agreement:

Compare:

| Implementation | Measurement |
|---|---|
| CPU GGML | Baseline |
| Existing projection-based sum | Existing ANE alternative |
| Native reduction | Candidate |
| RTL model | Numerical verification |

Measure:

- Correctness.
- Warm median latency.
- P95 latency.
- Cold preparation time.
- Submission count.
- Input packing.
- Output conversion.
- Fallback behavior.

Test this through local harnesses in this repository. Any changes to FreeANE or llama.cpp would be a separate task requiring explicit scope.

## Completion criteria

- [ ] Original three issue cases measured natively.
- [ ] Width grouping characterized.
- [ ] Axis and stride behavior verified.
- [ ] Rounding model established.
- [ ] Overflow and exceptional values characterized.
- [ ] Independent validation corpus passes.
- [ ] RTL matches supported native measurements bit-for-bit.
- [ ] GGML performance and fallback decision documented.

**Blocker:** T2 and separately qualified commands for additional shapes.

---

# 7. T4 — Six standalone and fused activation functions

**Priority:** P1\
**Dependency:** Compiler analysis and operation-specific hardware qualification

## Objective

Obtain the physical M1 transfer function for every possible FP16 encoding.

| Activation | Standalone | Fused |
|---|---|---|
| SiLU | Pending | Pending |
| tanh | Pending | Pending |
| GELU | Pending | Pending |
| exp | Pending | Pending |
| erf | Pending | Pending |
| softplus | Pending | Pending |

The existing measured ReLU, sigmoid, square and composed sigmoid multiplication remain controls.

## T4.1 — Inventory existing evidence

For every operation, record:

- Existing M1 hardware table.
- Existing M2 hardware table.
- Existing Apple H13 compiler reference.
- Locally reconstructed descriptor.
- Available physical execution package.
- Known task count.
- Known intermediate surfaces.
- Current qualification status.

This should prevent repeatedly rediscovering the same missing commands.

## T4.2 — Audit standalone descriptors

The Apple compiler has already decoded additional erf and softplus graphs.

Existing compiler observations:

| Operation | Tasks |
|---|---|
| Square | 504 + 504 bytes |
| erf | 628 bytes |
| rsqrt | 628 bytes |
| softplus | 628 + 628 + 504 bytes |

Inspect the complete task chain for:

- Lookup table constants.
- Arithmetic registers.
- Input and output layouts.
- Intermediate buffers.
- Task termination.
- Activation-specific configuration.
- Channel and width restrictions.

An existing decoder designed around a 504-byte reduction task cannot automatically validate a 628-byte activation task.

## T4.3 — Fix the capture strategy before using hardware

I found a practical limitation in:

[silicon/activation_probe.py](silicon/activation_probe.py)

For the six new operations, the current acquisition function attempts both modes:

```python
for mode in MODES:
    ...
```

That unnecessarily couples standalone availability to fused availability.

The plan should permit:

- Standalone-only capture.
- Fused-only capture.
- Comparison of independently acquired captures.
- Complete paired comparison when both exist.

Otherwise a valid standalone operation could remain unmeasured simply because fusion is unavailable.

Each capture should retain its own identity and provenance.

## T4.4 — Capture every FP16 encoding

Generate the complete domain as raw words:

```python
np.arange(65536, dtype="<u2")
```

Preserve:

- Positive zero.
- Negative zero.
- Positive normals.
- Negative normals.
- Subnormals.
- Positive infinity.
- Negative infinity.
- Quiet NaNs.
- Signaling NaNs.
- NaN payloads.

Avoid converting through Python floats when preparing inputs.

For each qualified operation and mode:

1. Fill destination with `0x55`.
2. Execute the entire input domain.
3. Save raw output words.
4. Fill destination with `0xaa`.
5. Repeat.
6. Compare every word.
7. Preserve any mismatch.

Total target:

```text
6 operations
× 2 modes
× 65,536 inputs
× 2 fills
= 1,572,864 output words
```

## T4.5 — Establish genuine fused execution

The existing fused probe assumes:

```text
x @ [[1]]
    ↓
activation
```

There are three possible outcomes.

### Outcome A — K=1 multiplication survives

Use the reviewed scalar command, provided its descriptor establishes the intended multiplication and activation.

### Outcome B — K=1 disappears, K=256 survives

Do not silently substitute a 256-wide identity matrix and claim identical scalar semantics.

The width-256 execution introduces additional products, accumulation ordering, exceptional-value behavior and possible intermediate rounding.

Develop a separate geometry-specific validation method.

### Outcome C — Compiler emits separate operations

Report the operation as a composed chain.

Measure it if independently qualified, but leave the fused TODO open.

## T4.6 — Separate multiplication effects from activation effects

For every fused candidate, compare:

```text
A = standalone(x)

B = measured_matmul(x)

C = standalone(B)

D = measured_fused(x)
```

Then evaluate:

| Comparison | Interpretation |
|---|---|
| A versus D | Total difference between direct and fused paths |
| x versus B | Changes introduced by multiplication |
| C versus D | Differences beyond the standalone lookup at measured MAC output |

Possible explanations for `C != D` include:

- Intermediate precision.
- Different rounding.
- Different activation implementation.
- Different exceptional-value handling.
- Incorrect assumed geometry.

These require separate investigation.

The existing M2 results are useful references for this methodology. They cannot establish M1 behavior.

## T4.7 — Build implementation models

Once tables are available, begin with exact raw-word lookup models.

Then investigate compact implementations where justified:

- Piecewise polynomials.
- Lookup tables.
- Range reduction.
- Coefficient extraction.
- Saturation thresholds.
- Exceptional-input handling.

A complete table is sufficient to establish the numerical transfer function. It does not establish the internal physical circuit.

## T4.8 — RTL verification

For each operation:

- Compare all 65,536 inputs.
- Test pipeline bubbles.
- Test back-to-back values.
- Test reset.
- Test sign and exceptional cases.
- Record exact mismatch counts.
- Preserve separate standalone and fused expectations.

## Completion criteria

- [ ] Six independently verified standalone tables.
- [ ] Six verified fused tables, where genuine fusion exists.
- [ ] Explicit documentation of unsupported or unresolved fusion.
- [ ] Destination fills agree.
- [ ] Multiplication effects separated from activation effects.
- [ ] Numerical oracles verified.
- [ ] RTL comparison completed for implemented operations.

**Blocker:** Qualified standalone and fused commands.

**Useful work now:** Descriptor comparison, capture-mode separation and numerical comparison preparation.

---

# 8. T5 — RMSNorm and softmax characterization

**Priority:** P1\
**Dependency:** T3 and selected T4 operations

## Objective

Determine the real numerical behavior of normalization pipelines and identify which operations are worth offloading.

The existing offline probes already provide a substantial baseline.

## T5.1 — Use the existing normalization corpus

File:

[silicon/norm_probe.py](silicon/norm_probe.py)

Verified during review:

```text
198 stage tensors per numerical model
396 required hardware arrays across both fills
```

Existing ordinary widths:

```text
192, 768, 4096
```

Existing boundary widths:

```text
3, 4, 5
31, 32, 33
127, 128, 129
1023, 1024, 1025
```

These already cover substantial rounding and grouping questions.

No need to invent another large random corpus initially.

## T5.2 — Characterize the required primitive operations

| Primitive | Current state |
|---|---|
| Square | Measured exhaustively |
| Native mean | Pending |
| Native max | Pending |
| Native sum | Pending |
| rsqrt | Pending |
| exp | Pending |
| Elementwise multiplication | Existing validated controls |
| Subtraction/division | Require operation-specific verification |

The measured square table should be reused.

## T5.3 — RMSNorm intermediate measurements

For RMSNorm:

\[
y_i=\frac{x_i}{\sqrt{\operatorname{mean}(x^2)+\epsilon}}
\]

Capture the following stages independently where possible:

```text
input
  ↓
square
  ↓
mean_square
  ↓
epsilon_added
  ↓
scale
  ↓
rmsnorm
```

Check precisely:

- When square results round to FP16.
- How the mean is accumulated.
- How the divisor is represented.
- Whether epsilon is FP16 or wider.
- Whether rsqrt includes epsilon internally.
- Whether intermediate values are materialized.
- Where multiplication rounds.

### Important epsilon distinction

The compiler has already produced both:

```text
rsqrt(x, epsilon=0)
rsqrt(x, epsilon=1e-6)
```

These are mathematically different operations.

Measure and label them independently.

The existing offline analysis already shows:

```text
At zero:

Wide epsilon result:       1000
Rounded epsilon result:   993.5
```

That makes zero a particularly useful diagnostic input.

## T5.4 — Softmax intermediate measurements

For stable softmax:

\[
m=\max(x)
\]

\[
e_i=\exp(x_i-m)
\]

\[
y_i=\frac{e_i}{\sum_j e_j}
\]

Capture:

```text
input
  ↓
reduce_max
  ↓
shifted
  ↓
exp
  ↓
sum_exp
  ↓
softmax
```

Test:

- Equal logits.
- Tied maxima.
- Extremely large positive values.
- Extremely negative values.
- Underflow.
- Signed zero.
- Infinities.
- NaNs.
- Long rows.
- Rows crossing reduction boundaries.

## T5.5 — Separate staged graphs from actual fused graphs

This is another subtle point.

Capturing an intermediate may cause the compiler to introduce a memory write and an FP16 rounding boundary.

Therefore, measure separately:

1. Independent primitive graphs.
2. Graphs deliberately exposing intermediate outputs.
3. End-to-end normalization graphs.

A sequence of individually measured primitives may behave differently from the end-to-end graph.

Preserve those distinctions in reports.

## T5.6 — Improve incremental capture support

The current normalization importer requires all 396 arrays.

This is appropriate for a completed capture, but cumbersome during incremental research.

Plan:

- Preserve the strict full-capture importer.
- Allow separately identified partial primitive measurements.
- Validate each available stage independently.
- Clearly mark missing stages.
- Never fill absent hardware results with simulated tensors.
- Merge only compatible receipts with verified provenance.
- Require the complete archive for final normalization claims.

## T5.7 — Compare numerical models

Evaluate at least:

| Model | Description |
|---|---|
| Wide | FP64 arithmetic reference |
| Half | FP16 storage after every stage |
| Measured square | Substitute physical M1 square results |
| Measured primitives | Substitute available physical operations |
| Complete physical pipeline | Actual end-to-end measurement |

For every stage record:

- Exact differing word count.
- First differing input.
- Maximum finite absolute error.
- Relative error where meaningful.
- ULP differences.
- Finite-to-nonfinite transitions.
- Signed-zero changes.
- NaN changes.

The existing pure offline numbers remain useful baselines:

| Operation | Changed outputs from intermediate FP16 rounding |
|---|---:|
| RMSNorm | 48,551 / 161,792 |
| Softmax | 106,524 / 161,792 |

## T5.8 — Benchmark actual offload value

Compare CPU and available ANE implementations across representative shapes.

Include:

- Input packing.
- Preparation time.
- Number of submissions.
- Execution time.
- Intermediate transfers.
- Output conversion.
- End-to-end latency.
- Warm median and P95.
- Fallback costs.

Particularly distinguish:

- Single-token decoding.
- Multi-token prefill.
- Small model widths.
- Large model widths.

A mathematically correct operation may still be slower to offload because of submission overhead.

## T5.9 — Regression and fallback

For any proposed integration:

- Supported shapes use the tested path.
- Unsupported shapes fall back.
- Unsupported data types fall back.
- Execution failures propagate appropriately.
- Numerical behavior meets a predefined acceptance criterion.
- Existing linear behavior remains unchanged.

Only repeat the full model replay when these implementations become candidates for actual model execution.

## Completion criteria

- [ ] Native mean, max and rsqrt measured.
- [ ] Required exp and sum behavior characterized.
- [ ] RMSNorm intermediate stages measured.
- [ ] Softmax intermediate stages measured.
- [ ] Complete physical graph compared against staged models.
- [ ] Fallback correctness verified.
- [ ] End-to-end performance measured.
- [ ] Offloading recommendation justified.

**Blocker:** Native primitive execution and intermediate traces.

---

# 9. T6 — DMA overlap, SRAM banking and tile stalls

**Priority:** P2\
**Dependency:** Independent hardware observability

## Objective

Explain the actual hardware timing mechanisms instead of merely predicting observed latency.

## Existing verified performance evidence

We have already confirmed the large-weight slowdown in both forward and reverse measurement order.

| Weight size | Whole/split time ratio |
|---|---:|
| 60 MiB | 0.93× |
| 64 MiB | 0.94× |
| 68 MiB | 1.24× |
| 72 MiB | 1.55× |

Also already completed:

- 276,824,064 timed output words verified.
- 1,344 timed submissions.
- Driver stage profiling.
- Warm-call latency fitting.
- Held-out validation.
- Large-weight estimator warning.

There is no reason to repeat these exact measurements.

## T6.1 — Inventory observable timing sources

I checked the current Linux performance sources:

```text
apple_firestorm_pmu
apple_icestorm_pmu
breakpoint
kprobe
software
tracepoint
uprobe
```

No ANE PMU is exposed here.

Investigate existing documented, supported sources:

- Existing driver profiling hooks.
- Existing task completion timestamps.
- Available kernel tracepoints.
- Published ANE hardware documentation.
- Existing hardware timing receipts.
- Existing task-manager instrumentation.

Keep this read-only unless a separately approved driver task is necessary.

## T6.2 — Identify what each measurement can establish

| Measurement | Can establish |
|---|---|
| Userspace wall time | Total application latency |
| Submission ioctl duration | Aggregate driver and execution time |
| Driver enqueue timing | Host-side enqueue cost |
| Driver completion wait | Aggregate waiting duration |
| Individual task timestamps | Relative task scheduling, if exposed |
| DMA counters | Actual transfer behavior, if available |
| SRAM conflict counters | Bank conflict behavior, if available |
| Compute utilization counters | Arithmetic occupancy, if available |

A short driver wait or a sharp latency change cannot independently establish DMA overlap.

## T6.3 — Use targeted experiments only when informative

If supported timing information becomes available, run controlled experiments:

### DMA overlap

Keep arithmetic approximately fixed while varying transfer volume.

Compare observed behavior against:

\[
T_{\mathrm{serial}}=T_{\mathrm{DMA}}+T_{\mathrm{compute}}
\]

\[
T_{\mathrm{overlap}}\approx\max(T_{\mathrm{DMA}},T_{\mathrm{compute}})
\]

These models are hypotheses. Confirm the interpretation using independent timing evidence.

### SRAM banking

Compare supported geometries with:

- Similar arithmetic work.
- Similar total transfer volume.
- Different row pitches.
- Different alignment.
- Different legal matrix dimensions.

Control compiler scheduling and physical layout changes.

### Tile stalls

Where task-level telemetry exists:

- Identify boundaries between tasks.
- Compare task start and completion timestamps.
- Measure idle intervals.
- Correlate stalls with tile size.
- Check repeated measurements for consistency.

Avoid drawing hardware-specific conclusions from ordinary runtime noise.

## T6.4 — Preserve estimator boundaries

The current latency estimator can remain useful regardless of whether the internal hardware mechanism is identified.

Maintain separate labels for:

- Measured latency.
- Empirical prediction.
- Hypothetical scheduling.
- Verified hardware mechanism.

## Completion criteria

- [ ] Supported internal measurement source identified.
- [ ] DMA behavior independently characterized.
- [ ] Banking hypothesis tested with appropriate evidence.
- [ ] Tile-stall behavior identified.
- [ ] Timing model validated against independent measurements.

**Blocker:** Internal timing evidence is unavailable through the currently exposed interfaces.

**Stop condition:** If no appropriate telemetry is available, keep this TODO open. Avoid spending time on endless wall-clock sweeps.

---

# 10. GitHub Actions cleanup — supporting work only

This should be handled before the next publication to avoid another unnecessary x86 run.

My review confirmed that both workflows still have automatic hosted Linux triggers.

| Workflow | Current behavior | Proposed behavior |
|---|---|---|
| [ci.yml](.github/workflows/ci.yml) | Push, PR, daily schedule | Manual only |
| [freeane.yml](.github/workflows/freeane.yml) | Push, PR, daily schedule, manual | Manual only |
| [h13-compiler.yml](.github/workflows/h13-compiler.yml) | Relevant path changes and manual | Preserve |

Before changing triggers:

1. Inventory which local commands correspond to the hosted tests.
2. Preserve those commands and dependency pins.
3. Check whether any required repository checks depend on automatic CI.
4. Preserve existing protected hardware and FPGA workflow safeguards.
5. Remove unnecessary automatic execution.
6. Run local workflow lint.
7. Verify that the Apple compiler still triggers on relevant changes.

This concerns only `~/Apple-Neural-Engine`.

No changes to `~/freeane` or other external repositories.

This is a small supporting change, not another research TODO.

---

# 11. FPGA work — separate branch

The FPGA checklist remains on `feat/fpga`.

| Task | Blocker |
|---|---|
| Physical smoke test | Vivado, hw_server, DLC10, XC7K480T YPCB |
| Bulk RTL verification | Routed design and physical JTAG |
| Verilator versus FPGA benchmark | Working physical replay |
| SmolLM2 layer replay | Verified board, bitstream and transfer path |

Existing local FPGA branch:

```text
910b048
```

Remote:

```text
168ef56
```

No FPGA implementation changes should enter `main` during the numerical research.

When physical hardware becomes available, the FPGA branch can consume the verified numerical models and test vectors.

---

# 12. Exact execution order I recommend

This is the order I would follow when work resumes.

## Phase A — Immediately doable on Asahi

| Order | Work | Expected deliverable |
|---:|---|---|
| 1 | Align automatic CI triggers with local-testing preference | No unnecessary hosted Linux runs |
| 2 | Harden Apple report validation | Reliable compiler result classification |
| 3 | Implement local descriptor comparison for matmul controls | Offline analysis report |
| 4 | Prepare minimal width-64 reduction capture mode | Four-submission probe, still gated |
| 5 | Develop reduction hypothesis comparison | Small discriminating vector set |
| 6 | Separate standalone and fused activation acquisition | Independent capture support |
| 7 | Prepare partial normalization trace validation | Incremental measurement support |
| 8 | Review existing supported timing sources | Precise observability assessment |
| 9 | Run affected local regression suites | Verified changes |

No experimental hardware commands are needed for Phase A.

## Phase B — One required hosted macOS run

| Order | Work |
|---:|---|
| 10 | Publish reviewed main commits |
| 11 | Run Apple H13 compiler |
| 12 | Verify artifact digest and revisions |
| 13 | Analyze both controls and twelve activation chains |
| 14 | Decide whether a non-identity follow-up experiment is necessary |

Only request another macOS run if the first one reveals a specific unanswered compiler question.

## Phase C — Resolve native hardware qualification

| Order | Work |
|---:|---|
| 15 | Review any existing qualified T8103 execution evidence |
| 16 | Import an independent capture if available |
| 17 | Establish exact operation-specific qualification |
| 18 | Execute minimal native reduction control |
| 19 | Verify results and kernel health |
| 20 | Expand only after the minimum experiment succeeds |

## Phase D — Numerical discovery

| Order | Work |
|---:|---|
| 21 | Native cancellation and width-1025 cases |
| 22 | Grouping, rounding and overflow |
| 23 | Additional axes and physical layouts |
| 24 | Standalone activation measurements |
| 25 | Fused activation measurements |
| 26 | Normalization primitive measurements |
| 27 | Complete RMSNorm and softmax graphs |

## Phase E — RTL and integration

| Order | Work |
|---:|---|
| 28 | Freeze measured numerical oracles |
| 29 | Implement supported RTL operations |
| 30 | Verify against independent captured test vectors |
| 31 | Benchmark CPU versus ANE alternatives |
| 32 | Validate fallback behavior |
| 33 | Repeat relevant model and integration regression |
| 34 | Remove completed TODO entries |

---

# 13. Verification policy

Every meaningful change should have a corresponding verification level.

| Change | Required verification |
|---|---|
| Documentation | Link checks, factual consistency, `git diff --check` |
| Compiler generator | Local unit tests, deterministic MIL and weight hashes |
| Descriptor parser | Existing real reports and malformed fixtures |
| Capture harness | Simulated device access, negative cases, compatibility gate |
| Numerical oracle | Independent vectors and raw-word comparisons |
| RTL change | Verilator lint, targeted simulation, regression |
| Qualified hardware capture | Dual fills, provenance, completion and kernel diagnostics |
| Integration change | Local GGML and relevant model replay |
| Workflow change | Local actionlint and trigger review |

For each completed task, document:

```text
Objective
Files changed
Hardware or simulation source
Exact revision
Commands executed
Expected result
Observed result
Mismatch count
Remaining uncertainty
```

A task is complete only when its actual research question has been answered.

---

# 14. What genuinely needs your intervention

| Requirement | When needed |
|---|---|
| GitHub publication or working authentication | Corrected Apple compiler run |
| Independently qualified native execution path | Experimental native captures |
| Approval for external issue communication | If requesting independent captures publicly |
| Separate driver work decision | Only if existing execution paths cannot be qualified |
| Physical FPGA equipment | FPGA branch work |
| Internal timing instrumentation | Definitive P2 characterization |

Everything else in Phase A is locally actionable.

---

## Final assessment

The current project has three major unresolved technical questions:

1. **What arithmetic does native M1 reduction actually implement?**
2. **How does the M1 implement standalone and genuinely fused activations?**
3. **Which measured behaviors can be reproduced accurately in RTL and profitably offloaded?**

The Apple compiler, driver qualification, normalization probes and timing studies exist to answer those questions.

I would prioritize **native reduction evidence and numerical discrimination** above further infrastructure work.

**No files, branches, workflows, drivers or external repositories were modified during this review.** This turn was limited to reviewing the actual state, independently checking existing evidence, and preparing the execution plan.

</details>

<details>
<summary>macOS runners and microbenchmarks</summary>

**Question**

is macos 15 runner too old?, do u need to design microbenmarks to help the tasks?

**Astra Medium**

## 1. Is macOS 15 too old?

**It's an older compiler environment, but still valuable for our M1 research. I recommend testing macOS 26 alongside it.**

I checked the actual environment from our previous GitHub artifact:

| Component | Previous compiler run |
|---|---|
| Runner | `macos-15` |
| Architecture | ARM64 |
| macOS | 15.8.3 |
| SDK | 15.5 |
| Xcode | 16.4 |
| ANECompiler | 8.5.5 |
| ANE target | H13 subtype 4 |

GitHub currently provides both ARM64 environments, according to its [official runner inventory](https://github.com/actions/runner-images).

| Runner | Purpose | Recommendation |
|---|---|---|
| `macos-15` | Established compiler baseline | Keep |
| `macos-26` | Newer Apple compiler | Add comparison |
| `macos-latest` | Moving environment | Avoid for reproducibility |
| `xcode-27` | Additional compiler environment | Unnecessary currently |

### Why compare compiler generations?

Apple may have changed:

- Operator support.
- Activation fusion decisions.
- Reduction scheduling.
- Lookup table coefficients.
- Intermediate precision.
- Tensor layouts and padding.
- Task decomposition.
- Memory scheduling.
- H13-specific optimizations.

The physical M1 remains the same. Compiler differences could help us distinguish hardware capabilities from compiler decisions.

Our existing macOS 15 compiler already reproduced the reference width-64 sum, mean and max task streams byte-for-byte. That's a useful baseline worth preserving.

The 14 previous compilation failures were caused by our malformed weight headers. We have no evidence that macOS 15 caused those failures.

### Recommended workflow

Run the corrected compiler probes once against both environments:

```yaml
strategy:
  fail-fast: false
  matrix:
    os:
      - macos-15
      - macos-26

runs-on: ${{ matrix.os }}
```

Upload separate artifacts:

```text
h13-compiler-macos-15-<SHA>
h13-compiler-macos-26-<SHA>
```

Then compare everything locally on Asahi.

The comparison must accommodate legitimate compiler changes. A different descriptor from macOS 26 shouldn't automatically prevent collecting the remaining probes.

After establishing whether the newer compiler provides additional useful coverage, select one primary environment for routine compilation. Avoid permanently doubling hosted execution without justification.

---

## 2. Do we need microbenchmarks?

**Absolutely. Targeted microbenchmarks are probably the most productive remaining research work.**

We already have numerical test generators and performance benchmarks, but there are gaps between testing correctness and discovering how the hardware works.

I'd organize the work into three categories:

| Category | Execution | Purpose |
|---|---|---|
| Compiler microprobes | GitHub macOS | Discover lowering, fusion and descriptor behavior |
| Numerical microbenchmarks | Physical Asahi M1 | Discover arithmetic and precision |
| Performance microbenchmarks | Physical Asahi M1 | Discover scheduling and performance characteristics |

Every microbenchmark should answer a specific question and have a control experiment.

# 3. Proposed compiler microbenchmarks

These require Apple's proprietary compiler but no physical macOS ANE.

## C1 — Matmul elimination and fusion

Our current identity matrices are potentially problematic because the compiler may eliminate multiplication.

Test:

| Weight configuration | Purpose |
|---|---|
| Identity | Existing control |
| Scalar 0.5 | Detect simple scaling optimization |
| Scalar 1.5 | Detect nontrivial multiplication |
| Nonuniform diagonal | Detect channel-specific arithmetic |
| Permutation matrix | Detect data rearrangement |
| Sparse mixed matrix | Require cross-channel arithmetic |
| Dense nonuniform matrix | Establish general matmul behavior |

Initially use a small representative subset, with matching plain matmul controls.

Compare:

```text
matmul
activation
matmul → activation
```

This helps determine whether an activation is fused, separated, simplified or rejected.

## C2 — Reduction scheduling boundaries

Compile reductions at carefully selected widths:

```text
3, 4, 5
7, 8, 9
15, 16, 17
31, 32, 33
47, 48, 49
63, 64, 65
127, 128, 129
255, 256, 257
511, 512, 513
1023, 1024, 1025
2047, 2048, 2049
4095, 4096, 4097
```

Reuse existing references wherever available.

Compare:

- Register fields that change with width.
- Task count transitions.
- Intermediate allocations.
- Physical stride transitions.
- Reduction grouping indicators.
- Constant changes.

Start with sum. Expand mean and max only where the results justify it.

## C3 — Reduction axis mapping

Hold the number of elements constant while changing which dimension is reduced.

```text
[1, 1, 1, 64]
[1, 1, 64, 1]
[1, 64, 1, 1]
```

Then introduce independent output rows.

Questions:

- Which axes execute directly?
- Which require transpose tasks?
- Which require intermediate surfaces?
- Are physical layouts different?
- Does the compiler partition long reductions?

This directly supports the existing three-axis reduction corpus.

## C4 — Normalization fusion

Compile incrementally:

```text
square
square → mean
square → mean → add epsilon
square → mean → add epsilon → rsqrt
square → mean → add epsilon → rsqrt → multiply
```

And:

```text
max
max → subtract
max → subtract → exp
max → subtract → exp → sum
max → subtract → exp → sum → divide
```

Compare each successive graph.

This can reveal where the compiler introduces intermediate buffers and where it combines operations.

## C5 — Activation constants and lookup tables

Compile each activation at multiple supported shapes.

Compare constant sections across:

- Operations.
- Channel counts.
- Tensor widths.
- macOS compiler generations.

Identical constants across changing geometries could help isolate activation parameters from scheduling information.

---

# 4. Proposed numerical hardware microbenchmarks

These require qualified physical execution for the respective operations.

## N1 — Accumulator precision fingerprint

Use a large value followed by small increments.

```python
[4096] + [1] * 63
[4096] + [0.5] * 63
[4096] + [0.25] * 63
[4096] + [0.125] * 63
```

Vary both magnitude and increment.

Purpose:

- Detect lost small contributions.
- Estimate intermediate precision.
- Distinguish accumulation strategies.
- Identify rounding boundaries.

## N2 — Reduction order fingerprint

Use the same three numbers in different orders:

```python
[4096, -4096, 1]
[4096, 1, -4096]
[1, 4096, -4096]
```

Repeat and reposition them.

Mathematically, all three produce one. Differences reveal sensitivity to arithmetic ordering.

## N3 — Parallel lane and grouping discovery

Move a cancellation triplet through an otherwise zero-filled input.

```python
x = np.zeros(256, dtype=np.float16)

x[i]     = 4096
x[i + 1] = 1
x[i + 2] = -4096
```

Sweep `i`.

Look for periodic changes around:

```text
4, 8, 16, 32, 64, 128
```

Periodic behavior could indicate grouping boundaries or parallel accumulators. Additional experiments would distinguish these explanations.

## N4 — Overflow and recovery

Test both signs and varying prefix magnitudes.

```python
[16384, 16384, -16384]
[-16384, -16384, 16384]
[32768, -32768, 1]
[65504, 65504, -65504]
```

Purpose:

- Determine whether overflow is recoverable.
- Identify asymmetric signed limits.
- Compare native reduction against measured linear behavior.
- Characterize infinity propagation.

## N5 — Subnormal and exceptional-value behavior

Test:

```text
+0
-0
Smallest subnormal
Largest subnormal
Smallest normal
Largest finite
+Inf
-Inf
Quiet NaN
Signaling NaN
```

Measure:

- Flush-to-zero behavior.
- Signed zero preservation.
- NaN canonicalization.
- NaN payload propagation.
- Exceptional-value precedence.

## N6 — Activation transfer functions

Continue with the existing exhaustive FP16 approach:

```text
65,536 inputs
× 6 activations
× 2 execution modes
× 2 destination fills
```

Additionally analyze:

- Monotonicity.
- Saturation thresholds.
- Discontinuities.
- Maximum ULP error.
- Approximation interval boundaries.
- Symmetry.
- Changes introduced by the preceding MAC.

These results could support more compact RTL implementations than full lookup tables.

## N7 — RMSNorm epsilon precision

Use constant rows:

```text
0
2^-24
2^-20
2^-16
2^-12
2^-10
2^-8
1
256
```

Compare:

```text
rsqrt(mean + epsilon)
rsqrt(mean, epsilon)
```

We already know the offline predictions disagree at zero:

| Model | Scale |
|---|---:|
| Wide epsilon | 1000 |
| FP16-rounded epsilon | 993.5 |

This makes the zero row especially valuable.

## N8 — Softmax invariance

Softmax is mathematically invariant to adding a constant to every input.

Test representable input pairs:

```text
[0, 1, 2, 3]
[8, 9, 10, 11]
[128, 129, 130, 131]
```

Also test:

- Equal logits.
- One dominant logit.
- Two tied maxima.
- Long rows of identical values.
- Exponential underflow.
- Sum accumulation error.

These help isolate numerical differences at subtraction, exponentiation, reduction and normalization stages.

---

# 5. Proposed performance microbenchmarks

Some of these can use our existing validated linear commands immediately.

## P1 — Locate the precise 64 MiB transition

Our previous measurements established a slowdown between 64 and 68 MiB.

A finer sweep could establish whether the transition is abrupt or gradual.

For K=4096:

| N | Weight size |
|---:|---:|
| 8064 | 63 MiB |
| 8128 | 63.5 MiB |
| 8160 | 63.75 MiB |
| 8192 | 64 MiB |
| 8224 | 64.25 MiB |
| 8256 | 64.5 MiB |
| 8320 | 65 MiB |
| 8448 | 66 MiB |
| 8704 | 68 MiB |

Repeat with different K values and comparable weight sizes.

This would improve the latency estimator and help identify the transition shape. It cannot independently establish the physical cause.

**Available now on Asahi.**

## P2 — Constant arithmetic, varying matrix geometry

Hold the total number of weights constant.

For example:

| K | N | FP16 weights |
|---:|---:|---:|
| 2048 | 16384 | 64 MiB |
| 4096 | 8192 | 64 MiB |

Compare supported geometries with equivalent arithmetic work.

Measure:

- Driver time.
- Conversion time.
- End-to-end latency.
- Effective weight bandwidth.
- Submission count.

This helps characterize sensitivity to matrix geometry.

**Available now for supported shapes.**

## P3 — Batch occupancy

Vary the number of logical rows:

```text
1, 2, 4, 8, 16, 24, 31, 32,
33, 48, 63, 64, 65, 96, 128
```

Determine:

- Fixed submission overhead.
- Cost of partially filled batches.
- Effective throughput.
- Decode versus prefill behavior.
- Batch boundary penalties.

We already have related measurements in the latency corpus. First analyze those and collect only missing cases.

## P4 — Weight reuse and working-set size

Compare:

```text
A A A A A A
A B A B A B
A B C A B C
A B C D A B C D
```

Using independently verified outputs for every projection.

This could reveal sensitivity to weight reuse, memory locality or mapping behavior.

We have already verified A/B/A correctness, providing a useful starting point for a timing experiment.

## P5 — Tile-count overhead

Hold the mathematical operation constant.

Compare:

```text
1 full projection
2 half projections
4 quarter projections
8 smaller projections
```

Measure:

- Preparation time.
- Additional submissions.
- Weight traffic estimate.
- Output joining.
- Total latency.
- Numerical differences caused by scaling boundaries.

Our previous work covered one versus two. Extending this makes sense only where it can improve tile selection.

## P6 — DMA overlap and SRAM banking

This remains conditional on sufficient observability.

Microbenchmarks can identify performance patterns consistent with particular hardware mechanisms, but claiming actual DMA overlap or SRAM bank counts requires stronger evidence.

We should keep the distinction explicit.

---

# 6. A particularly useful addition: automatic experiment selection

Instead of executing every possible input, we can use competing numerical models to select the most informative inputs.

For example:

| Input | Paper MAC | Wide sum | Useful discriminator? |
|---|---:|---:|---|
| `[1]*64` | 64 | 64 | Control |
| `[4096]+[1]*63` | 4156 | 4160 | Yes |
| `[4096]+[1]*1024` | 5116 | 5120 | Yes |
| `[4096,-4096,1]*16` | 4 | 16 | Yes |

Implement a local Python tool that:

1. Generates candidate numerical inputs.
2. Evaluates every candidate arithmetic model.
3. Groups inputs by their predicted outcomes.
4. Selects a small set that distinguishes the most models.
5. Reserves independent inputs for verification.
6. Reports which hypotheses remain indistinguishable.

This requires no new hardware commands or macOS compiler access.

It would substantially improve the efficiency of later physical experiments.

---

# 7. Recommended priority

| Order | Work | Environment | Blocked? |
|---:|---|---|---|
| 1 | Numerical hypothesis and experiment selection | Asahi CPU | No |
| 2 | Apple descriptor comparison tooling | Asahi CPU | No |
| 3 | Non-identity matmul compiler controls | Asahi preparation | No |
| 4 | Reduction and normalization compiler probes | Asahi preparation | No |
| 5 | macOS 15 versus 26 compiler comparison | GitHub macOS | Publication |
| 6 | Fine-grained 64 MiB transition | Asahi ANE | No |
| 7 | Weight reuse timing | Asahi ANE | No |
| 8 | Native numerical microbenchmarks | Asahi ANE | Qualification |
| 9 | Measured numerical RTL | Local Verilator | Native captures |
| 10 | Internal DMA and banking verification | Asahi ANE | Observability |

## My recommendation

Before the next GitHub push, prepare the most informative compiler microprobes locally so that a single dual-version macOS workflow can answer several research questions.

Meanwhile, use Asahi for numerical hypothesis testing and targeted performance experiments through the existing validated command paths.

**We should spend more effort designing experiments that distinguish possible hardware behaviors, and less effort repeating broad regression suites that already pass.**

No repository changes or hardware submissions were made during this review.

</details>

<details>
<summary>Local ANE repositories and revised priorities</summary>

**Question**

did u check the ane related repos in ~, to help our tasks or our repo in general

**Progress update**

I checked several of them earlier, but I hadn’t done a systematic review of `~`. I’ll check the local checkouts for reusable probes, compiler results, and physical M1 evidence, and flag where they could save us work. I’ll keep them read-only.

**Progress update**

I found a significant lead I missed earlier: `~/ane/gpt2/training` contains one-input `reduce_sum` kernels, saved Apple M1 fixtures, and a record of exact Asahi replay. They reduce 32 rows along axis 2. I’ll check the file hashes and compare the saved outputs against our arithmetic models before drawing conclusions.

**Astra Medium**

I checked several previously, but **I hadn't systematically reviewed all the ANE-related repositories in `~`. That was a significant oversight.**

I just performed a broader read-only review and found existing hardware evidence that materially changes our research plan.

# 1. Most important discovery: existing native M1 reductions

In `~/ane/gpt2/training/`, we already have compiled native reduction kernels, physical M1 fixtures and successful Asahi execution records.

For example:

```text
~/ane/gpt2/training/aneforge/kernels/
├── layernorm_32_768_backward_dbeta/
├── linear_32_3072_768_backward_db/
├── linear_32_768_3072_backward_db/
└── linear_32_768_768_backward_db/
```

These contain actual MIL programs performing:

```text
Input:  [1, 1, 32, 768]
Op:     reduce_sum
Axis:   2
Output: [1, 1, 1, 768]
```

There is also a 3072-column variant.

The original macOS records identify **Apple M1 running macOS 27.0.1**.

The corresponding Linux validation records still exist under:

```text
~/ane_driver/previous-7.1.13+/test-output/
├── gpt2-training-fixtures-aneforge/
└── gpt2-training-fixtures-orion/
```

I checked both records.

| Verification | Result |
|---|---:|
| ANEForge Asahi fixtures | 27/27 zero maximum absolute error |
| Orion Asahi fixtures | 27/27 zero maximum absolute error |
| HWX hashes verified | 54/54 |
| Task descriptor hashes verified | 54/54 |
| Unique reduction fixtures | 4 |
| Unique reduction outputs | 5,376 |

The two backends contain duplicate reduction input/output pairs, which I deduplicated.

## I immediately tested our numerical hypotheses

Using those existing saved FP16 inputs and outputs, I ran our current arithmetic models offline.

| Numerical hypothesis | Mismatches | Total |
|---|---:|---:|
| Existing paper MAC | 3,577 | 5,376 |
| FP64 wide sum rounded to FP16 | 3,368 | 5,376 |
| Sequential FP16 accumulation | 4,164 | 5,376 |

**None of these three models reproduces the saved reduction outputs exactly.**

This gives us real numerical evidence to investigate immediately, without waiting for another macOS compiler run.

There are important limitations:

- These reduce 32 elements along axis 2, while our original target reduces 64 elements along axis 3.
- They use two-task programs.
- The archived Asahi reports establish zero numerical error against the fixtures, but don't provide our requested dual-fill raw capture.
- The HWX files are offline exports of the emitted MIL.

Nevertheless, this is a substantially better starting point than I previously recognized.

The existing validated GPT-2 execution path also deserves a focused review before concluding that every native reduction experiment is blocked by the experimental ANEC driver gate.

# 2. Repository inventory

Here is what I found in your home directory.

| Repository | Revision | Relevance | What we should use |
|---|---|---|---|
| **`~/ane`** | `388a6e6` | Critical | Physical M1 workloads, reduction fixtures, softmax, GELU, normalization, HWX replay |
| **`~/ANEForge`** | `896c494` | Critical | Numerical research, MIL generation, fusion, microbenchmarks, hardware constraints |
| **`~/ane_driver`** | `08c7e06` | Critical | Existing driver and archived hardware validation |
| **`~/joshuaswarren_mil-hwx-compiler`** | `6f46c6a` | Critical | Apple HWX oracles, descriptor decoding and reconstruction |
| **`~/ane-linux-experiments`** | `a15bb23` | High | M1 experiments, composed operations, hardware receipts |
| **`~/Orion`** | `6aee791` | High | Alternative MIL compiler, kernel generation and compiler limitations |
| **`~/omarchy-ane`** | `3da7be74` | High | ANEC runtime, hardware timing instrumentation, descriptor handling |
| **`~/mil-hwx-compiler`** | `87e8db1` | High | Local compiler reconstruction |
| **`~/freeane`** | `e7c442e` | High | Validated linear arithmetic, performance and GGML |
| **`~/mlx-ane-sd`** | `0d6fba6` | High | Full-model physical M1 execution evidence |
| **`~/coreml_to_ane_hwx`** | `0da81de` | High | HWX architecture documentation and decoding |
| `~/omarchy-mlx` | `ebbc441f` | Medium | Operator integration and fallback strategies |
| `~/tinygrad-npu` | `f1430cb75` | Medium | M1 ANE backend, resident plans and GEMM benchmarks |
| `~/qwen3.c` | `9735730` | Medium | ANE linear implementation |
| `~/coreglass` | `1435908` | Medium | Asahi telemetry and workload monitoring |
| `~/uzu` | `4d880766` | Potential | ANE bandwidth telemetry implementation |
| `~/ane-linux-experiments-qwen-ane-inference` | `a15bb23` | Duplicate HEAD | Check for local differences before separately investigating |

This was an inventory and targeted source inspection. I haven't completed a file-by-file technical audit of every repository.

# 3. ANEForge deserves much more attention

This repository contains existing research directly related to several of our TODOs.

## Numerical behavior

```text
~/ANEForge/docs/developer/numerics.md
~/ANEForge/examples/paired_fp16.py
~/ANEForge/aneforge/_rewrite.py
```

ANEForge explicitly discusses different accumulation behavior between native `reduce_sum` and matmul against ones.

Its implementation even contains a transformation that replaces a reduction with matmul for improved numerical accuracy.

That is directly relevant to our original issue #2 investigation.

Its documentation describes native reduction as narrow FP16 accumulation. Our newly compared fixtures show that a simple sequential FP16 implementation is insufficient, so we should investigate grouping and intermediate rounding.

## Existing microbenchmarks

```text
~/ANEForge/bench/
├── rms_norm_compile_probe.py
├── layer_norm_compile_probe.py
├── gemv_bandwidth_sweep.py
├── device_bandwidth_roofline.py
└── _probe.py
```

These overlap with benchmarks I proposed designing from scratch.

We should inspect and reuse their experimental methodology first.

## Fusion and numerical differences

```text
~/ANEForge/docs/cross-chip.md
~/ANEForge/docs/op-catalog.md
~/ANEForge/docs/developer/capabilities-and-targets.md
```

These describe an especially interesting register field:

**`0x494` — reduction-to-square fusion behavior.**

ANEForge reports that M1 and M2+ differ in fusion behavior, introducing an additional FP16 rounding step on M1 for certain graphs.

This gives us a concrete descriptor field and numerical hypothesis to investigate.

We should verify the claim against our own H13 descriptors before incorporating it into RTL.

# 4. Existing normalization and activation kernels

Your `~/ane` checkout already includes:

```text
~/ane/gpt2/training/aneforge/kernels/
├── layernorm_32_768_forward/
├── layernorm_32_768_backward_dx/
├── layernorm_32_768_backward_dgamma/
├── layernorm_32_768_backward_dbeta/
├── softmax_12_32_forward/
├── softmax_12_32_backward/
├── gelu_32_3072_forward/
└── gelu_32_3072_backward/
```

Equivalent Orion kernels are present.

Each includes combinations of:

```text
model.mil
fixture.npz
hwx/model.hwx
hwx/tasks.json
hwx/task-descriptors.bin
```

This changes our activation and normalization strategy.

| Existing kernel | Research value |
|---|---|
| Softmax forward | Physical end-to-end numerical comparison |
| Softmax backward | Reduction and multiplication investigation |
| LayerNorm forward | Mean, variance and rsqrt behavior |
| LayerNorm backward | Reduction arithmetic and intermediate precision |
| GELU forward | Composed tanh-approximation behavior |
| Linear bias backward | One-input native sum |
| LayerNorm beta backward | Additional native sum fixture |

The existing GELU implementation uses an approximation, so exact GELU remains a separate research question. LayerNorm and RMSNorm also require separate treatment.

# 5. Orion and ANEForge can improve compiler experiments

I found potentially conflicting compiler observations.

Orion documents failures involving:

```text
gelu
rsqrt
```

And describes alternative implementations using decomposed arithmetic.

ANEForge emits direct MIL operations for these, and our macOS 15 compiler has already accepted rsqrt.

Possible explanations include:

- Compiler version.
- MIL syntax.
- Tensor geometry.
- Epsilon data type.
- Graph context.
- Target configuration.

Instead of guessing, we should compare the actual emitted MIL from these repositories.

The exact files worth examining are:

```text
~/Orion/docs/ane_constraints.md
~/Orion/core/mil_builder.m
~/Orion/compiler/codegen.m

~/ANEForge/aneforge/_compile.py
~/ANEForge/aneforge/_rewrite.py
```

This could prevent further invalid compiler experiments.

# 6. Existing composed softmax research

In `~/ane-linux-experiments`:

```text
ane-softmax.py
tools/softmax-runtime.py
tools/test_softmax_runtime.py
```

These implement softmax using available elementwise operations:

- Pairwise maximum.
- Pairwise addition.
- Polynomial exponential approximation.
- Repeated squaring.
- Newton-Raphson reciprocal.

This provides an additional numerical and performance comparison:

| Implementation | Purpose |
|---|---|
| CPU softmax | Reference |
| Composed ANE softmax | Explicit arithmetic control |
| Existing GPT-2 softmax | Previously validated graph |
| Future primitive captures | Detailed numerical characterization |
| RTL softmax | Reconstructed implementation |

We should avoid rebuilding an equivalent composed softmax implementation unnecessarily.

# 7. Potential performance instrumentation

I also found:

```text
~/omarchy-ane/ane/ane_stats_show.c
```

It implements a per-submission timeline containing:

```text
seq
submit_ns
start_ns
end_ns
tasks
rc
tmst
```

The `tmst` field is particularly interesting because it records a raw hardware tick on one driver implementation.

Its unit is documented as unknown.

This merits a source-level investigation alongside:

```text
~/coreglass/docs/ASAHI.md
~/uzu/crates/legacy/keisoku/src/marker/channels/ane_bandwidth.rs
```

We should determine whether any of these mechanisms expose information relevant to the current M1.

They do not yet establish access to internal DMA or SRAM conflict counters. No driver installation is necessary for the initial investigation.

# 8. Revised TODO assessment

The previous blocker assessment was too broad.

| TODO | Previous assessment | Revised assessment |
|---|---|---|
| Apple compiler fusion | Await macOS | Existing MIL and macOS 27 fixtures provide additional controls |
| Native reduction | Blocked | **Existing width-32 native reduction fixtures available** |
| Reduction arithmetic | Await capture | **5,376 existing output words available for immediate investigation** |
| Activation functions | Await commands | Existing composed GELU and activation evidence available |
| RMSNorm and softmax | Await primitive captures | Existing physical softmax and LayerNorm fixtures available |
| Internal timing | No counters | Additional timeline and telemetry sources deserve review |

# 9. Revised execution priority

I would now change the plan substantially.

### Phase 1 — Exploit existing hardware evidence

1. Audit all 54 GPT-2 training kernel fixtures.
2. Decode and classify their descriptors.
3. Identify the actual reduction arithmetic tasks.
4. Investigate the 5,376 reduction outputs.
5. Test grouped, tree and intermediate-rounding arithmetic models.
6. Analyze saved softmax, LayerNorm and GELU outputs.
7. Review the original validated Asahi replay path.

### Phase 2 — Review existing research implementations

8. Study ANEForge numerical probes and register observations.
9. Compare Orion and ANEForge MIL generation.
10. Review existing compiler oracle coverage.
11. Investigate available timing instrumentation.
12. Identify genuinely missing microbenchmarks.

### Phase 3 — New experiments

13. Design only the missing numerical probes.
14. Use existing validated workload paths where applicable.
15. Request Apple compiler output for genuinely missing graphs.
16. Implement RTL from verified numerical behavior.

All new research tools and results belong in `~/Apple-Neural-Engine`. The other repositories remain read-only dependencies.

---

**The biggest finding is that we already have useful physical M1 native reduction evidence sitting in `~/ane/gpt2/training`. I should have investigated that before declaring native numerical work blocked.**

We can make meaningful progress locally before requesting another GitHub run.

No external repositories were modified, no hardware commands were submitted, and the working tree remains clean.

</details>
