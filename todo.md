# FreeANE on base M1: remaining work

Goal: catch llama.cpp regressions on ordinary Linux CI and use the Asahi M1
as the reference for each operation. See [build and replay instructions](docs/freeane.md).

## Execution order and blockers

1. **P0: dispatch integration CI.** Confirm both dependency pins are readable
   and record the hosted run URL and revision. Run the [macOS comparison](#base-m1-macos-and-asahi)
   independently when a base M1 is available under macOS.
2. **P1: obtain one native base-M1 sum trace.** First target a width-64
   one-input sum with known outputs, verified placement and both fills.
   Request the original probe and raw results, or use an existing M1 setup
   with verified ANE placement. Import and compare the capture offline.
   Then obtain exact-shape issue #2 traces. Transformed host cases and matmul
   controls cannot close this milestone. Defer more package sweeps until
   a live result identifies a specific coverage gap.
3. **P2 can proceed independently:** arrange administrator access to a
   profiling-capable driver for existing validated FreeANE workloads.
   Record the build ID and timing definitions. Experimental ANEC support
   is unnecessary for this measurement.
4. **P3 requires a physical runner:** provision Vivado, hardware server,
   cable and board; check VIO, synthesis and timing before bulk replay.
   Keep Verilator as the CI baseline until a measured comparison exists.

**Scope:** Use existing drivers for validated workloads. Kernel development,
reset experiments and reconstruction of historical driver builds are outside
this plan. Keep unqualified ANEC commands disabled. Self-hosted CI still
requires environment approval.

## Verified locally

- [x] Replay 7,488 scaled outputs and 3,072 raw FP16 outputs with zero
  mismatches on M1, the C++ oracle and Verilator. Preserve the M2 defaults.
- [x] Exercise padding, transposed weights, 32-row batching, stalls, reset,
  overflow and cancellation. Test through M=512, N=16384 and K=4096.
- [x] Pass all 16 GGML `MUL_MAT` cases on each backend (31 submissions each).
- [x] Match eight greedy token IDs between hardware and oracle for SmolLM2
  F16 and Qwen3.5 Q8_0. Replay the first projection of each on RTL
  (18,432 and 196,608 exact values). See P3 for all-layer SmolLM2 prefill.
- [x] Capture every FP16 input for standalone ReLU and sigmoid. Both tables
  match the stored M2 references.
- [x] Verify experimental `SUM_ROWS` via matmul on `freeane-sum-rows`
  (`78fa3c144`). Two GGML tests pass but cost 33 submissions. Keep this
  separate from the default `freeane` branch and native reduction research.
- [x] Simulate nine MAC vectors in the YPCB board design with VIO and BUFG
  stand-ins. The attached XC7K480T also reports 9/9 on hardware; a repeatable
  CI runner and bulk verification remain.

## P0 — Publish and run CI

- [x] Publish the reviewed CI commits. Published revision: `c6cc424962b9d695a573fee8393f21b64941055b`.
- [x] Run hosted [CI run 50454898928](https://github.com/allbilly/Apple-Neural-Engine/actions/runs/50454898928)
  on `c6cc424`. All steps passed on x86 `ubuntu-24.04`: oracle tests, RTL
  lint, cocotb, M1/AXI replay, reduction comparison, board simulation,
  bulk replay with injected failures and mock JTAG. Logs were uploaded as
  an artifact.
- [ ] Dispatch [integration CI](.github/workflows/freeane.yml) with the
  reviewed revisions and confirm Actions can read both dependency
  repositories. No integration run exists yet. Confirm the x86 Linux
  runtime build, exact replay, GGML F16/Q8_0 and positive RTL submissions:
  - `allbilly/freeane`: `2fb695284a5e3935ee5d0cda830c4332d1551bc6`
  - `allbilly/llama.cpp` (`freeane`): `7c36cef952d9fbb9c6041d88e5c613237d904ddc`
- [x] Add bounded GGML tests to PR CI with the public dependency pins.
- [ ] Configure required reviewers on the `hardware` environment. Register
  a dedicated `self-hosted, ARM64, freeane-asahi` runner with access to
  `/dev/accel/accel0`, `~/ane.lock` and both model files. Verify
  `make test-hw` and `make test-models` on an approved main-branch dispatch.
  Keep untrusted PRs off self-hosted runners.
- [x] Schedule full simulator regression nightly. Keep hardware execution
  behind approval and retain mismatch reports with exact revisions.
- [ ] Post the [base M1 findings](docs/issue-2-base-m1.md) to
  [upstream issue #2](https://github.com/123-code/Apple-Neural-Engine/issues/2).
  Record the comment URL here.

### Base M1: macOS and Asahi

- [x] Check existing evidence. [FreeANE run 50457494861](https://github.com/allbilly/freeane/actions/runs/50457494861)
  passed the macOS 15 build and llama.cpp jobs at `ca5872efb`. Its hardware
  job ran on `freeane-asahi`. The macOS hardware check remains open.
- [ ] Use the same base M1 on both OSes if possible. Check out the two P0
  revisions in clean directories. Record chip, OS build, compiler, commits
  and model SHA-256. On native arm64 macOS install Command Line Tools and
  follow [FreeANE CI](https://github.com/allbilly/freeane/blob/2fb695284a5e3935ee5d0cda830c4332d1551bc6/docs/ci.md).
  Run `bash scripts/ci_build.sh`, then
  `ctest --test-dir .ci/build -R '^hardware$' --no-tests=error --output-on-failure`.
  For automation use
  FreeANE's approved `freeane-macos` runner and verify the resolved SHAs.
- [ ] Run `bash scripts/ci_llamacpp.sh /path/to/llama.cpp` from FreeANE on
  both hosts. Keep Metal disabled. Require linked and dynamic GGML backends
  to pass `MUL_MAT` with positive ANE submissions. Compare F16 and Q8_0 on
  shared [supported shapes](https://github.com/allbilly/llama.cpp/blob/7c36cef952d9fbb9c6041d88e5c613237d904ddc/docs/backend/FreeANE.md#macos-experimental).
  Record skipped shapes, fallback and compilation failures separately.
- [ ] Replay identical inputs and weights, including a same-shape weight
  change. Compare the public API's output bits against Asahi and the oracle
  (raw probes are Linux/simulator only at this pin); report
  mismatch counts and first differing words. Compare eight greedy SmolLM2
  token IDs against CPU and across OSes with one prompt. Save `.ci/results/`,
  input hashes, placement evidence and per-OS timings. Link both reports here.

Prior M1 comparisons to reuse:

- [mlx-ane-sd](https://github.com/allbilly/mlx-ane-sd/blob/0d6fba6/artifacts/m1-full-ane/README.md)
  records macOS MIL and Asahi export checks against goldens. Keep executable
  provenance separate: macOS rejected direct loading of the exports.
- [Whisper](https://github.com/allbilly/ane/blob/ec00e48/whisper/docs/benchmark-asahi.md)
  used byte-identical weights but offloaded different operations. Record
  which layers ran on each device before comparing latency.
- [Qwen3.5](https://github.com/allbilly/ane/blob/ec00e48/qwen35/macos-full-model.md)
  reports different trace hashes. Verify input bytes before claiming parity.
- [MIL compiler verification](https://github.com/allbilly/mil-hwx-compiler/blob/87e8db1/docs/VERIFICATION.md)
  compares H13 descriptors across hosts. P1 still requires measured outputs
  and placement evidence for the native reduction.

## P1 — Native reduction and activations

**First acceptance test:** verify one native width-64 sum on a base M1.
Record input bits, descriptor and placement evidence, both destination
fills and raw output bits. Compare against the wide sum and paper MAC.
The [local compatibility gate](docs/freeane.md#driver-compatibility-gate)
blocks experimental submissions. The offline driver prototype is archived at
Git tag `archive/ane-driver`.

- [x] [Import independent width-64 sum traces](docs/freeane.md#independent-width-64-sum-traces)
  offline. Verify reviewed file hashes, per-run placement events and dual
  fills; compare raw bits with both references. Synthetic fixtures only.
- [ ] Obtain a reviewed T8103 capture with descriptor, placement trace and
  both fills. Record the control and distinguishing-row results here.
  The [public evidence search](docs/freeane.md#public-reduction-evidence-search)
  found no qualifying trace. The P0 issue comment draft requests one.

- [x] Implement the [dual-fill reduction protocol](docs/freeane.md#native-reduction-reference-protocol)
  and test 240 simulated cases (960 FP16 outputs per fill). The paper
  MAC and wide sum differ on 402 words. Hardware-only mode rejects both
  simulated fixtures; the general three-axis hardware adapter is still missing.
- [x] Test the [standalone width-64 reduction adapter](docs/freeane.md#width-64-standalone-reduction-adapter)
  for sum, mean and max. All 6,576 requests were intercepted. Verified
  scalar extraction, partial-write detection and preflight rejection.
- [x] [Exercise 51 direct-stride H13 layouts](docs/freeane.md#direct-stride-host-replay)
  in host memory. All 240 transformed sum cases matched the wide reference
  with both fills. Native three-axis execution remains open.
- [x] Compile and validate all 51 direct-stride ANEC cases (48 unique
  packages). Both loader paths matched the emitted tasks and bootstraps;
  102 intercepted requests, 204 rejected mutations.
- [x] Replay all 240 cases through the experimental `rtl/m1` MAC against
  ones in [Verilator](docs/freeane.md#verilator-reduction-comparison).
  `make test-reduction-rtl` matched the paper oracle on 960/960 words
  with and without stalls. Native `reduce_sum` remains unmeasured.
- [ ] Obtain a working **H13 native `reduce_sum`** command and reference
  outputs. Request the issue author's `opt_probe.py` and vectors, or compile
  isolated MIL graphs on macOS M1. Verify ANE placement and distinguish
  one-input reduction from two-input add and matmul against ones.
- [ ] Validate H13 buffer layouts, strides, axes and descriptor fields before
  adding a FreeANE command template. H16G encodings are unverified on H13.
  Capture raw outputs twice with different destination fills.
- [ ] Run `[4096]+[1]*1024` and both cancellation orderings from issue #2.
  Matmul gave 5120/16/16 here. Treat the M1 Max reduction results as
  hypotheses. Sweep group boundaries, axis, signs, rounding and overflow.
- [ ] Compare native traces with `rtl/m1/` and `oracle/ane_numerics.py`.
  Resolve discrepancies before enabling native GGML `SUM_ROWS`. Require
  bit-exact replay, GGML correctness and a submission/latency comparison
  with the experimental projection implementation.
- [x] Add the [exhaustive activation probe](docs/freeane.md#exhaustive-fp16-activation-probes).
  Check eight archived M2 fused tables against MAC-adjusted standalone
  lookups. Live M1 ReLU and sigmoid matched both fills and archived
  controls across all 65,536 words each.
- [x] [Validate 12 standalone H13 unary ANEC packages](docs/freeane.md#standalone-h13-anec-loader-validation)
  for SiLU, tanh, GELU, exp and rsqrt. Host-only loader checks intercepted
  24 requests and rejected 60 mutations. Hardware results remain pending.
- [x] Implement the [standalone dual-fill ANEC adapter](docs/freeane.md#dual-fill-standalone-anec-capture).
  Tested all 12 packages with 11,524 intercepted submissions, including
  unwritten outputs, padded rows and invalid descriptors. No live submissions.
- [ ] Obtain H13 erf and softplus commands and validate live SiLU, tanh,
  GELU, exp, erf and softplus. Capture all 65,536 patterns per operation, including special
  values. Compare standalone and fused outputs independently. The existing
  sigmoid composition differs from M2 SiLU on 35,814/36,866 tested patterns.
- [x] Compare [offline RMSNorm and softmax intermediates](docs/freeane.md#offline-rmsnorm-and-softmax-traces)
  at FP16 boundaries, including exhaustive square and reciprocal square
  root and last-axis mean and maximum. Verify 396 saved tensors.
- [x] Add [independent normalization trace import](docs/freeane.md#importing-independent-base-m1-normalization-traces)
  with dual-fill checks and comparisons against both models. Tested with
  temporary fixtures only; real H13 traces are pending.
- [x] [Statically review](docs/freeane.md#h13-compiler-probe-audit) the 108 decoded H13 compiler probes for sum, mean and max in
  `~/joshuaswarren_mil-hwx-compiler/research/oracles/h13/reduce_probe_*.json`
  (revision `6f46c6a4d1af617cb190de38f14e444a66f2448f`). All 138 tasks
  round-tripped through the Asahi parser; 51 have direct single-task strides.
- [x] [Rebuild the three width-64 probes](docs/freeane.md#h13-width-64-reconstruction).
  Checked declared DMA spans and bootstrap. The emitted task reverses
  HWX port bindings. Restoring the task still matched 0/3 container hashes.
- [x] [Check standalone ANEC with omarchy-ane](docs/freeane.md#independent-anec-binding-check).
  Input 5/output 4 matched all three manifests. Both host loading paths
  passed six intercepted requests and caught 12 altered packages.
  Original HWX images, verified hashes, bindings, DMA bounds and placement
  are required only if replaying those images.
- [ ] Investigate native `reduce_mean`, `reduce_max`, square and reciprocal square
  root for RMSNorm and softmax. Use `silicon/study_epilogues.py` as an
  offline baseline. Gate each offload on hardware captures, fallback tests,
  intermediate tensor comparisons and a measured end-to-end benefit.

## P2 — Timing and scheduling

- [x] Measure cold/warm plans, M=31/32/33, K/N boundaries and two patterns.
  Record P50/P95/P99 for preparation, calls, packing, blocking submission
  and conversion. See [measurement procedure](docs/freeane.md#asahi-hardware).
- [x] Add `make driver-timing` for the Asahi `profile_last` interface.
  Check each batch independently. Validate the parser with archived
  diagnostic data and the host observer on 500 live M1 submissions.
- [ ] Measure live FreeANE enqueue/push, completion wait, IRQ and release
  with `profile_submit=1`. The loaded module lacks profiling parameters;
  see [driver timing](docs/freeane.md#driver-submission-and-completion-timing).
- [x] Fit `silicon/schedule.py` on 140 cases and validate 100 held-out cases.
  Relative-error fitting and padded output readback reduced the original
  24.07% P95 to 5.87% on the saved run.
- [x] Meet median <5%, P95 <10%, maximum <20% on a fresh base M1 run:
  2.46%, 3.69%, 4.13%. Replay [measured medians](silicon/m1_latency.csv)
  with `python -m pytest -qs oracle/test_schedule.py`.
- [ ] Model DMA overlap, SRAM banking and tile stalls in RTL where supported
  by evidence. Keep latency estimates distinct from verified cycle counts.

## P3 — FPGA-accelerated RTL verification

The physical bulk wrapper and Vivado build live on `feat/fpga`. Simulator
checks and model replay remain on `main`.

Goal: use the XC7K480T YPCB to replay large numerical corpora and transformer
layers through the RTL much faster than Verilator, from the same M1 reference
corpus used in simulation. Physical smoke validation is necessary but not the
endpoint. The acceleration factor is currently unknown and must be measured.

- [ ] Provision Vivado, hardware server, DLC10 and the XC7K480T YPCB on a
  protected `freeane-ypcb` runner. Run `make -C fpga freeane-smoke`, check
  timing closure and archive utilization, timing and bitstream provenance.
- [ ] Run `make -C fpga freeane-read` on the dedicated board. Require VIO
  pass=1, done=1 and test index=9. Run the approved FPGA workflow. Keep the
  board off pull requests and behind approval.
- [ ] Choose and measure the host transfer path. The YPCB has no UART; compare
  a JTAG-to-AXI bulk stream with an on-board BRAM/ROM vector image, noting that
  changing vectors must not require rebuilding the bitstream when RTL is
  unchanged. Include host packing, transfer, readback and checking time.
- [x] Simulate reloadable matrix tiles and first-failure reporting (index,
  expected/actual raw bits, pass/fail counts and cycles) in `make test-m1`.
- [x] Add a 32-bit AXI4-Lite slave, YPCB wrapper, Vivado build and host
  register transport. `make test-axi` matches direct Verilator replay
  (534 outputs, 113,754 execution cycles) and detects three injected errors.
- [ ] Synthesize the YPCB wrapper, verify BRAM inference, timing and the
  physical [JTAG-to-AXI transport](docs/freeane.md#jtag-to-axi-replay).
  Replay the same M1 captures and matrix shapes used by Verilator. Record
  bitstream hash, RTL revision, vector set hash and vector count.
- [x] Pack the seven shared tiles on the host and benchmark the Verilator
  BRAM interface. Check input hashes, 534 output words and injected errors.
  See [bulk replay benchmark](docs/freeane.md#bulk-replay-benchmark).
- [x] Implement the [paired JTAG benchmark](docs/freeane.md#paired-jtag-benchmark)
  and verify the Tcl mock against Verilator. `make test-jtag` rejects
  changed vector hashes, stale counters and mismatching output bits.
- [ ] Benchmark the same matrix replay workload end to end on Verilator and
  YPCB for the first time: identical inputs, expected outputs, shape list and
  checking rules. Report cold and warm P50/P95 latency and throughput,
  separating one-time synthesis/routing and bitstream build time from replay
  time, plus host transfer overhead. Require bit-identical outputs. Publish
  the measured speedup before making performance claims.
- [ ] Use the benchmark to decide CI placement. If YPCB gives a substantial
  whole-workload speedup over Verilator, make it the approved large-matrix and
  layer-replay CI tier; keep Verilator for fast per-PR feedback and internal
  signal debugging. Otherwise retain YPCB as optional hardware validation.
- [x] Capture and replay all seven supported matrix projections in SmolLM2
  layer 0. Two M1 captures matched [the hash-only reference](silicon/smollm2-layer0.json):
  162 Verilator tiles and 165,888 exact outputs. `make test-layer` records
  model, revision, token, input, weight and result hashes.
- [x] Verify connected SmolLM2 layer 0 in `make test-layer`. Seven live
  Verilator projections plus llama.cpp CPU operations matched 20 M1 graph
  checkpoints (399,360 FP32 words), including all 18,432 final outputs.
- [x] Verify a complete 32-token SmolLM2 prefill and first greedy token
  in `make test-prefill`: 30 layers, 210 projections, 602 checkpoints,
  49,152 exact logits and ID 701. Device submissions: 210 on M1, zero
  during connected replay. See [reference hashes](silicon/smollm2-prefill.json).
- [x] Verify connected SmolLM2 generation through seven KV-cache decode
  steps after prefill. `make test-decode` matched 4,816 checkpoints, 240
  attention outputs, 393,216 logits and all [eight token IDs](silicon/smollm2-decode.json).
  The M1 counter reached 1,680; replay stayed at zero at every sample.
- [ ] Replay the private layer image on the approved YPCB runner after physical validation.
