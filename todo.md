# FreeANE on base M1: remaining work

Goal: catch llama.cpp regressions on ordinary Linux CI and use the Asahi M1
as the reference for each operation. See [build and replay instructions](docs/freeane.md).

Use existing drivers for validated workloads. Hosted CI and independent
capture analysis can proceed without kernel development. See the
[driver scope decision](docs/freeane-driver-scope.md).

## Verified locally

- [x] Replay 7,488 scaled outputs and 3,072 raw FP16 outputs with zero
  mismatches on M1, the C++ oracle and Verilator. Preserve the M2 defaults.
- [x] Exercise padding, transposed weights, 32-row batching, stalls, reset,
  overflow and cancellation. Test through M=512, N=16384 and K=4096.
- [x] Pass all 16 GGML `MUL_MAT` cases on each backend (31 submissions each).
- [x] Match eight greedy token IDs between hardware and oracle for SmolLM2
  F16 and Qwen3.5 Q8_0. Replay the first projection of each on RTL
  (18,432 and 196,608 exact values). Full generation on RTL was not tested.
- [x] Capture every FP16 input for standalone ReLU and sigmoid. Both tables
  match the stored M2 references.
- [x] Verify experimental `SUM_ROWS` via matmul on `freeane-sum-rows`
  (`78fa3c144`). Two GGML tests pass but cost 33 submissions. Keep this
  separate from the default `freeane` branch and native reduction research.
- [x] Simulate nine MAC vectors in the YPCB board design with VIO and BUFG
  stand-ins. The attached XC7K480T also reports 9/9 on hardware; a repeatable
  CI runner and bulk verification remain.

## P0 — Publish and run CI

- [x] Publish the reviewed CI commits. Local `main` and `origin/main` match
  at `c6cc424962b9d695a573fee8393f21b64941055b`.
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

## P1 — Native reduction and activations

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
- [ ] Obtain separate H13 commands for SiLU, tanh, GELU, exp, erf and
  softplus. Capture all 65,536 patterns per operation, including special
  values. Compare standalone and fused outputs independently. The existing
  sigmoid composition differs from M2 SiLU on 35,814/36,866 tested patterns.
- [ ] Investigate `reduce_mean`, `reduce_max`, square and reciprocal square
  root for RMSNorm and softmax. Use `silicon/study_epilogues.py` as an
  offline baseline. Gate each offload on hardware captures, fallback tests,
  intermediate tensor comparisons and a measured end-to-end benefit.

## P2 — Timing and scheduling

- [ ] Extend `silicon/calibrate_linear.py` with cold/warm plans, M=31/32/33,
  K/N tile boundaries and different input patterns. Separate host packing,
  submission, completion and conversion costs. Record P50/P95/P99.
- [ ] Fit `silicon/schedule.py` against measurements and validate unseen
  shapes. The first 24-shape fit had 5.0% median and 46.6% worst in-sample
  error. Proposed held-out targets: median <5%, P95 <10%, maximum <20%.
- [ ] Model DMA overlap, SRAM banking and tile stalls in RTL where supported
  by evidence. Keep latency estimates distinct from verified cycle counts.

## P3 — FPGA-accelerated RTL verification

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
- [ ] Add bulk vector BRAM, matrix-controller replay and first-failure
  reporting (index, expected/actual raw bits, pass/fail counts and cycles).
  Replay the same M1 captures and matrix shapes used by Verilator. Record
  bitstream hash, RTL revision, vector set hash and vector count.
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
- [ ] After the replay path is stable, extend from individual matrix replays
  to full transformer-layer replay and eventually complete LLM inference
  verification against shared M1 references, recording model, revision and
  token hashes.
