# FreeANE on base M1: remaining work

See [build instructions and results](docs/freeane.md). Use existing drivers
for validated workloads. Keep experimental ANEC submissions disabled until
[qualified](docs/freeane.md#driver-compatibility-gate). Kernel development
is [out of scope](docs/freeane-driver-scope.md).

## P0 — Integration CI and hardware validation

- [ ] Dispatch [integration CI](.github/workflows/freeane.yml) on `main` with
  both hardware options off. Verify dependency checkout, x86 runtime replay,
  GGML F16/Q8_0 and positive RTL submissions. Record the run URL and SHA.
  - `runtime` (allbilly/freeane): `2fb695284a5e3935ee5d0cda830c4332d1551bc6`
  - `llama` (allbilly/llama.cpp): `7c36cef952d9fbb9c6041d88e5c613237d904ddc`
- [ ] Configure required reviewers for this repo's `hardware` environment.
  Register an isolated `self-hosted, ARM64, freeane-asahi` runner with
  `accel0`, `~/ane.lock` and both [models](docs/freeane.md#asahi-hardware).
  On an approved `main` dispatch verify `test-hw`, `test-models`, `test-layer`,
  `test-decode` and the uploaded checkpoint hashes. Keep PRs off the runner.
- [ ] Post the [capture request](docs/issue-2-base-m1.md) to
  [issue #2](https://github.com/123-code/Apple-Neural-Engine/issues/2)
  and link the comment here.

### Base M1: macOS and Asahi

See [prior cross-platform measurements](docs/freeane.md#macos-and-asahi-comparison-references).

- [ ] Use the same base M1 on both OSes if possible. Check out the two P0
  revisions in clean directories. Record chip, OS build, compiler, commits
  and model SHA-256. On native arm64 macOS install Command Line Tools and
  follow [FreeANE CI](https://github.com/allbilly/freeane/blob/2fb695284a5e3935ee5d0cda830c4332d1551bc6/docs/ci.md).
  Run `bash scripts/ci_build.sh`, then
  `ctest --test-dir .ci/build -R '^hardware$' --no-tests=error --output-on-failure`.
  For automation use FreeANE's approved `freeane-macos` runner and verify the resolved SHAs.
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

## P1 — Native reduction and activations

- [ ] Obtain `opt_probe.py` and vectors or compile isolated MIL on macOS M1.
  [Import a native H13 width-64 sum](docs/freeane.md#independent-width-64-sum-traces)
  for 64 ones and `[4096] + [1]*63`. Require one input, ANE placement,
  descriptor, reviewed hashes and raw outputs for both destination fills.
  Compare with the wide sum and paper MAC. Matmul controls cannot establish
  native reduction behavior.
- [ ] Validate H13 layouts, strides, axes and descriptor fields. Capture the
  exact issue #2 cases (`[4096] + [1]*1024` and both cancellation orders),
  then sweep group boundaries, signs, rounding and overflow.
- [ ] Require bit-exact native replay against `rtl/m1/` and the oracle before
  enabling GGML `SUM_ROWS`. Compare correctness, submissions and latency
  with the experimental projection implementation.
- [ ] Obtain H13 erf and softplus commands. [Validate standalone and fused
  activations](docs/freeane.md#exhaustive-fp16-activation-probes) independently
  for SiLU, tanh, GELU, exp, erf and softplus across all 65,536 FP16 inputs.
- [ ] [Import native RMSNorm and softmax traces](docs/freeane.md#importing-independent-base-m1-normalization-traces)
  for mean, max, square and reciprocal square root. Check intermediates,
  fallback correctness and end-to-end benefit before offloading.

## P2 — Timing and scheduling

- [ ] Arrange administrator access to an existing profiling-capable driver.
  Record its build ID and run [make driver-timing](docs/freeane.md#driver-submission-and-completion-timing)
  with `profile_submit=1` to measure enqueue, push, wait, IRQ and release.
- [ ] Use measured evidence to model DMA overlap, SRAM banking and tile
  stalls in RTL. Distinguish latency estimates from verified cycle counts.

## P3 — FPGA-accelerated RTL verification

- [ ] Provision Vivado, hw_server, DLC10 and the XC7K480T YPCB on an isolated
  `freeane-ypcb` runner. Run the approved `main` FPGA smoke workflow.
  Archive timing, utilization and bitstream provenance; require VIO pass=1,
  done=1 and test index=9.
- [ ] On `feat/fpga`, run `make -C fpga freeane-bulk`. Check BRAM inference,
  timing closure and [physical JTAG-to-AXI replay](docs/freeane.md#jtag-to-axi-replay).
  Record RTL revision, bitstream and vector hashes, and vector count.
- [ ] [Benchmark identical matrix tiles](docs/freeane.md#paired-jtag-benchmark)
  on Verilator and YPCB. Compare JTAG transfer with resident vectors; allow
  vector changes without resynthesis. Require exact outputs. Report cold and
  warm P50/P95 and throughput including packing, transfer, readback and
  checking. Report synthesis and routing separately.
- [ ] Replay the private [SmolLM2 layer image](docs/freeane.md#smollm2-layer-replay)
  on the approved board. Use measured end-to-end speedup to decide whether
  to add large replays to protected CI. Keep Verilator for PRs.
