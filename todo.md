# FreeANE on base M1: remaining work

Use Asahi for physical captures and hosted macOS for offline compilation.
The [protected FreeANE runner and local Asahi results](docs/freeane.md#asahi-baseline-after-driver-rollback)
are verified. Keep [experimental submissions disabled](docs/freeane.md#driver-compatibility-gate)
until independently qualified. Driver development belongs in `ane_driver`.

## P0 — Verify the next published revision

Integration pins: `allbilly/freeane` `2fb695284a5e3935ee5d0cda830c4332d1551bc6`
and `allbilly/llama.cpp` `7c36cef952d9fbb9c6041d88e5c613237d904ddc`.

- [ ] Check the [x86 integration run](.github/workflows/freeane.yml) after
  pushing `main`. Record its URL, three resolved SHAs, RTL/oracle replay,
  F16 and Q8_0 results and positive RTL submissions.
- [ ] Review the [hosted Apple compiler reports](.github/workflows/h13-compiler.yml)
  for the [42 additional H13 graphs](docs/freeane.md#additional-h13-compiler-probes).
  Compare all 12 matmul activation chains against their identity controls.
  Separate rejected graphs from decoded tasks. Inspect surfaces, strides,
  constants and BARs of successful candidates before hardware review.
- [ ] Dispatch [Protected Asahi RTL replay](docs/freeane.md#reusing-the-protected-asahi-runner)
  from `allbilly/freeane` on `main`. The complete local replay passed.
  Record the approved run and compare the uploaded `asahi-checkpoints-*`
  reference hashes with the local rehearsal.

## P1 — Native numerical evidence

- [ ] Obtain a [width-64 native sum capture](docs/freeane.md#independent-width-64-sum-traces)
  from a qualified T8103 path. Require one input, placement and completion
  evidence, reviewed descriptor and package hashes, and both destination fills.
  Check 64 ones and `[4096] + [1]*63` (4156 vs 4160). An alternative source
  is the [issue #2 capture request](docs/issue-2-base-m1.md).
- [ ] Once qualified, measure the two cancellation orders and width 1025,
  then sweep grouping, axes, signs, rounding and overflow. Require bit-exact
  native replay before enabling GGML `SUM_ROWS`; compare latency and
  submissions with projection-based sums.
- [ ] [Capture standalone and fused activations](docs/freeane.md#exhaustive-fp16-activation-probes)
  over all 65,536 inputs for SiLU, tanh, GELU, exp, erf and softplus.
  The measured `x*sigmoid(x)` control cannot establish fusion.
- [ ] [Import normalization traces](docs/freeane.md#importing-independent-base-m1-normalization-traces)
  for native mean, max, rsqrt, RMSNorm and softmax. Compare intermediate
  words against the [measured square](docs/freeane.md#measured-m1-elementwise-square),
  check fallback correctness and benchmark before offloading.

## P2 — Independent measurements

- [ ] Obtain internal counters or traces separating DMA overlap, SRAM
  banking and tile stalls. [Driver timings](docs/freeane.md#base-m1-profiling-results)
  measure wall time through completion only.
- [ ] Optional physical macOS cross-check: run the [paired comparison](docs/freeane.md#reproducing-the-physical-m1-comparison)
  at the P0 pins. Archive the host details, linked/dynamic GGML cases,
  A/B/A results, eight token IDs, placement and timings alongside Asahi.

## FPGA — tracked on `feat/fpga`

Keep physical implementation and the [board checklist](https://github.com/allbilly/Apple-Neural-Engine/blob/feat/fpga/todo.md#p3--fpga-accelerated-rtl-verification)
on that branch. Continue Verilator regression tests on `main`.
