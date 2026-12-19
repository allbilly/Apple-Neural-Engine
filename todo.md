# FreeANE on base M1: remaining work

Run hardware tests locally on Asahi. [Model, layer and decode replay](docs/freeane.md#local-m1-replay)
passed. Hosted macOS supplies offline compiler results. Keep
[experimental submissions disabled](docs/freeane.md#driver-compatibility-gate)
until independently qualified. Treat FreeANE and llama.cpp as dependencies.

## P0 — Review compiler output and regression CI after publication

Integration pins: `allbilly/freeane` `2fb695284a5e3935ee5d0cda830c4332d1551bc6`
and `allbilly/llama.cpp` `7c36cef952d9fbb9c6041d88e5c613237d904ddc`.

- [ ] Review the [hosted Apple compiler reports](.github/workflows/h13-compiler.yml)
  for the [42 additional H13 graphs](docs/freeane.md#additional-h13-compiler-probes).
  Compare all 12 matmul activation chains against their identity controls.
  Separate rejected graphs from decoded tasks. Inspect surfaces, strides,
  constants and BARs of successful candidates before hardware review.
- [ ] Check this repository's [x86 integration run](.github/workflows/freeane.yml)
  on `main`. Record the run URL, three resolved SHAs, RTL/oracle replay,
  F16 and Q8_0 results and positive RTL submissions.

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

## P2 — Internal timing

- [ ] Obtain internal counters or traces separating DMA overlap, SRAM
  banking and tile stalls. The [large-buffer sweep](docs/freeane.md#large-weight-buffers-on-base-m1)
  reproduced the slowdown above 64 MiB. Its cause remains unverified.

## FPGA — tracked on `feat/fpga`

Keep physical implementation and the [board checklist](https://github.com/allbilly/Apple-Neural-Engine/blob/feat/fpga/todo.md#p3--fpga-accelerated-rtl-verification)
on that branch. Continue Verilator regression tests on `main`.
