# FreeANE on base M1: remaining work

Use the [oracle batches](plan.md#oracle-batches) and the
[Phase 1 vs Phase 2 split](plan.md#phase-1-vs-phase-2-split-across-remaining-work)
for execution order and coverage. Locally unblocked Phase 1 work is complete:
Batch A GPT-2 affine (`49,152/49,152` exact in `rtl/m1/pe_affine.sv`),
standalone ReLU (`65,536/65,536` in `rtl/m1/pe_relu.sv`), LayerNorm regional
tree (`256/256` in `rtl/m1/ln_regional.sv`), and the H13 33-knot LUT engine
(`rtl/m1/pe_sigmoid.sv` `65,536/65,536`, `rtl/m1/gpt2_gelu.sv` `98,304/98,304`).
Keep the four-submission T2 admission check separate.

Run hardware tests locally on Asahi. [Model, layer and decode replay](docs/freeane.md#local-m1-replay)
passed. Hosted macOS supplies offline compiler results. Keep
[experimental submissions disabled](docs/freeane.md#driver-compatibility-gate)
until independently qualified. Treat FreeANE and llama.cpp as dependencies.

Integration pins: `allbilly/freeane` `2fb695284a5e3935ee5d0cda830c4332d1551bc6`
and `allbilly/llama.cpp` `7c36cef952d9fbb9c6041d88e5c613237d904ddc`.

## P1 — Native numerical evidence

- [ ] Obtain a [width-64 native sum capture](docs/freeane.md#independent-width-64-sum-traces)
  from a qualified T8103 path. Require one input, placement and completion
  evidence, reviewed descriptor and package hashes, and both destination fills.
  Check 64 ones and `[4096] + [1]*63` (4156 vs 4160). An alternative source
  is the [issue #2 capture request](docs/issue-2-base-m1.md).
- [ ] Extend the [measured 32-row axis-2 model](docs/freeane.md#measured-axis-2-sum-over-32-rows)
  to the original width-48 cancellation orders and width 1025 once qualified.
  Check whether the measured eight-row grouping, rounding and overflow
  recovery and [exponent-31 behavior](docs/freeane.md#raw-exponent-31-and-signed-zero-probes)
  generalize across shapes and axes. The [softmax gradient readout](docs/freeane.md#softmax-gradient-axis-3-readout)
  supports transfer to 384 inferred axis-3 sums at width 32. Require bit-exact
  native replay before enabling GGML `SUM_ROWS`; compare latency and
  submissions with projection-based sums.
- [ ] [Capture standalone and fused activations](docs/freeane.md#exhaustive-fp16-activation-probes)
  over all 65,536 inputs for SiLU, tanh, GELU, exp, erf and softplus.
  [Apple task comparisons](docs/freeane.md#additional-h13-compiler-probes)
  show five lookup post-operations and a multi-task softplus chain. Keep
  whole-chain softplus and composed `x*sigmoid(x)` separate from fused results.
- [ ] [Import normalization traces](docs/freeane.md#importing-independent-base-m1-normalization-traces)
  for native mean, max, rsqrt, RMSNorm and softmax. [GPT-2 graph outputs](docs/freeane.md#measured-gpt-2-graph-outputs)
  and [inferred GPT-2 centers](docs/freeane.md#nested-fp16-segment-trees)
  leave local rounding unresolved. Separate variance rounding from rsqrt
  in the [order-sensitive forward and gradient scales](docs/freeane.md#equal-variance-forward-replay).
  Check fused affine rounding with
  discriminating subnormals. Predict all 1,500 [Whisper centers and scales](docs/freeane.md#whisper-small-centering-and-scaling)
  from residual inputs alone. Obtain independently captured
  stages or qualified graphs with explicit stage outputs. Compare intermediate
  words against the [measured square](docs/freeane.md#measured-m1-elementwise-square),
  check fallback correctness and benchmark before offloading.

## P2 — Internal timing

- [ ] Obtain [internal counters or traces](docs/freeane.md#internal-timing-evidence-and-experiment-design) separating DMA overlap, SRAM
  banking and tile stalls. The [large-buffer sweep](docs/freeane.md#large-weight-buffers-on-base-m1)
  reproduced the slowdown above 64 MiB. Its cause remains unverified.

## FPGA — tracked on `feat/fpga`

Keep physical implementation and the [board checklist](https://github.com/allbilly/Apple-Neural-Engine/blob/feat/fpga/todo.md#p3--fpga-accelerated-rtl-verification)
on that branch. Continue Verilator regression tests on `main`.
