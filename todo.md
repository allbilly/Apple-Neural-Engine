# FreeANE on base M1: remaining work

See [plan.md](plan.md) for execution order, evidence requirements and blockers.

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
  recovery generalize across shapes and axes. Require bit-exact
  native replay before enabling GGML `SUM_ROWS`; compare latency and
  submissions with projection-based sums.
- [ ] [Capture standalone and fused activations](docs/freeane.md#exhaustive-fp16-activation-probes)
  over all 65,536 inputs for SiLU, tanh, GELU, exp, erf and softplus.
  [Apple task comparisons](docs/freeane.md#additional-h13-compiler-probes)
  show five lookup post-operations and a multi-task softplus chain. Keep
  whole-chain softplus and composed `x*sigmoid(x)` separate from fused results.
- [ ] [Import normalization traces](docs/freeane.md#importing-independent-base-m1-normalization-traces)
  for native mean, max, rsqrt, RMSNorm and softmax. [GPT-2 graph outputs](docs/freeane.md#measured-gpt-2-graph-outputs)
  cover 32-way softmax and zero-mean LayerNorm. The
  [nonzero-mean capture](docs/freeane.md#nonzero-mean-gpt-2-layernorm-capture)
  rejects all 18 frozen predictions. The [four-group study](docs/freeane.md#gpt-2-four-group-reduction-orders)
  rules out a single FP16 total before descriptor scaling. [Earlier scaling](docs/freeane.md#gpt-2-scaling-before-the-four-group-merge)
  reaches 24/32 zero positions on the first fixture. Both leaders fail
  [single-swap controls](docs/freeane.md#gpt-2-single-swap-capture).
  [Seven comparisons](docs/freeane.md#joint-gpt-2-reduction-rejection)
  reject all 101,400 initial configurations. Adding original row 0
  rejects all 509,184 [tile boundary variants](docs/freeane.md#gpt-2-partial-reduction-boundaries).
  Original row 4 eliminates all nine finalists from the
  [alternative octet tree search](docs/freeane.md#alternative-gpt-2-octet-trees).
  [Sparse anchor rotation](docs/freeane.md#sparse-anchor-rotation-and-group-exchange)
  confirmed a group 3 lane effect on aligned rows. [Boundary crossings](docs/freeane.md#sparse-octet-boundary-crossing)
  show relative alignment matters; the merge remains unresolved.
  [Three distinct octets](docs/freeane.md#three-distinct-local-octets)
  reject serial ties-away merges through 19 significant bits under the
  tested reconstruction.
  [Multiple residuals](docs/freeane.md#multiple-residuals-in-distinct-octets)
  reject both 20-bit serial directions. [Joint center constraints](docs/freeane.md#joint-blank-and-residual-center-constraints)
  exclude 12 forward 24-bit centers. [Irregular residuals](docs/freeane.md#irregular-signed-residuals)
  reject all 48 grouped merges that fit four earlier captures.
  [Exhaustive binary assignments](docs/freeane.md#exhaustive-binary-octet-assignments)
  rule out fixed two-lane grouping for the 16 surviving arithmetic variants.
  The [regional tree](docs/freeane.md#regional-tree-and-independent-m1-replay)
  matches all 196,608 sparse words across eight captures. A
  [three-way local split](docs/freeane.md#within-octet-overlap-and-external-grouping-hypotheses)
  fits five overlap captures but fails dense inputs and all 16 interior
  [holdout rows](docs/freeane.md#local-cancellation-holdout).
  [Nested trees](docs/freeane.md#nested-fp16-segment-trees) reach 52/64
  dense centers. Resolve local rounding.
  The [scratch audit](docs/freeane.md#gpt-2-scratch-visibility)
  of training programs found no observable intermediate tensors. Check
  fused affine rounding with discriminating subnormals;
  [standalone multiplication](docs/freeane.md#whisper-lookup-inputs-and-independent-product-rounding)
  matched extended rounding on 64 discriminators.
  [Whisper base](docs/freeane.md#whisper-base-validation-and-scratch-regions)
  and [small](docs/freeane.md#whisper-small-residual-and-layernorm-capture)
  matched both rules. Small's [residual rounding checks](docs/freeane.md#residual-rounding-and-block-0-reuse)
  support ties-away; the residual itself was overwritten. Predict the
  [fitted centers and scales](docs/freeane.md#whisper-small-centering-and-scaling)
  from residual inputs alone before claiming native normalization replay.
  [Seven rows](docs/freeane.md#whisper-small-mean-hypotheses) reject all
  90 initial mean hypotheses. [Alternative partial accumulation](docs/freeane.md#whisper-partial-accumulation-and-precision)
  reached 1,299/1,500. [Three-input rounding](docs/freeane.md#whisper-three-input-rounding)
  and [reciprocal placement](docs/freeane.md#whisper-reciprocal-placement)
  did not improve this result.
  [GPT-2 prefill](docs/freeane.md#gpt-2-prefill-attention-scratch-capture)
  exposed only Q and V. Obtain independently captured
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
