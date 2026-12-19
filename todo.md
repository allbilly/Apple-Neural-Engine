# FreeANE on base M1: remaining work

**Next: export Apple compiler artifacts for batches B–D.** The
[coverage audit](silicon/oracle_rtl_coverage.py) counts 21/45 archives
bit-exact (508,032 words). Batch A passed GPT-2 affine discovery and
holdout (49,152 words). The other 24 include partial results, diagnostics
and timing data. See [oracle batches](plan.md#oracle-batches) for scope.

Run hardware tests locally on Asahi. [Model, layer and decode replay](docs/freeane.md#local-m1-replay)
passed. Hosted macOS supplies offline compiler results. Keep
[experimental submissions disabled](docs/freeane.md#driver-compatibility-gate)
until independently qualified. Treat FreeANE and llama.cpp as dependencies.

Integration pins: `allbilly/freeane` `2fb695284a5e3935ee5d0cda830c4332d1551bc6`
and `allbilly/llama.cpp` `7c36cef952d9fbb9c6041d88e5c613237d904ddc`.

## Shared preparation for B–D

- [ ] **Local, offline:** map each case to a graph, geometry, weights,
  observable outputs and controls. Reuse existing generators and splits.
  Deduplicate identical compile requests across input vectors and fills.
- [ ] **GitHub Actions, macOS 26:** extend the [H13 workflow](.github/workflows/h13-compiler.yml)
  to retain Apple HWX, MIL, weights, decoded descriptors and a versioned
  hash manifest. Test export and import with missing and altered files.
  Compile the batch and record unsupported graphs individually.
- [ ] **Asahi, offline:** verify the downloaded bundle against reviewed hashes.
  Map each HWX to the local loader, buffers, constants and request layout.
  Flag missing runtime data or incompatible formats before device access.
- [ ] **Local qualification:** review each exact program and execution path
  against [T2 safety requirements](plan.md#t2--first-native-width-64-result).
  Keep driver work in `~/ane_driver`. Prioritize the one-input width-64 sum.

## Batch B — T2/T3 native reductions

- [ ] Obtain a [width-64 native sum capture](docs/freeane.md#independent-width-64-sum-traces)
  from a qualified T8103 path. Require one input, placement and completion
  evidence, reviewed descriptor and package hashes, and both destination fills.
  Check 64 ones and `[4096] + [1]*63` (4156 vs 4160). **Stop after four
  submissions for review.** An alternative source
  is the [issue #2 capture request](docs/issue-2-base-m1.md).
- [ ] After admission review, collect the 1,096-row width-64 follow-up.
  Group the 240 original and [189 supplemental cases](silicon/reduction_batch.py)
  by qualified geometry, including both padded-64 cancellation orders.
  Extend the [measured 32-row axis-2 model](docs/freeane.md#measured-axis-2-sum-over-32-rows)
  to the original width-48 cancellation orders and width 1025 once qualified.
  Check whether the measured eight-row grouping, rounding and overflow
  recovery and [exponent-31 behavior](docs/freeane.md#raw-exponent-31-and-signed-zero-probes)
  generalize across shapes and axes. The [softmax gradient readout](docs/freeane.md#softmax-gradient-axis-3-readout)
  supports transfer to 384 inferred axis-3 sums at width 32.

## Batch C — T4 activations

- [ ] [Capture standalone and fused activations](docs/freeane.md#exhaustive-fp16-activation-probes)
  over all 65,536 inputs for SiLU, tanh, exact GELU, exp, erf and softplus.
  Use both fills and matched K=1/K=256 matmul controls.
  [Apple task comparisons](docs/freeane.md#additional-h13-compiler-probes)
  show five lookup post-operations and a multi-task softplus chain. Keep
  whole-chain softplus and composed `x*sigmoid(x)` separate from fused results.

## Batch D — T5 normalization

- [ ] [Import normalization traces](docs/freeane.md#importing-independent-base-m1-normalization-traces)
  for native mean, max, rsqrt, RMSNorm and softmax. Add a separate
  reciprocal probe for the predicted softmax denominators. Resolve the
  36/384 softmax reciprocal discrepancies without supplying fitted reciprocals.
- [ ] Capture the [five LayerNorm stages](silicon/norm_stages.py) for the
  equal-variance and witness families. [GPT-2 graph outputs](docs/freeane.md#measured-gpt-2-graph-outputs)
  and [inferred GPT-2 centers](docs/freeane.md#nested-fp16-segment-trees)
  leave local rounding unresolved. Separate variance rounding from rsqrt
  in the [order-sensitive forward and gradient scales](docs/freeane.md#equal-variance-forward-replay).
  Compare squared deviations against the [measured square](docs/freeane.md#measured-m1-elementwise-square).
- [ ] Predict all 1,500 [Whisper centers and scales](docs/freeane.md#whisper-small-centering-and-scaling)
  from residual inputs alone. Verify Whisper affine subnormal rounding
  independently of the completed GPT-2 affine batch.

## Batch E — T6 internal timing (independent)

- [ ] Obtain [internal counters or traces](docs/freeane.md#internal-timing-evidence-and-experiment-design) separating DMA overlap, SRAM
  banking and tile stalls. The [large-buffer sweep](docs/freeane.md#large-weight-buffers-on-base-m1)
  reproduced the slowdown above 64 MiB. Its cause remains unverified.

## Verification after each numerical batch

- [ ] Verify receipts and both fills, freeze predictions before opening
  holdouts, then compare Python and RTL against every compatible raw archive.
  Run `make test-m1-oracles`, `make test-reduction-rtl`, the full `oracle/`
  test suite and `git diff --check`. Update coverage and commit reviewed results.
- [ ] Before enabling GGML `SUM_ROWS` or normalization offload, require
  bit-exact native replay, fallback checks and [benchmarks](plan.md#phase-c--rtl-integration-and-completion)
  against CPU and applicable projection paths.

## FPGA — tracked on `feat/fpga`

Keep physical implementation and the [board checklist](https://github.com/allbilly/Apple-Neural-Engine/blob/feat/fpga/todo.md#p3--fpga-accelerated-rtl-verification)
on that branch. Continue Verilator regression tests on `main`.
