# Remaining work

## Asahi M1 numerical verification

These improve the RTL's fidelity to measured M1 behavior. They are separate
from runtime performance and counter access, which are tracked in
`~/freeane` and `~/ane_driver`.

- [ ] **Capture a native width-64 FP16 sum.** No independently reviewable
  T8103 trace exists. Record the descriptor, placement events and raw
  input/output bits with two destination fills. Matmul against ones is a
  useful control and cannot establish native `reduce_sum` behavior. See
  [width-64 sum traces](docs/freeane.md#independent-width-64-sum-traces).
- [ ] **Capture standalone and fused M1 SiLU.** Only a composed
  sigmoid-times-input operation is measured, and it disagrees with the M2
  standalone table. Independent captures would separate the two.
  See [activation probes](docs/freeane.md#exhaustive-fp16-activation-probes).
- [ ] **Verify native M1 normalization rounding.** The measured square
  table's effect on RMSNorm is currently only a simulation (`norm_probe`).
  See [RMSNorm and softmax traces](docs/freeane.md#offline-rmsnorm-and-softmax-traces).
- [ ] **Resolve equal-variance LayerNorm gradient scale.** Identical input
  multisets produced different scales; centering, variance reduction and
  gradient corrections remain hidden.
  See [equal-variance gradient controls](docs/freeane.md#equal-variance-gradient-controls).
- [ ] **Model the measured activation tables in RTL.** The epilogue
  currently consumes measured tables; no closed-form model has survived
  testing. See [epilogue rules](docs/numerics.md#epilogue-oraclem2_epiloguepy-measured).

## Physical FPGA

- [ ] Provision an isolated `freeane-ypcb` runner with XC7K480T YPCB, DLC10,
  Vivado and `hw_server`. Confirm `xc7k480t_0` on JTAG. Dispatch the
  [workflow](.github/workflows/freeane.yml) on `main` with `fpga=true` and
  `hardware` environment approval. Archive timing, utilization, bitstream
  identity and the [VIO result](fpga/ypcb_m1/program_read.tcl):
  `pass=1`, `done=1`, `test_idx=9`.
- [ ] Follow the [`feat/fpga` board checklist](https://github.com/allbilly/Apple-Neural-Engine/blob/feat/fpga/todo.md#p3--fpga-accelerated-rtl-verification)
  for `freeane-bulk` timing closure, bit-exact JTAG replay, paired Verilator
  benchmarks and the private layer replay.
- [ ] Identify the Tang Nano Gowin bitstream with a Tang Nano 20K or another
  Gowin programmer. See the [FPGA inventory](docs/fpga_project_inventory.md).
