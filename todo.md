# Remaining work

## Asahi M1 numerical verification

These improve the RTL's fidelity to measured M1 behavior. They are separate
from runtime performance and counter access, which are tracked in
`~/freeane` and `~/ane_driver`.

- [ ] **Independently verify native width-64 FP16 sum.** Batch B already
  replays 1,098 Apple HWX sum rows from `silicon/m1_reduce_w64.npz`.
  T2 has the descriptor and both fills. Establish independent per-job
  placement and completion evidence, then import with the reviewer's hash.
  Global `profile_last` snapshots lack job IDs. See
  [width-64 sum traces](docs/freeane.md#independent-width-64-sum-traces).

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
