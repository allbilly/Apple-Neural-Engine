# Mac runbook: base M1

The [Asahi inventory](asahi-run.md#asahi-739-inventory) found no suitable
event on 7.3.9. The offline review resolved the physical register mapping
from the macOS device tree; a Linux mapping for the ANE aperture and hardware
readiness still block access. No macOS workload run is pending. See the
[measurement archive](docs/macos-measurements.md) for results and
reproduction commands.

## Counter access

This review can run on Asahi. The [25G83 analysis](docs/freeane-driver-scope.md#t8103-restore-analysis)
already identifies the descriptor table and direct Start, Stop and Read
callers. Work offline; no register probes.

1. Use the [T8103 25G83 extraction instructions](docs/freeane-driver-scope.md#t8103-restore-analysis)
   if the local segments are absent. From the repository root, inspect the
   descriptor table with `python3 -m silicon.h13_perfcounter build/t8103-25G83`.
2. Follow `EnableSubblocksClocksAndPower` and the indirect calls in
   `EnableANEClocksAndPower` through teardown. For each required domain,
   clock and firmware handshake, record the instruction address, Linux
   equivalent and failure path. Include resume failure, timeout and suspend.
   A runtime-PM reference alone does not prove the counter block is live.
3. Document each proposed register's purpose, width, side effects and reset
   behavior. Predict raw deltas for a known workload and an idle control.
   For a future approved test, predict two snapshots with no intervening work:
   a nonzero value repeats if persistent or drops to zero if cleared on read.
   Two zeros are inconclusive. The macOS 64-byte client unit alone cannot
   establish either behavior.
4. Give the [driver reviewer](asahi-run.md#2-if-the-driver-needs-instrumentation)
   the evidence, proposed sequence, predictions and conditions that forbid
   access. If a prerequisite has no verified Linux equivalent, leave MMIO
   disabled and document the missing evidence.

Outcome on Asahi 7.3.9 (no register access): steps 1–2 are recorded in the
[access review](docs/freeane-driver-scope.md#counter-access-review). The
T8103 macOS device tree places the H13 counters at `0x26b90c000` inside the
ANE's 32 MiB aperture at `0x26a000000`, while Linux maps only the 144 KiB
engine subrange. Linux also has no ANE clock driver and no equivalent of
Apple's firmware-ready handshake. MMIO therefore stays disabled. Reopen only
after a reviewed platform mapping change and evidence for each clock and
firmware prerequisite, then repeat steps 3–4 with the driver reviewer.
