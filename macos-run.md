# macOS ANE work

Only steps that need macOS on the physical M1 belong here: ANE runtime work
and kernel-extension extraction from the T8103 install. Hosted macOS CI work
(compiler experiments, artifacts) is in [todo.md](todo.md), and so is all
Linux/Asahi work.

## Runtime and counters (macOS on the physical M1)

- [ ] Find whether `aned` really zeroes `StatsMask` for third-party clients and
  whether a debug-compiled program with a non-zero mask loads. This is the
  untried cell.
- [ ] Trace `_ANEModel.perfStatsMask` → `_ANEPerformanceStats`
  (`driverMaskForANEFMask:` 0→0, 1→1, 2→4, 4→8, 8→2, >0xF→0).
- [ ] Resolve `ANEHWDevice+0x372d`, the byte `StartPerformanceCounters` reads
  at two sites and the kext text never writes.
- [ ] IOReport whole-engine DRAM bytes, energy and clock residency around
  CoreML workloads for the frozen sizes below.
- [ ] If IOReport is not enough, read the 24 per-descriptor counters out of
  the stats buffer (layout from the debug section).

### Frozen IOReport experiment

Same weight-byte series as the TM sweep, measured on macOS with the ANE,
recording DRAM bytes, energy and clock residency:

| Size | Prediction to check |
|---|---|
| 60, 63, 64 MiB | flat bytes/MiB (H1) |
| 65, 68, 72 MiB | a slope rise if above-cap work re-reads weights (H1); flat if it is pure bandwidth (H2) |
| 64+8, 36+36, 4×18 MiB | split traffic close to the sum of parts under H1 |

Decision rules are in
[docs/freeane-driver-scope.md](docs/freeane-driver-scope.md#controlled-weight-cliff-experiments).
Record predictions before capturing; report misses, do not widen ranges.

## Kernel extension extraction (real T8103 macOS install)

- [ ] The option probe at `2c6d6cb` found `BootKernelExtensions.kc` (204
  entries) and `SystemKernelExtensions.kc` (172 entries), both `MH_FILESET`,
  but no ANE kext among their entries; the plain `kernel.release.*` files are
  `MH_EXECUTE`. On the M1's macOS (or an IPSW kernelcache), archive
  `AppleH11ANEInterface` and dump `ANEH13_PerfCtr`, `initStatsBufferSection`,
  `StartPerformanceCounters`, `ReadPerformanceCounters`, `statsMask` and
  `__debug_info`. [silicon/kernelcache_ane.py](silicon/kernelcache_ane.py)
  checks the file type and carves the kext by file offset.
