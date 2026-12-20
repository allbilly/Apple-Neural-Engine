# Mac runbook: base M1

The [Asahi inventory](asahi-run.md#asahi-739-inventory) found no suitable
event on 7.3.9. Continue with the offline review below.
No macOS workload run is pending. See the [measurement archive](docs/macos-measurements.md)
for results and reproduction commands.

## Counter access

Use this path only if Asahi lacks a supported source. The blocker is proving
when the hardware can be accessed safely. Work offline; no register probes.

1. Use the [T8103 25G83 extraction instructions](docs/freeane-driver-scope.md#t8103-restore-analysis)
   if the local segments are absent. From the repository root, inspect the
   descriptor table with `python3 -m silicon.h13_perfcounter build/t8103-25G83`.
2. Trace callers of Start, Stop and Read through power-up, clock enable,
   firmware readiness and teardown. Record the guards and ordering with
   instruction addresses. Compare each prerequisite with the Asahi driver's
   runtime-PM lifetime, including errors, timeouts and suspend. The three
   routines alone do not show which domains must be live.
3. Document each proposed register's purpose, width, side effects and reset
   behavior. Predict raw deltas for a known workload and an idle control.
   Establish the raw scale and predict how repeated reads distinguish
   persistent counters from counters that clear on read.
4. Give the [driver reviewer](asahi-run.md#2-if-the-driver-needs-instrumentation)
   the evidence, proposed sequence, predictions and conditions that forbid
   access. If a prerequisite has no verified Linux equivalent, leave MMIO
   disabled and document the missing evidence.

## Optional debug cache investigation

Reopen only if an authorized service export or compiler report ties a readable
artifact to the **loaded service cache entry**. Verify `__DEBUG,__debug_info`
on that entry and successful evaluation with a nonzero stats mask. Keep this
investigation independent of Linux attribution.
