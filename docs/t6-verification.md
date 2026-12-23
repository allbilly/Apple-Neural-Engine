# T6 counter verification: base M1 Linux

**Stop before hardware.** Driver `dd44056` (including the readiness fix in
`d001333`), v2 trial manifest, kernel `7.3.8+`. No Linux counter samples
exist. Keep the 64 MiB padded FP16 limit in normal use. The
[trial package](ane-counter-trial.md) records a rejected binary and the
original predictions. This checklist does not authorize a module load,
register write or read.

Use the gates below in order for hardware. The offline work in 1–3 can run
independently. Record the commit, test command, output and remaining unknowns
for each gate. Reopen a passed gate only if its inputs change or a test fails.

## 1. Establish when a read is safe — blocked

1. Trace both `EnableANEClocksAndPower` branches through the calls at
   `0x9276280` and `0x9276c90` and the shutdown path through `0x9276ffc` in
   25G83. Start with the [existing decode](freeane-driver-scope.md#counter-access-review).
   For each prerequisite record the operation, ordering, success check,
   Linux equivalent and evidence after resume. Distinguish cached Apple flags
   from hardware status. The offline Gate 1 trace is now recorded there for
   the live type `0x40`; remaining unknowns are the PLL source for clock IDs
   `0x140`–`0x142`, the firmware state represented by the cached `[+0xeb]`
   guard, and any Linux equivalent for the counter window.
2. Confirm the candidate PLL1–3 mapping for `0x140`–`0x142` and identify
   which supply the counter block. Gate `0x12e` resolves to a virtual
   device with parent `ANE_SYS` at PMGR offset `0x470`.
   Five active power domains and a passing projection do not prove this.
3. Trace the firmware-ready checks back to their writers. Require evidence of
   the corresponding Linux state, or evidence that the block is accessible
   without firmware. Absence of a firmware call inside Read is insufficient.
4. Apple's H13 Start and Stop program config through a helper that issues
   one 64-bit write and one discarded 64-bit readback; neither site compares
   the value. On the live `[+0x372c]&1 == 0` path, Start also calls
   `ReadPerformanceCounters` **before** the config write. Verify whether
   hardware supports that pre-programming read. Verify the ten descriptor
   reads separately.

Offline status: the static trace is complete, but the gate is **not passed**.
No Linux counter mapping exists, the counter clock source is unidentified,
and the firmware prerequisite has no verified Linux equivalent.

**Pass:** a cited sequence covers first power-up, resume, active use and
shutdown with no unresolved dependency. If evidence runs out, leave MMIO off.
A timeout cannot reliably recover a stalled bus transaction. A supported
Linux event with equivalent per-job scope could instead enter at gate 3.

## 2. Prove the driver fails closed — code fixed, hardware path blocked

Fixed in driver `d001333`: readiness is checked inside `ane_perf_pair()`
before any access, config is read first through the same ops, and a failed
config read stops the pair. `perf_mask=0` is config-only. On T8103, probe now
also requires the `perf` resource to start exactly at the counter block
derived from the engine resource. Host tests cover config-first ordering,
config failure with no descriptor reads, mask 0, mask `0x100` (two DMA-read
reads), full masks and not-ready doing no reads.

Inspection of `ane_tm.c:394–418`: gate and snapshot checks precede PM get;
a failed get returns immediately. Under `engine_lock`, the pair helper
rechecks readiness including mapping, removed, wedged and active PM. Both
success and failure release the lock and PM reference. Host tests do not
exercise kernel PM or concurrent removal. Test those paths before a trial.

Offline page review (2026-12-23): every decodable `reg` range in the live
`/sys/firmware/devicetree/base` dump (including `reserved-memory`) was
checked and none intersects `0x26b90c000`–`0x26b90ffff`. No configfs
device-tree overlay is active.
Visible `/proc/iomem` names list only `26b800000.iommu` and `26bc04000.ane`
`engine`/`dart1`/`dart2` around the ANE. `ane_platform_probe()` enforces the
exact T8103 start `0x26b90c000`, size at least `0x1000`, page alignment and
no `engine` overlap, then reserves the resource; `ane_perf_window_offset()`
bounds every read to the 4 KiB window. The reviewed overlay maps only those
`0x1000` bytes. Static inspection verifies fail-closed power
(`pm_runtime_active` check and pair-held runtime-PM reference), locking
(`engine_lock` and `removed`/`wedged` checks) and removal paths; the kernel
PM/removal/concurrent-teardown runtime test remains pending before a trial.

| Fixture | Required result |
|---|---|
| Gate off, snapshot off, missing mapping, PM error, removed, wedged, or disabled while waiting for the lock | Zero counter-window reads for each; no PM leak |
| H13 window shifted by `0x1000`, short by one byte, wrong platform, or overlapping `engine` | Reject before access; alignment alone permits a shifted base |
| Config operation fails | No descriptors; explicit failure with no valid-looking sample |
| Mask `0` | Only the verified config sequence; no descriptor reads |
| Mask `0x100` | Config followed by two reads of DMA read at window offset `0xc0` |
| Mask `0x3ff` | Config then two passes over ten descriptors in table order; reject parameter `0x400` |
| Snapshot disabled or device wedged between begin and end | No end reads; unpaired sample excluded from analysis |
| Normal submission | `B`, start reads, push, completion, end reads, `F`; identical submission ID |

Verify the H13 resource starts at `0x26b90c000`, spans at least `0x1000`
bytes and never aliases `engine`. `getconf PAGESIZE` reports 16384 here.
Review the entire 16 KiB page `0x26b90c000`–`0x26b90ffff` for mapping conflicts;
keep software bounds at `0x1000`. Require the same checks on any fallback.
Keep the normal compile-time gate at zero. Rebuild and identify a new trial
only after review; the old hash is not an approval target.

## 3. Rehearse capture and analysis without hardware

Run from the repository root:

```sh
make -C "$HOME/ane_driver" test
.venv/bin/python -m pytest -q oracle/test_tm_calibrate.py
.venv/bin/python -m pytest -q oracle/
```

Offline rehearsal result (2026-12-23): `make -C "$HOME/ane_driver" test`
passed every host suite including `perf: ok`. The full `oracle/` suite
passed `677 passed, 1 skipped` (`test_tm_calibrate.py`: `86 passed`). A clean
build of driver commit `dd44056` against `7.3.8+` reproduces the installed
baseline Build IDs `496a59e707d68e1bb6477d6da46b3610cf00cff8` (`ane.ko`) and
`f9b3e6506a2cf7667ced0de82c4c1ebf345f0b99` (`ane_dt.ko`), matching
`/usr/src/ane-0.1.0` and `vermagic`; baseline hash, DKMS copy and rollback
identity are recorded in [the trial package](ane-counter-trial.md#build-identity).
No `MMIO=1` replacement binary or capture manifest is frozen yet; that waits
for the approved build and Gate 4 access review.

The [capture code](../silicon/tm_calibrate.py) keeps historical attribution
and sweeps pinned to `T6_BUILD_ID`. They need only TM. For a reviewed trial:

1. Freeze `trial_manifest()` v2 using the reviewed settings, schedule and
   ordered plans before measurement. Under the exclusive lock pass that
   manifest, `module_path`, `module_sha256` and a fresh `receipt_path` to
   `capture_attribution()`. The module is an uncompressed ELF. Its build ID
   must match the loaded module. Plan inspection uses prepare/free before
   warmup. `test_capture_preflight` exercises successful capture and verifies
   zero submissions on mismatches with a simulated runtime.
2. Both rings retain earlier jobs. An intact matched smoke prefix is allowed;
   capacity includes it (256 TM records at 11 per job, 64 perf slots).
   `test_trial_smoke_prefix` checks extraction, capacity, changed prefixes
   and scoring against the original timing bounds. Keep all four raw dumps.
3. Store the receipt separately from the archive. Pass the original digest
   to `analyze_trial_archive()` along with the reviewed manifest, module
   hash and matrix. Never regenerate it from an archive under review.
   `test_perf_archive_join` rejects mixed traces and rehashed mutations.
   Anyone able to replace both files can replace this evidence.

These tests exercise the offline path through timing scoring. Counter units
and physical attribution remain unverified.

## 4. Approved read-only calibration — pending gates 1–3

Require explicit approval for the exact replacement build, mapping, access
sequence and rollback. Save the installed baseline identity and test the
rollback procedure offline. Follow [load and capture](ane-counter-trial.md#load-and-capture).
Keep the lock for the entire trial. Stop on the first failed criterion.

| Case | Verification and action |
|---|---|
| Snapshot off, mask zero | Verify probe address, settings, idle clients, no faults and empty rings |
| Separate config-only dump | Save it before widening. Missing, zero, Stop-like or unexpected config: stop. Start-like bits are a candidate, not proof of counting |
| Two idle pairs | Apply the [original pair rules](ane-counter-trial.md#frozen-predictions). All zeros: stop as inconclusive. Individual zero pairs remain unclassified; no attribution from them |
| Known 32×768×768 projection | Require bit-exact output, both IRQ lines, one matched sample per tile, no loss, valid clock bounds and no fault |
| Counter arithmetic | Synthetic persistent `100→140` gives 40; verified clearing `17→40` gives 40; `0→0` alone proves nothing; reject ambiguous decrease, reset, overflow or read error |
| Units and scope | Vary weight bytes at fixed rows, then rows at fixed weights. Include an idle control. Fit raw increments against known byte increments; validate on a withheld size. Check whether resume changes the baseline before combining epochs |
| Overhead | Keep TM tracing fixed; interleave snapshots off, one descriptor and full mask in reversed orders. Compare paired host and `[B,F]` times. Predeclare the maximum tolerated perturbation before capture |

The driver always reports `UNVERIFIED` and has no known hardware reset or
overflow status source. `join_telemetry()` checks identity; the parser's
arithmetic `delta` is provisional. Require an independent calibration record
for each event used. Preserve raw values and flags. Never write config to
rescue an inactive block. If wedged, reboot to baseline; do not try to unload.

## 5. Attribute the slowdown — pending calibration

Create a versioned plan alongside `silicon/timing_audit.py`; its current
DMA/banking/tile shapes do not implement this matrix. The frozen plan is
`silicon/batch_e.py` (`freeane-m1-batch-e-plan-v1`), checked offline by
`oracle/test_batch_e.py`. Below, dimensions are `M × N × K`. Use actual padded
bytes and submission counts.

| Case | Dimensions | Check |
|---|---|---|
| B | 32 × 8192 × 4096 | 64 MiB baseline |
| T | 32 × 1024 × 4096 | Isolated 8 MiB tail |
| W | 32 × 9216 × 4096 | 72 MiB whole, one submission |
| S | W split at column 8192 | Two submissions, identical output to W; retain both IDs |
| C | 36 × 8192 × 4096 | Same logical MACs and output count as W; verify actual row padding and tile plan |
| F | 32 × 12288 × 3072 | Same weight bytes and MACs as W; different geometry and activation traffic |

`weight_split.vectors()` seeds by shape and fixes 32 rows. For B, T, W and S,
generate W once, reuse exactly the same input and slice its weights and expected
output. Hash each slice. Extend case identity to include M. If C executes
extra padded rows or submissions, reject it as a matched executed-work
control until that difference is accounted for. One active row in a 32-row
buffer is a density control. It does not establish lower executed work.

Freeze separate discovery and withheld inputs, numerical bounds, repetitions,
order and rejection rules **before capture**. Include points below and just
above 64 MiB (for example 63 and 65 MiB). Preserve every original prediction
and report misses. The following comparisons are additional diagnostics:

- Compute per-call counts from validated tile intervals. Compare W with B
  and S with B + T. For once-through weights alone, both W and S represent
  72 MiB. Account for duplicated activations and per-submission traffic before
  attributing a difference to re-fetch.
- If traffic scales normally, test L2 throttle, input stall, kernel stall and
  throttle against work and time separately. Use C and F to challenge the
  footprint interpretation. A whole-submission snapshot cannot locate an
  event in the final TM interval.
- Require an event to predict **both** onset and split recovery on withheld
  cases within the frozen bounds. If multiple explanations survive, report
  the ambiguity. DMA overlap requires synchronized busy intervals, banking
  requires a verified bank map and conflict event, and a tile dependency
  requires a dependency trace. Keep T6 open if required evidence is absent.
