# T6 counter verification: base M1 Linux

**Stop before hardware.** Review baseline: driver `94c894b`, analysis through
this commit, kernel `7.3.8+`. No Linux counter samples exist. Keep the 64 MiB padded FP16
limit in normal use. The [trial package](ane-counter-trial.md) records a
rejected binary and the original predictions. This checklist does not
authorize a module load, register write or read.

Use the gates below in order for hardware. The offline work in 1–3 can run
independently. Record the commit, test command, output and remaining unknowns
for each gate. Reopen a passed gate only if its inputs change or a test fails.

## 1. Establish when a read is safe — blocked

1. Trace both `EnableANEClocksAndPower` branches through the calls at
   `0x9276280` and `0x9276c90` and the shutdown path through `0x9276ffc` in
   25G83. Start with the [existing decode](freeane-driver-scope.md#counter-access-review).
   For each prerequisite record the operation, ordering, success check,
   Linux equivalent and evidence after resume. Distinguish cached Apple flags
   from hardware status.
2. Resolve PMGR clock IDs `0x140`–`0x142` and gate `0x12e` against the T8103
   device tree and power sequence. Identify which supply the counter block.
   Five active power domains and a passing projection do not prove this.
3. Trace the firmware-ready checks back to their writers. Require evidence of
   the corresponding Linux state, or evidence that the block is accessible
   without firmware. Absence of a firmware call inside Read is insufficient.
4. Confirm width and order of config readback at `0x190c000` from the actual
   instructions. Apple reads two 32-bit words after programming config; the
   driver uses `readq()` for both config and descriptors. Verify whether an
   independent read **before** programming is supported. Verify the ten
   descriptor reads separately.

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

Still open: `ane_perf_pair_show`'s PM/lock path is kernel code, not exercised
by host tests; D01-D06 (gate, snapshot, mapping, PM error, wedged, removed)
live in `ane_perf_ready` and need inspection or a kernel-side test. Config
read width (Apple reads two 32-bit words) remains unverified until gate 1.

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
Review the entire page `0x26b90c000`–`0x26b90ffff` for mapping conflicts;
keep software bounds at `0x1000`. Require the same checks on any fallback.
Keep the normal compile-time gate at zero. Rebuild and identify a new trial
only after review; the old hash is not an approval target.

## 3. Rehearse capture and analysis without hardware — partial

Run from the repository root:

```sh
make -C "$HOME/ane_driver" test
.venv/bin/python -m pytest -q oracle/test_tm_calibrate.py
.venv/bin/python -m pytest -q oracle/
```

**Reproduced blockers and acceptance tests:**

1. `trial_manifest()` and `verify_trial_manifest()` bind driver build ID,
   module SHA-256, kernel, runtime hashes, settings, shapes and a plan digest,
   with every field compared exactly (`test_trial_manifest`). The versioned
   `analyze_trial()` entry point verifies that manifest, then analyzes with
   the manifest's build ID and tags the result with the manifest digest
   (`test_trial_analysis_entry_point`). `analyze_attribution()` and
   `analyze_sweep()` keep the historical `T6_BUILD_ID` `c1af35e1…` pin and
   still reject another build; the test checks both paths. `capture_attribution()`
   takes an optional manifest and verifies it before returning an archive,
   but that hardware capture path is not exercised offline.
2. `stats` defaults off and is read-only after load. `host_state()` only
   proves the `ane_stats` attribute exists, so the trial must be loaded with
   `stats=1 profile_submit=1 poll_sleep_us=1`; the load procedure now says so.
   The two local runtime hashes matched `RUNTIME_LIBRARIES`.
3. The attribution capture now reads the counter ring before and after the
   run and archives both dumps with the TM text. `verify_archive()` accepts
   the four-file layout, and `join_perf_archive()` parses both, requires an
   empty pre-run ring and joins by the archived TM hash
   (`test_perf_archive_join` covers a valid join, stale pre-run samples and a
   tampered dump). The capture stops recording before the dumps; the
   documented procedure holds the exclusive lock. Passing a caller-supplied
   TM hash to `parse_perf_dump()`
   alone still cannot establish provenance; use the archive helper.
4. `analyze_sweep()` results now join: `join_telemetry()` accepts both the
   validated attribution and sweep schemas, and the sweep test joins its
   tiles. An unrelated schema is still rejected.
5. TM holds 256 records, normally 11 per job, hence at most **23** measured
   jobs; perf holds 64 samples. `MAX_RECORDED_JOBS` and `MAX_PERF_SAMPLES`
   are both enforced in the capture, and `join_perf_archive()` rejects a
   nonempty pre-run counter ring. Reading does not clear the rings, so budget
   the smoke command too; lost or stale records still abort. No automatic
   module reloads.
6. `test_perf_config_only` exercises zero, Stop and Start, and rejects stray
   descriptors. `test_perf_weight_controls` replays 14 synthetic jobs with
   nonzero baselines, idle increments and either zero or 16 MiB extra whole-call
   traffic. Both preserve `unverified`. These fixtures assume 64-byte units
   solely to test arithmetic. They cannot establish Linux units.

**Pass:** a synthetic archive goes through the intended trial entry point,
including the manifest, raw dumps, plan, join and scoring. A green parser suite
alone does not satisfy this gate.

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
DMA/banking/tile shapes do not implement this matrix. Below, dimensions are
`M × N × K`. Use actual padded bytes and submission counts.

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
