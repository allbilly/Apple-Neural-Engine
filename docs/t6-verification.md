# T6 counter verification: base M1 Linux

**Stop before further hardware access.** Driver `94c894b`, v2 trial manifest,
kernel `7.3.8+`. The [single config read](ane-counter-trial.md#single-config-experiment)
returned Stop-like `0xfff`. A separate [8 MiB workload](ane-counter-trial.md#two-read-dma-review)
returned DMA read `0 → 0`, an uncalibrated miss. Keep the 64 MiB padded FP16
limit in normal use. The [trial package](ane-counter-trial.md) records a
rejected binary and the original predictions. This checklist does not
authorize a module load, register write or read.

Use the gates below in order for hardware. The offline work in 1–3 can run
independently. Record the commit, test command, output and remaining unknowns
for each gate. Reopen a passed gate only if its inputs change or a test fails.

## 1. Establish when a read is safe — blocked

1. Compare the [25G83 power and activation sequence](freeane-driver-scope.md#counter-access-review)
   with the target guest. Both Start sites and the final Stop path have
   been inspected offline. Verify whether optional indirect calls run.
   For each prerequisite record the operation, ordering, success check,
   Linux equivalent and evidence after resume. Distinguish cached Apple flags
   from hardware status.
2. Confirm the candidate PLL1–3 mapping for `0x140`–`0x142` and identify
   which supply the counter block. Gate `0x12e` resolves to a virtual
   device with parent `ANE_SYS` at PMGR offset `0x470`.
   Five active power domains and a passing projection do not prove this.
3. Trace the firmware-ready checks back to their writers. Require evidence of
   the corresponding Linux state, or evidence that the block is accessible
   without firmware. Absence of a firmware call inside Read is insufficient.
4. Apple's H13 Start and Stop each issue a single 64-bit readback after
   programming config. The driver uses `readq()`. Verify whether an
   independent read **before** programming is supported. Verify the ten
   descriptor reads separately.

**Pass:** a cited sequence covers first power-up, resume, active use and
shutdown with no unresolved dependency. If evidence runs out, leave MMIO off.
A timeout cannot reliably recover a stalled bus transaction. A supported
Linux event with equivalent per-job scope could instead enter at gate 3.

**Current decision:** dynamic m1n1 tracing is the only remaining evidence
path that does not require further unvalidated Linux register access.
Neither Linux read showed counter movement (`0xfff` config, DMA `0 → 0`).
The trace must be compared with the archived 25G83 disassembly because the
guest build may differ. It cannot observe firmware-internal transactions,
every PLL dependency or exact timing. Its absence of an event is
inconclusive. Do not replay a trace as writes.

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

The [v1 supplemental plan](../silicon/t6_controls.py) is included in Batch E
as `weight_controls`, independently of the original DMA/banking/tile digest.
SHA-256 `c31ac5de1466b4bb24213e7146d49b6853d6e37fe0882725e8ff02209314d6e5`.
Reproduce with `python3 -m silicon.t6_controls --fixtures discovery` or
`--fixtures holdout`. This generates CPU fixtures only. Below, dimensions are
`M × N × K`. Use actual padded bytes and submission counts.

| Case | Dimensions | Check |
|---|---|---|
| B | 32 × 8192 × 4096 | 64 MiB baseline |
| T | 32 × 1024 × 4096 | Isolated 8 MiB tail |
| W | 32 × 9216 × 4096 | 72 MiB whole, one submission |
| S | W split at column 8192 | Two submissions, identical output to W; retain both IDs |
| C | 36 × 8192 × 4096 | Same logical MACs and output count as W; rejected as an executed-work match |
| F | 32 × 12288 × 3072 | Same weight bytes and MACs as W; different geometry and activation traffic |
| L, H | 32 × {8064,8320} × 4096 | 63 and 65 MiB slices bracketing B |
| D | Same as W | Single active row; density only |

The pinned FreeANE `2fb6952:src/freeane.cpp:181–222` loops over 32-row
batches, padding inputs and issuing a submission for each. C therefore
executes batches of 32 and 4 valid rows. Confirm both IDs; exclude C from
matched execution comparisons. B, T, W and S share inputs, sliced weights
and reference outputs. The plan pins SHA-256 hashes for both fixture sets.

Use one archive per family. Run B,L,H,W,S,T,C,F,D then reverse, one
unrecorded warmup per call, 22 measured jobs per family. Reject overhead
above 5% in either paired host or B–F duration medians. The new DMA
diagnostic uses an absolute 1 MiB tolerance **after** independent
calibration and subtraction of non-weight traffic. Require L and B within
tolerance, H and W above it, and recovery within tolerance for S, S−B−T
and both corresponding split tiles. Score each round separately. A miss
stays a miss; this diagnostic cannot override the earlier predictions.
Both proposed limits are prospective experiment choices. They have no
physical validation yet. The standard Cartesian TM runner remains unsuitable
for live Batch E. The [offline adapter](../silicon/t6_batch_e.py) uses
separate capture, manifest and archive schemas:

1. `calls(family, plans)` accepts `plan_info` snapshots keyed by case and
   produces 18 ordered call specs. Store each as `{'spec': spec}` in
   `capture['cases']`. S uses two tiles; C repeats tile zero for rows 0–31
   and 32–35. These identities come from the reviewed schedule, not TM fields.
2. `manifest(capture, module_sha256)` builds a review candidate. Supply an
   independently reviewed copy to `preflight()` with both starting dumps.
   It checks the frozen fixtures, runtime hashes, plans and room for 22 jobs.
3. `analyze(archive, reviewed, module_sha256, receipt_sha256)` requires the
   independent receipt, both raw rings, per-call output hashes, profiles and
   44 jobs in the stats delta including warmups. It returns raw paired samples
   with `calibrated=False`. Never substitute `delta` for corrected bytes.

Offline example: `python3 -m pytest -q oracle/test_tm_calibrate.py -k batch_e`.

Add `--schedule` to the fixture command to export the expected submission
identities. `score_family()` checks those identities, increasing job IDs,
whole-call output hashes and both rounds of corrected read bytes. It assumes
an independent join to verified raw captures and calibration. Its result
alone cannot establish attribution or detect omitted unrelated jobs.

**Matched boundary timing (host time only, no counters).** The
[archive](../silicon/t6_boundary.json) from `python3 -m silicon.t6_boundary`
uses one W fixture, identical input and checked outputs, 21 interleaved
repeats. The capped and uncapped runtimes are the same up to 65 MiB
(ratios 0.99, 0.96, 1.03). Uncapped is 1.39× at 68 MiB and 1.90× at 72 MiB;
capped stays flat per MiB. The 63 and 64 MiB controls, both single-tile,
already differ by up to 4%, so only the larger ratios exceed noise. This
validates the cap as a timing workaround between 65 and 68 MiB. It does not
identify the mechanism, the exact onset, or counter values, and it does not
justify relaxing the cap.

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
