# T6 counter verification: base M1 Linux

**Stop before hardware.** Review baseline: driver `eb44896`, analysis `ba56be8`,
kernel `7.3.8+`. No Linux counter samples exist. Keep the 64 MiB padded FP16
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

## 2. Prove the driver fails closed — blocked

`ane_tm.c:415` calls the config reader before `ane_perf_pair()` checks
readiness. Move that decision under `engine_lock` after acquiring PM and
before any config access. Stop on failed config. Exercise the actual shared
config-plus-pair path with a mock access log; `tests/perf.c` currently tests
the descriptor helper alone. Check PM and lock release on every return.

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

1. `capture_attribution()` and `analyze_attribution()` pin `T6_BUILD_ID`
   `c1af35e1…`. Substituting the rejected trial's actual ELF ID `f7b0f349…`
   in a synthetic capture gives `capture identity`. Preserve historical
   validation. Add a versioned trial manifest binding the reviewed driver ID,
   module SHA-256, kernel, runtime hashes, settings and plan. Accept only an
   exact match; change each field independently and require rejection.
2. `stats` defaults off and is read-only after load. Require `stats=1`,
   `profile_submit=1`, `poll_sleep_us=1` and a working `ane_stats` before
   any workload. The two local runtime hashes matched `RUNTIME_LIBRARIES`.
3. The attribution capture reads the TM ring only. Archive both raw rings
   before and after the run, under one exclusive lock with recording stopped
   for the dumps. Bind both hashes in the capture manifest. Passing a caller-
   supplied TM hash to `parse_perf_dump()` alone cannot establish provenance.
   Swap one dump between runs with reused IDs and require rejection.
4. `analyze_sweep()` changes the schema; `join_telemetry()` rejects that
   result with `wrong TM trace` even with the right hash. Join the validated
   attribution result before summarizing, or support a separately validated
   sweep schema. Test both valid shapes and an unrelated schema.
5. TM holds 256 records, normally 11 per job, hence at most **23** measured
   jobs; perf holds 64 samples. Reading does not clear the rings. Budget the
   smoke command too. Use a verified empty start or implement and test bounded
   before/after extraction. Reject loss, stale extra records that break the
   budget, missing IDs, duplicate IDs, IRQ disagreement and timestamps outside
   `[B,F]`. No automatic module reloads.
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
