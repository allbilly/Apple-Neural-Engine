"""Batch E matched-controls plan for T6 §5 attribution.  Frozen before capture.

Versioned plan module alongside `silicon/timing_audit.py`, whose DMA/banking/tile
shapes do not implement the §5 case matrix.  This module freezes the B/T/W/S/C/F
matrix with M-extended case identity, the discovery/holdout partition, numerical
device-tick bounds, repetitions, order and rejection rules -- all **before** any
capture.  Bounds are checked, never widened: a miss is reported.

Everything here is offline-checkable on any host (no device, no `/sys`).  The
capture side runs only on the Asahi T8103 host after the reviewed telemetry
module is loaded, and binds to this plan through `plan_sha256()`.

Sources, kept separate:
- Case matrix and identity rules: `docs/t6-verification.md` §5.
- Counter measurement matrix and per-descriptor predictions:
  `docs/freeane-driver-scope.md` and `docs/ane-counter-trial.md` (not duplicated
  here; the tick bands below are what this capture measures).
- Device-tick bands: archived physical measurements under `silicon/`
  (provenance recorded per band).  These are measurements, not hypotheses; C is
  the only derived band and is marked as such.
"""
import json
from hashlib import sha256

import numpy as np

from silicon import tm_calibrate as tm
from silicon.weight_split import vectors

SCHEMA = 'freeane-m1-batch-e-plan-v1'
# Matched-uncapped is the runtime that exhibits the cliff: a 72 MiB projection
# is one tile there, while the capped runtime auto-splits it.  All bands are
# measured on this runtime.
RUNTIME = 'matched-uncapped'
LIBRARY, LIBRARY_SHA256 = tm.RUNTIME_LIBRARIES[RUNTIME]
REPEATS = 2
WARMUPS = 1
# The runtime submits at most `batch` (32) rows per submission and splits K into
# 4096-wide chunks and N into 16384-column tiles (uncapped).  Every case below
# fits one tile per call except C (36 rows -> 32 + 4) and S (two column parts).

require = tm.require


def _sha(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def case_vectors(M, n, k):
    """Generalized `weight_split.vectors()` for any M; seed n*k + k.

    Draws weights first (n x k, +/-1 FP16), then M rows each with 31 active
    columns.  Byte-identical to `vectors(n, k)` at M = 32 for every frozen shape
    (verified in oracle/test_batch_e.py).
    """
    rng = np.random.default_rng(n * k + k)
    w = rng.integers(0, 2, size=(n, k), dtype=np.int8)
    w = (2 * w - 1).astype('<f2')
    x = np.zeros((M, k), '<f4')
    expected = np.empty((M, n), '<f4')
    for row in range(M):
        cols = rng.choice(k, 31, replace=False)
        x[row, cols] = 1
        expected[row] = w[:, cols].sum(axis=1, dtype='<f4')
    return w, x, expected


def w_family():
    """Generate W once; return the shared-generation cases B, T and W (§5).

    For B, T, W and S generate W once, reuse exactly the same input and slice its
    weights and expected output.  B = rows 0..8191 of W, T = rows 8192..9215,
    input shared, expected sliced by columns.
    """
    w, x, e = vectors(9216, 4096)
    return dict(W=(w, x, e), B=(w[:8192], x, e[:, :8192]),
                T=(w[8192:], x, e[:, 8192:]))


def case_arrays(name):
    """Single source of generation: return the frozen arrays for `name`."""
    if name in ('B', 'T', 'W'):
        return w_family()[name]
    if name == 'S':
        fam = w_family()
        return dict(parts=((fam['B'][0], fam['B'][1]), (fam['T'][0], fam['T'][1])),
                    expected=fam['W'][2])
    if name == 'C':
        return case_vectors(36, 8192, 4096)
    if name == 'F':
        w = vectors(9216, 4096)[0].reshape(12288, 3072)
        rng = np.random.default_rng(12288 * 3072 + 3072)
        rng.integers(0, 2, size=(12288, 3072), dtype=np.int8)  # consume weight draw
        x = np.zeros((32, 3072), '<f4')
        expected = np.empty((32, 12288), '<f4')
        for row in range(32):
            cols = rng.choice(3072, 31, replace=False)
            x[row, cols] = 1
            expected[row] = w[:, cols].sum(axis=1, dtype='<f4')
        return w, x, expected
    if name == 'D':
        w = vectors(9216, 4096)[0]
        x = np.zeros((32, 4096), '<f4')
        x[0] = 1
        expected = np.zeros((32, 9216), '<f4')
        expected[0] = w.sum(axis=1, dtype='<f4')
        return w, x, expected
    if name in ('P63', 'P65'):
        return vectors({'P63': 8064, 'P65': 8320}[name], 4096)
    raise KeyError(name)


# Frozen SHA-256 of every case's weights, input and expected output, computed
# offline from the generation rules above.  The capture must reproduce these
# byte-for-byte (validate_hashes); a mismatch rejects the case.  The shared
# input hash (696e77e2...) across B/T/W/S and the shared weight hash (849fb553...)
# across W/F/D encode the §5 identity rules.
IDENTITY = {
    'W': ('849fb553b4204b68b4123f564375b9458f834f136ea44a1dd36431ee00e0620c',
          '696e77e2f741f9b7c0a56a0bbc88146c7a5ef5d0377b1d0160141ad98784c8a3',
          '014ee629ae1a20a9553a682ae1bd6ede2a22f65a2772c07d9d247526c9ba887e'),
    'B': ('a18630469732832fb42c53299fd2af75163864eaa4157fa98aed9091307fa7e2',
          '696e77e2f741f9b7c0a56a0bbc88146c7a5ef5d0377b1d0160141ad98784c8a3',
          'a0a328a84774dcded15a840e446a2d95689fa1324f7c634e7610bac0fe693224'),
    'T': ('d8d158051e2f92058d6b43f8ae75fa35db1c720e652635f4292f437b57b39ad2',
          '696e77e2f741f9b7c0a56a0bbc88146c7a5ef5d0377b1d0160141ad98784c8a3',
          'fe6f5c2b46ec8d2b6ac16716632de6d013d02ae92da39c72d8d583a33a7f7fab'),
    'S_parts': [('a18630469732832fb42c53299fd2af75163864eaa4157fa98aed9091307fa7e2',
                 '696e77e2f741f9b7c0a56a0bbc88146c7a5ef5d0377b1d0160141ad98784c8a3'),
                ('d8d158051e2f92058d6b43f8ae75fa35db1c720e652635f4292f437b57b39ad2',
                 '696e77e2f741f9b7c0a56a0bbc88146c7a5ef5d0377b1d0160141ad98784c8a3')],
    'S_exp': '014ee629ae1a20a9553a682ae1bd6ede2a22f65a2772c07d9d247526c9ba887e',
    'C': ('f3c0d5b5861fa620e0d1c54a4c535310fd244e9c291d84c8dbbcfa80a0ad979a',
          '9585fa0256ee461fdd4daf7ea5031b83d6bf2f76bf124d5e553eff66a669e342',
          '056010ae9d68e0d1f1bce81ffe1dfd8e207f34c08775db34ddad0f86e853c80a'),
    'F': ('849fb553b4204b68b4123f564375b9458f834f136ea44a1dd36431ee00e0620c',
          '2de23b88f6271e411ecd038b226a46456d0decad4d28b539e623361661a64b2e',
          'f704c490f162a6f278f2dade49793e11d16322a8bb4afa96eda70234f4991c55'),
    'D': ('849fb553b4204b68b4123f564375b9458f834f136ea44a1dd36431ee00e0620c',
          'daa3b824436b69d46b6655f32af0a011143606adf3b08ac0e86c17f6c83ea132',
          'ead5c3a5d4cf3dd33d6d7dddd0357553eb1f7dabf2580599ced26a2381caded8'),
    'P63': ('2b53252c40657dba432399aea49ef4aa976d13535c65a041ec83b6f0778aea02',
            '4bd5f4317030307138b604e766d68c8b6843a4bb02916230ad54ad09494f4ed8',
            '4048de273460128ad210b1ffd6ab0240b5bd1433ac583bf3a0e191c1dcd9b328'),
    'P65': ('9a495abee7f7f329c7ac801586ff186fe6d0134337463bc6d18d45594153ebea',
            '3ed53625244df01a16821412b222f5afeabe27c7df51ad8b80d3de5d1963ffd3',
            'ff3bf517e105d838cf5f4c825638caaf5c08e84da042e03e663e799fd7a4c384'),
}


# Padded weight bytes and submission counts per §5.  M is part of case identity.
# `col_parts` gives the two (n, k) column splits of S; `row_parts` gives the two
# row-group submissions of C (each still streams the full 64 MiB tile).
CASES = {
    'B':   dict(M=32, n=8192,  k=4096, submissions=1, padded_MiB=64.0),
    'T':   dict(M=32, n=1024,  k=4096, submissions=1, padded_MiB=8.0),
    'W':   dict(M=32, n=9216,  k=4096, submissions=1, padded_MiB=72.0),
    'S':   dict(M=32, n=9216,  k=4096, submissions=2, padded_MiB=72.0,
                col_parts=((8192, 4096), (1024, 4096))),
    'C':   dict(M=36, n=8192,  k=4096, submissions=2, padded_MiB=64.0,
                row_parts=(32, 4)),
    'F':   dict(M=32, n=12288, k=3072, submissions=1, padded_MiB=72.0),
    'P63': dict(M=32, n=8064,  k=4096, submissions=1, padded_MiB=63.0),
    'P65': dict(M=32, n=8320,  k=4096, submissions=1, padded_MiB=65.0),
    'D':   dict(M=32, n=9216,  k=4096, submissions=1, padded_MiB=72.0),
}


def _tm_bound(n, k):
    """Reuse the trial's frozen prediction so the two plans never disagree."""
    return tm.FROZEN_PREDICTIONS[(n, k)]


# Frozen final-interval device-tick bounds (matched-uncapped, ~24 MHz clock).
# Provenance per band; each is a measurement, never a hypothesis.  B and W reuse
# the trial's frozen predictions.  C is the only derived band (no direct anchor)
# and is marked; its rejection rule accounts for any row/submission difference
# before the band is trusted.  D carries a ratio band, not an absolute one,
# because single-row spans vary across captures.
BANDS = {
    'B':   dict(spans=_tm_bound(8192, 4096), per_submission=True,
                provenance='tm.FROZEN_PREDICTIONS; sweep per-iter [36712, 37061]'),
    'T':   dict(spans=(4773, 4780), per_submission=True,
                provenance='composition 64+8 part 1 (only direct T anchor)'),
    'W':   dict(spans=_tm_bound(9216, 4096), per_submission=True,
                provenance='tm.FROZEN_PREDICTIONS; composition per-iter [98010, 98115]'),
    'S':   dict(total=(42006, 42288), part0=_tm_bound(8192, 4096),
                part1=(4773, 4780),
                provenance='composition total; parts inherit B/T geometry bands'),
    'C':   dict(spans=_tm_bound(8192, 4096), per_submission=True, derived=True,
                total=(2 * _tm_bound(8192, 4096)[0], 2 * _tm_bound(8192, 4096)[1]),
                provenance='DERIVED from B (2 x 64 MiB tile); no direct C anchor'),
    'F':   dict(spans=(83165, 89465), per_submission=True,
                provenance='sweep_3072 per-iter [83165, 89465], median 86315'),
    'P63': dict(spans=(36492, 37204), per_submission=True,
                provenance='sweep per-iter (fast, 63 MiB below 64 MiB)'),
    'P65': dict(spans=(43048, 43260), per_submission=True,
                provenance='sweep per-iter (slow, 65 MiB above 64 MiB)'),
    'D':   dict(ratio=(0.97, 1.03),
                provenance='E3 density bandwidth band; no absolute band'),
}


# Discovery cases fit/select the explanatory event; holdout cases are withheld
# and prediction-checked.  §5: require an event to predict both onset and split
# recovery on withheld cases within the frozen bounds.  Holdout includes the
# onset straddle (P63/P65), split recovery (S) and the matched controls.
DISCOVERY = ('B', 'T', 'W')
HOLDOUT = ('P63', 'P65', 'S', 'C', 'F', 'D')
# Frozen order per iteration: discovery first, then holdout.  Iteration 1
# reverses the order to counterbalance position effects.
ORDER = ('B', 'T', 'W', 'P63', 'P65', 'S', 'C', 'F', 'D')


# Rejection rules frozen before capture (§5).  A violation rejects the case or
# the capture; nothing is widened to accommodate it.
REJECTIONS = (
    'C requires exactly 2 submissions of 32 and 4 rows, no padded rows; each '
    'streams the full 64 MiB tile.  Extra rows or submissions reject C as a '
    'matched executed-work control until the difference is accounted for.',
    'S must reproduce W output bit-for-bit (S_exp == W expected hash) and keep '
    'both submission IDs.',
    'Any case whose computed hashes differ from IDENTITY is rejected.',
    'D is a density control only; a materially faster single row is reported, '
    'not absorbed, and does not establish lower executed work.',
    f'11 measured submissions per iteration x {REPEATS} iterations = 22 must '
    f'fit {tm.MAX_RECORDED_JOBS} recorded jobs (warmups run profile_events=0).',
)


def plan():
    """The frozen Batch E plan as a canonical dict."""
    return dict(
        schema=SCHEMA, runtime=RUNTIME, library=LIBRARY,
        library_sha256=LIBRARY_SHA256, repeats=REPEATS, warmups=WARMUPS,
        cases={name: dict(spec) for name, spec in CASES.items()},
        identity=IDENTITY, bands=BANDS,
        discovery=list(DISCOVERY), holdout=list(HOLDOUT), order=list(ORDER),
        rejections=list(REJECTIONS),
        measured_submissions_per_iteration=sum(
            c['submissions'] for c in CASES.values()),
    )


def plan_sha256():
    blob = json.dumps(plan(), sort_keys=True, separators=(',', ':')).encode()
    return sha256(blob).hexdigest()


def validate_hashes(name, weights, x, expected):
    """Reject unless computed hashes match the frozen IDENTITY for `name`."""
    require(name in IDENTITY and name != 'S', f'{name} identity entry')
    fw, fx, fe = IDENTITY[name]
    require(_sha(weights) == fw, f'{name} weights hash')
    require(_sha(x) == fx, f'{name} input hash')
    require(_sha(expected) == fe, f'{name} expected hash')
    return IDENTITY[name]


def validate_split(parts, expected):
    """Reject unless S parts and expected match IDENTITY (S output == W)."""
    require(len(parts) == len(IDENTITY['S_parts']), 'S part count')
    for i, ((w, x), (fw, fx)) in enumerate(zip(parts, IDENTITY['S_parts'])):
        require(_sha(w) == fw, f'S part {i} weights hash')
        require(_sha(x) == fx, f'S part {i} input hash')
        require(_sha(expected) == IDENTITY['S_exp'], 'S expected hash')
    return IDENTITY['S_parts'], IDENTITY['S_exp']


def check_c_plan(row_counts):
    """Reject C unless the runtime runs exactly 32 + 4 rows, no padding (§5)."""
    rows = list(row_counts)
    require(rows == list(CASES['C']['row_parts']),
            'C row/submission plan differs from frozen 32 + 4')
    return True


def capacity_check():
    """Measured submissions must fit the TM ring (warmups profile_events=0)."""
    per_iteration = sum(c['submissions'] for c in CASES.values())
    total = per_iteration * REPEATS
    require(total <= tm.MAX_RECORDED_JOBS,
            f'ring capacity: {total} measured submissions exceed '
            f'{tm.MAX_RECORDED_JOBS}')
    return dict(per_iteration=per_iteration, total=total,
                max_recorded_jobs=tm.MAX_RECORDED_JOBS, fits=True)


def check_spans(measured):
    """Compare measured per-submission final-interval spans with frozen bands.

    `measured` maps case name -> list of per-submission final_tick_span values.
    Returns per-check rows with within_range; bounds are never widened and
    misses are reported.
    """
    rows = []

    def add(case, value, lo, hi):
        rows.append(dict(case=case, value=value, predicted=[lo, hi],
                         within_range=lo <= value <= hi))

    for name in ORDER:
        if name == 'D':
            continue
        band, spans = BANDS[name], list(measured[name])
        require(len(spans) == CASES[name]['submissions'], f'{name} submission count')
        if name == 'S':
            add('S.total', sum(spans), *band['total'])
            add('S.part0', spans[0], *band['part0'])
            add('S.part1', spans[1], *band['part1'])
        elif name == 'C':
            for i, sp in enumerate(spans):
                add(f'C.sub{i}', sp, *band['spans'])
            add('C.total', sum(spans), *band['total'])
        else:
            for i, sp in enumerate(spans):
                add(name if len(spans) == 1 else f'{name}.sub{i}', sp,
                    *band['spans'])
    return rows


def check_density(dense_ticks, single_row_ticks):
    """D (single active row) vs W (dense) at fixed weights, same capture.

    §5: one active row in a 32-row buffer is a density control; it does not
    establish lower executed work.  The ratio must stay in the E3 bandwidth
    band; a materially faster single row is reported, not absorbed.
    """
    lo, hi = BANDS['D']['ratio']
    ratio = dense_ticks / single_row_ticks
    return dict(dense=dense_ticks, single_row=single_row_ticks,
                dense_over_single_row=ratio,
                within_bandwidth_band=lo <= ratio <= hi)


def check_onset_recovery(measured):
    """Require one event to predict onset AND split recovery on holdouts.

    Onset straddle: P63 (63 MiB) lands in the fast band, P65 (65 MiB) in the
    slow band, W (72 MiB whole) in the slow band.  Split recovery: S part0 lands
    in the B band and part1 in the T band, total in the S band.  Holdout
    controls C and F must land in their frozen bands.  Misses are reported;
    bounds are never widened.
    """
    rows = check_spans(measured)
    onset = [r for r in rows if r['case'].split('.')[0] in ('P63', 'P65', 'W')]
    recovery = [r for r in rows if r['case'].startswith('S.')]
    holdout = [r for r in rows if r['case'].split('.')[0] in HOLDOUT]
    misses = [r for r in rows if not r['within_range']]
    return dict(onset=onset, recovery=recovery, holdout=holdout, misses=misses,
                predicts_onset_and_recovery=not any(
                    not r['within_range'] for r in onset + recovery + holdout))