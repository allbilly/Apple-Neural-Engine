"""Frozen supplementary Batch E matrix and matched fixtures. No device access."""
import argparse
from hashlib import sha256
import json

import numpy as np

from silicon.weight_split import vectors


SEEDS = {'discovery': 810301, 'holdout': 810302}
FIXTURES = {
    'discovery': '1a8edec0de65dfa04ec567faaea953b3afe692f99195cc63a137504e4c2dbe0f',
    'holdout': '83ee20492aa2d883ea685149653f95b22cb6211dba6e2b640fd90973ead291cb',
}
ORDER = ('B', 'L', 'H', 'W', 'S', 'T', 'C', 'F', 'D')
# (logical rows, first weight row, N, K). All but F use slices of W.
SHAPES = {
    'L': (32, 0, 8064, 4096), 'B': (32, 0, 8192, 4096),
    'H': (32, 0, 8320, 4096), 'T': (32, 8192, 1024, 4096),
    'W': (32, 0, 9216, 4096), 'S': (32, 0, 9216, 4096),
    'C': (36, 0, 8192, 4096), 'F': (32, 0, 12288, 3072),
    'D': (32, 0, 9216, 4096),
}


def plan():
    cases = {}
    for label, (m, col, n, k) in SHAPES.items():
        widths = [8192, 1024] if label == 'S' else [n]
        batches = [32, 4] if label == 'C' else [32]
        cases[label] = dict(m=m, n=n, k=k, source_col=col,
                            runtime='capped' if label == 'S' else 'matched-uncapped',
                            tile_widths=widths, row_batches=batches,
                            submissions=len(widths)*len(batches),
                            logical_macs=m*n*k, weight_bytes=n*k*2)
    order = [list(ORDER), list(reversed(ORDER))]
    jobs = sum(cases[label]['submissions'] for row in order for label in row)
    if jobs*11 > 256 or jobs > 64:
        raise ValueError('Batch E ring overflow')
    return dict(schema='freeane-t6-weight-controls-v1', cases=cases,
                seeds=dict(SEEDS), fixture_sha256=dict(FIXTURES),
                order_per_family=order, measured_jobs_per_family=jobs,
                warmups_per_call=1, separate_family_archives=True,
                excluded_from_matched_execution=['C'],
                # Additional diagnostics only. Do not replace historical predictions.
                dma_tolerance_bytes=1 << 20, max_overhead_fraction=0.05,
                rejection=['output or fixture mismatch', 'unexpected tile or row batch',
                           'unmatched, reset, overflow or lost sample',
                           'unverified units, scope or clearing semantics',
                           'collection overhead above bound'])


def fixtures(family):
    """Yield (case, weights, input, reference). S uses a capped whole plan."""
    seed = SEEDS[family]
    weights, x, expected = vectors(9216, 4096, rows=36, seed=seed)
    for label in ORDER:
        m, col, n, k = SHAPES[label]
        if label == 'F':
            yield label, *vectors(n, k, seed=seed + 100)
            continue
        w = weights[col:col+n]
        inputs = x[:m]
        output = np.ascontiguousarray(expected[:m, col:col+n])
        if label == 'D':
            inputs, output = inputs.copy(), output.copy()
            inputs[1:] = 0
            output[1:] = 0
        yield label, w, inputs, output


def fixture_hashes(family):
    result = {}
    for label, weights, inputs, output in fixtures(family):
        result[label] = {key: sha256(value).hexdigest() for key, value in
                         [('weights', weights), ('input', inputs), ('output', output)]}
    if result['S'] != result['W']:
        raise ValueError('split fixture mismatch')
    encoded = json.dumps(result, sort_keys=True, separators=(',', ':')).encode()
    if sha256(encoded).hexdigest() != FIXTURES[family]:
        raise ValueError('fixture digest mismatch')
    return result


def schedule(family):
    """Expand the frozen call order into measured submission identities."""
    spec = plan()
    hashes = fixture_hashes(family)
    for iteration, order in enumerate(spec['order_per_family']):
        for label in order:
            case = spec['cases'][label]
            row = 0
            for batch, rows in enumerate(case['row_batches']):
                col = 0
                for tile, width in enumerate(case['tile_widths']):
                    yield dict(family=family, iteration=iteration, case=label,
                               runtime=case['runtime'], m=case['m'], n=case['n'],
                               k=case['k'], batch=batch, row=row, rows=rows,
                               tile=tile, col=col, width=width, fixture=dict(hashes[label]))
                    col += width
                row += rows


def score_family(family, records):
    """Score already joined and calibrated records; never infer calibration."""
    rounds = [{} for _ in plan()['order_per_family']]
    previous = None
    for expected, record in zip(schedule(family), records, strict=True):
        identity = record['identity']
        if json.dumps(identity, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError('unexpected submission identity')
        job = record['job_id']
        if type(job) is not int or job < 0 or (previous is not None and job <= previous):
            raise ValueError('unexpected job order')
        previous = job
        if record['output_sha256'] != expected['fixture']['output']:
            raise ValueError('unexpected call output')
        groups = rounds[expected['iteration']]
        groups.setdefault(expected['case'], []).append(record['weight_read_bytes'])
    scores = [dma_diagnostics(groups) for groups in rounds]
    return dict(family=family, rounds=scores,
                dma_signature=all(s['onset'] and s['split_recovery'] for s in scores))


def dma_diagnostics(intervals):
    """Compare one round of calibrated per-submission read bytes, in tile order.

    Caller must remove independently calibrated non-weight traffic. No hardware
    interpretation of raw counter values, or attribution from these scores alone.
    """
    spec = plan()
    if set(intervals) != set(spec['cases']):
        raise ValueError('incomplete controls')
    for key, case in spec['cases'].items():
        if (len(intervals[key]) != case['submissions'] or
                any(type(v) is not int or v < 0 for v in intervals[key])):
            raise ValueError(f'bad intervals: {key}')
    # C spans two batches. Never compare its sum with one W submission.
    residual = {key: sum(intervals[key]) - case['weight_bytes']
                for key, case in spec['cases'].items() if key != 'C'}
    residual['S-B-T'] = sum(intervals['S']) - sum(intervals['B']) - sum(intervals['T'])
    tol = spec['dma_tolerance_bytes']
    return dict(residual_bytes=residual,
                proportional={k: abs(v) <= tol for k, v in residual.items()},
                onset=(abs(residual['L']) <= tol and abs(residual['B']) <= tol
                       and residual['H'] > tol and residual['W'] > tol),
                split_recovery=(residual['W'] > tol and abs(residual['S']) <= tol
                                and abs(residual['S-B-T']) <= tol
                                and abs(intervals['S'][0] - intervals['B'][0]) <= tol
                                and abs(intervals['S'][1] - intervals['T'][0]) <= tol))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixtures', choices=SEEDS)
    parser.add_argument('--schedule', action='store_true')
    args = parser.parse_args()
    doc = plan()
    if args.schedule:
        if not args.fixtures:
            parser.error('--schedule requires --fixtures')
        doc['submissions'] = list(schedule(args.fixtures))
    if args.fixtures:
        doc['fixtures'] = {args.fixtures: fixture_hashes(args.fixtures)}
    print(json.dumps(doc, sort_keys=True, indent=2))
