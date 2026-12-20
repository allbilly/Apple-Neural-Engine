"""Measure equal-byte weight factorizations on base M1 (E2).

Dense matmul shapes with the same logical weight bytes but different N/K
factorizations separate a pure capacity threshold (H1/H2 predict equal times)
from bank, stride or addressing effects (H4 predicts differences).  This uses
the verified uncapped runtime, host timing and bit-exact output checks; no TM
telemetry is involved, so it runs without root.
"""
import argparse
import fcntl
import json
from hashlib import sha256
from pathlib import Path
import platform
from statistics import median
import time

import numpy as np

from silicon.cliff_compare import Runtime, host_state
from silicon.weight_split import vectors


SCHEMA = 'freeane-m1-weight-factorization-v1'
LIBRARY = Path('build/cliff-matched-uncapped.so')
PARAMS = Path('/sys/module/ane/parameters')
GROUPS = (
    (64, ((8192, 4096), (16384, 2048), (4096, 8192))),
    (72, ((9216, 4096), (18432, 2048))),
)
REPEATS = 16
WARMUPS = 2
REPO = Path(__file__).resolve().parent.parent


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def measure(runtime, n, k):
    weights, x, expected = vectors(n, k)
    plan = runtime.prepare(n, k, weights)
    try:
        info = runtime.plan_info(plan, n, k)
        y = np.empty_like(expected)
        for _ in range(WARMUPS):
            y.fill(np.nan)
            call = runtime.run(plan, len(x), x, y)
            require(np.array_equal(y.view('I'), expected.view('I')), 'warmup mismatch')
        samples = []
        for _ in range(REPEATS):
            y.fill(np.nan)
            call = runtime.run(plan, len(x), x, y)
            require(call['submissions'] == info['tile_count'],
                    'unexpected submissions')
            require(np.array_equal(y.view('I'), expected.view('I')), 'output mismatch')
            samples.append(dict(run_ns=call['run_ns'],
                                blocking_ns=call['profile'][0]['blocking_ns'],
                                wait_ns=call['profile'][0]['wait_ns']))
        return dict(n=n, k=k, MiB=2*n*k/2**20, tiles=info['tile_count'],
                    chunks=info['chunks'],
                    tile_widths=[t['n'] for t in info['tiles']],
                    max_tile_MiB=max(t['padded_weight_bytes'] for t in info['tiles'])/2**20,
                    output_sha256=sha256(expected.tobytes()).hexdigest(),
                    samples=samples)
    finally:
        runtime.free_plan(plan)


def capture():
    require(b'apple,t8103\0' in Path('/proc/device-tree/compatible').read_bytes(),
            'requires base M1')
    with (Path.home()/'ane.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        driver = host_state(PARAMS)
        runtime = Runtime('uncapped', REPO/LIBRARY, PARAMS)
        runtime.open()
        try:
            report = dict(schema=SCHEMA, kernel=platform.release(),
                          device='apple,t8103', driver=driver,
                          library=dict(path=str(LIBRARY),
                                       sha256=sha256((REPO/LIBRARY).read_bytes()).hexdigest()),
                          repeats=REPEATS, warmups=WARMUPS, groups=[])
            for total, shapes in GROUPS:
                report['groups'].append(dict(
                    MiB=total, cases=[measure(runtime, n, k) for n, k in shapes]))
            require(host_state(PARAMS) == driver, 'driver state changed')
            return report
        finally:
            runtime.close()


def summarize(report):
    rows = []
    for group in report['groups']:
        for case in group['cases']:
            samples = [s['run_ns'] for s in case['samples']]
            require(len(samples) == report['repeats'] and min(samples) > 0,
                    'incomplete samples')
            rows.append(dict(MiB=group['MiB'], n=case['n'], k=case['k'],
                             tiles=case['tiles'], chunks=case['chunks'],
                             max_tile_MiB=case['max_tile_MiB'],
                             run_us=median(samples)/1000,
                             min_us=min(samples)/1000, max_us=max(samples)/1000,
                             us_per_MiB=median(samples)/1000/case['MiB']))
    return rows


def validate(report):
    require(report.get('schema') == SCHEMA and report.get('device') == 'apple,t8103',
            'unexpected archive metadata')
    require(report['driver']['profile_submit'] == 'enabled' and
            report['driver']['poll_sleep_us'] == 1, 'unexpected driver state')
    require(len(report['library']['sha256']) == 64 and
            report['library']['path'] == str(LIBRARY), 'unexpected library')
    require(report['repeats'] == REPEATS and report['warmups'] == WARMUPS,
            'unexpected capture parameters')
    require([(g['MiB'], [[c['n'], c['k']] for c in g['cases']])
             for g in report['groups']] ==
            [(total, [list(shape) for shape in shapes])
             for total, shapes in GROUPS], 'unexpected shapes')
    for group in report['groups']:
        for case in group['cases']:
            require(case['MiB'] == 2*case['n']*case['k']/2**20 and
                    case['tiles'] == len(case['tile_widths']) and
                    case['tiles'] >= 1 and case['chunks'] >= 1 and
                    0 < case['max_tile_MiB'] <= case['MiB'] and
                    len(case['output_sha256']) == 64 and
                    len(case['samples']) == REPEATS, 'invalid case')
            for sample in case['samples']:
                require(sample['run_ns'] > 0 and sample['blocking_ns'] > 0 and
                        0 <= sample['wait_ns'] <= sample['blocking_ns'],
                        'invalid sample')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    if args.capture:
        if args.report.exists():
            parser.error('choose a new output file')
        with args.report.open('x') as stream:
            json.dump(capture(), stream, indent=2)
            stream.write('\n')
    for row in summarize(json.loads(args.report.read_text())):
        print(json.dumps(row))


if __name__ == '__main__':
    main()
