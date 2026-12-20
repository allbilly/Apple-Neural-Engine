"""Verify the padded FP16 weight-tile cap on base M1.

The cap is 64 MiB of padded bytes, so the widest tile depends on K: 8192
columns at K = 4096 but 10912 at K = 3072.  This runs the verified capped
runtime, records the actual tile plans and timings, and checks every output.
It needs no TM telemetry and no root.
"""
import argparse
import fcntl
import json
from hashlib import sha256
from pathlib import Path
import platform
from statistics import median

import numpy as np

from silicon.cliff_compare import Runtime, host_state
from silicon.weight_split import vectors


SCHEMA = 'freeane-m1-cap-geometry-v1'
LIBRARY = Path('build/cliff-capped.so')
PARAMS = Path('/sys/module/ane/parameters')
SHAPES = ((8704, 4096), (11264, 3072), (12288, 3072))
REPEATS = 8
WARMUPS = 2
CAP_BYTES = 64 * 2**20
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
            runtime.run(plan, len(x), x, y)
            require(np.array_equal(y.view('I'), expected.view('I')), 'warmup mismatch')
        samples = []
        for _ in range(REPEATS):
            y.fill(np.nan)
            call = runtime.run(plan, len(x), x, y)
            require(call['submissions'] == info['tile_count'] and
                    np.array_equal(y.view('I'), expected.view('I')), 'output mismatch')
            samples.append(dict(run_ns=call['run_ns'],
                                blocking_ns=sum(p['blocking_ns'] for p in call['profile']),
                                wait_ns=sum(p['wait_ns'] for p in call['profile'])))
        return dict(n=n, k=k, MiB=2*n*k/2**20, plan=info,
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
        runtime = Runtime('capped', REPO/LIBRARY, PARAMS)
        runtime.open()
        try:
            report = dict(schema=SCHEMA, kernel=platform.release(),
                          device='apple,t8103', driver=driver,
                          library=dict(path=str(LIBRARY),
                                       sha256=sha256((REPO/LIBRARY).read_bytes()).hexdigest()),
                          repeats=REPEATS, warmups=WARMUPS,
                          cases=[measure(runtime, n, k) for n, k in SHAPES])
            require(host_state(PARAMS) == driver, 'driver state changed')
            return report
        finally:
            runtime.close()


def summarize(report):
    rows = []
    for case in report['cases']:
        samples = [sample['run_ns'] for sample in case['samples']]
        require(len(samples) == report['repeats'] and min(samples) > 0,
                'incomplete samples')
        rows.append(dict(MiB=case['MiB'], n=case['n'], k=case['k'],
                         widths=[tile['n'] for tile in case['plan']['tiles']],
                         max_tile_MiB=max(tile['padded_weight_bytes']
                                          for tile in case['plan']['tiles'])/2**20,
                         run_us=median(samples)/1000))
    return rows


def validate(report):
    require(report.get('schema') == SCHEMA and report.get('device') == 'apple,t8103',
            'unexpected archive metadata')
    require(report['driver']['profile_submit'] == 'enabled' and
            report['driver']['poll_sleep_us'] == 1, 'unexpected driver state')
    require(len(report['library']['sha256']) == 64 and
            report['library']['path'] == str(LIBRARY), 'unexpected library')
    require(report['repeats'] == REPEATS and report['warmups'] == WARMUPS and
            [(case['n'], case['k']) for case in report['cases']] == list(SHAPES),
            'unexpected capture parameters')
    for case in report['cases']:
        plan = case['plan']
        require(case['MiB'] == 2*case['n']*case['k']/2**20 and
                plan['n'] == case['n'] and plan['k'] == case['k'] and
                plan['tile_count'] == len(plan['tiles']) and
                sum(tile['n'] for tile in plan['tiles']) == case['n'] and
                max(tile['padded_weight_bytes'] for tile in plan['tiles']) <= CAP_BYTES and
                len(case['samples']) == REPEATS and
                len(case['output_sha256']) == 64, 'invalid case')
        require(all(sample['run_ns'] > 0 and sample['blocking_ns'] > 0
                    for sample in case['samples']), 'invalid sample')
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
    for row in summarize(validate(json.loads(args.report.read_text()))):
        print(json.dumps(row))


if __name__ == '__main__':
    main()
