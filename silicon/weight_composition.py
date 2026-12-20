"""Measure split composition and buffer reuse on base M1.

E5 asks whether a fixed total weight size costs the same when it is one call or
several prepared tiles, and whether below-cap tiles add linearly.  E4 asks
whether alternating two prepared buffers is slower than reusing one.  Both use
the verified uncapped runtime, host timing and bit-exact output checks; no TM
telemetry is involved, so this runs without root.

The split configurations run separate prepared calls instead of a capped
build.  Their dispatch overhead is part of the measured total and is reported
per tile, so they are not identical to the capped runtime.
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


SCHEMA = 'freeane-m1-weight-composition-v1'
LIBRARY = Path('build/cliff-matched-uncapped.so')
PARAMS = Path('/sys/module/ane/parameters')
SHAPE = (9216, 4096)
REPEATS = 8
WARMUPS = 2
CONFIGS = (
    ('whole', (9216,)),
    ('64+8', (8192, 1024)),
    ('36+36', (4608, 4608)),
    ('4x18', (2304, 2304, 2304, 2304)),
)
REUSE_SHAPE = (4096, 4096)
REUSE_CALLS = 16
REUSE_ROUNDS = 8
REPO = Path(__file__).resolve().parent.parent


def run_sequence(runtime, plans, x, outputs):
    """Time one call per prepared tile and verify every output."""
    for y in outputs:
        y.fill(np.nan)
    calls = []
    start = time.perf_counter_ns()
    for plan, y in zip(plans, outputs):
        calls.append(runtime.run(plan, len(x), x, y))
    wall_ns = time.perf_counter_ns() - start
    return calls, wall_ns


def measure_config(runtime, weights, x, expected, widths):
    plans, outputs = [], []
    try:
        col = 0
        for width in widths:
            plan = runtime.prepare(width, weights.shape[1],
                                   np.ascontiguousarray(weights[col:col+width]))
            plans.append(plan)
            outputs.append(np.empty((x.shape[0], width), '<f4'))
            col += width
        require(col == len(weights), 'tile coverage')
        for _ in range(WARMUPS):
            calls, _ = run_sequence(runtime, plans, x, outputs)
            verify(weights, x, expected, outputs, widths, calls)
        samples = []
        for _ in range(REPEATS):
            calls, wall_ns = run_sequence(runtime, plans, x, outputs)
            verify(weights, x, expected, outputs, widths, calls)
            samples.append(dict(
                wall_ns=wall_ns,
                run_ns=sum(call['run_ns'] for call in calls),
                blocking_ns=sum(p['blocking_ns'] for call in calls
                                for p in call['profile']),
                submissions=sum(call['submissions'] for call in calls),
                tiles=[call['run_ns'] for call in calls]))
        return dict(widths=list(widths), samples=samples)
    finally:
        for plan in plans:
            runtime.free_plan(plan)


def verify(weights, x, expected, outputs, widths, calls):
    col = 0
    for y, width, call in zip(outputs, widths, calls):
        reference = expected[:, col:col+width]
        require(np.array_equal(y.view('I'), reference.view('I')),
                f'output mismatch at column {col}')
        require(call['submissions'] == 1, 'unexpected submission count')
        col += width
    require(col == weights.shape[0], 'tile coverage')


def measure_reuse(runtime, n, k):
    weights, x, expected = vectors(n, k)
    plans, outputs = [], []
    try:
        for _ in range(2):
            plans.append(runtime.prepare(n, k, weights))
            outputs.append(np.empty_like(expected))
        single, alternating = [], []
        for round_index in range(REUSE_ROUNDS):
            for mode in (('single', 'alternating') if round_index % 2 == 0
                         else ('alternating', 'single')):
                samples = single if mode == 'single' else alternating
                for index in range(REUSE_CALLS):
                    plan = plans[0] if mode == 'single' else plans[index % 2]
                    y = outputs[index % 2]
                    y.fill(np.nan)
                    call = runtime.run(plan, len(x), x, y)
                    require(np.array_equal(y.view('I'), expected.view('I')),
                            'reuse output mismatch')
                    samples.append(call['run_ns'])
        return dict(n=n, k=k, calls=REUSE_CALLS, rounds=REUSE_ROUNDS,
                    weight_sha256=sha256(weights.tobytes()).hexdigest(),
                    single_ns=single, alternating_ns=alternating)
    finally:
        for plan in plans:
            runtime.free_plan(plan)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def capture():
    require(b'apple,t8103\0' in Path('/proc/device-tree/compatible').read_bytes(),
            'requires base M1')
    params = PARAMS
    with (Path.home()/'ane.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        driver = host_state(params)
        runtime = Runtime('uncapped', REPO/LIBRARY, params)
        runtime.open()
        report = dict(schema=SCHEMA, kernel=platform.release(),
                      device='apple,t8103', driver=driver,
                      library=dict(path=str(LIBRARY),
                                   sha256=sha256((REPO/LIBRARY).read_bytes()).hexdigest()),
                      shape=list(SHAPE), repeats=REPEATS, warmups=WARMUPS,
                      configs=[], reuse=None)
        try:
            weights, x, expected = vectors(*SHAPE)
            for name, widths in CONFIGS:
                report['configs'].append(dict(
                    name=name,
                    **measure_config(runtime, weights, x, expected, widths)))
            del weights
            report['reuse'] = measure_reuse(runtime, *REUSE_SHAPE)
            require(host_state(params) == driver, 'driver state changed')
        finally:
            runtime.close()
    return report


def summarize(report):
    rows = []
    whole = None
    for config in report['configs']:
        run_us = median(s['run_ns'] for s in config['samples'])/1000
        wall_us = median(s['wall_ns'] for s in config['samples'])/1000
        tiles_us = [median(s['tiles'][i] for s in config['samples'])/1000
                    for i in range(len(config['widths']))]
        if config['name'] == 'whole':
            whole = run_us
        rows.append(dict(name=config['name'], tiles=len(config['widths']),
                         run_us=run_us, wall_us=wall_us,
                         per_tile_us=tiles_us))
    for row in rows:
        row['whole_ratio'] = row['run_us']/whole
    reuse = report['reuse']
    single = median(reuse['single_ns'])/1000
    alternating = median(reuse['alternating_ns'])/1000
    return dict(configs=rows,
                reuse=dict(single_us=single, alternating_us=alternating,
                           alternating_over_single=alternating/single))


def validate(report):
    require(report.get('schema') == SCHEMA and report.get('device') == 'apple,t8103',
            'unexpected archive metadata')
    require(report['driver']['profile_submit'] == 'enabled' and
            report['driver']['poll_sleep_us'] == 1, 'unexpected driver state')
    require(len(report['library']['sha256']) == 64 and
            report['library']['path'] == str(LIBRARY), 'unexpected library')
    require(report['shape'] == list(SHAPE) and report['repeats'] == REPEATS and
            report['warmups'] == WARMUPS, 'unexpected capture parameters')
    require([(c['name'], tuple(c['widths'])) for c in report['configs']] ==
            list(CONFIGS), 'unexpected configurations')
    for config in report['configs']:
        require(len(config['samples']) == REPEATS, 'incomplete samples')
        for sample in config['samples']:
            require(sample['submissions'] == len(config['widths']) and
                    len(sample['tiles']) == len(config['widths']) and
                    sample['run_ns'] == sum(sample['tiles']) and
                    sample['wall_ns'] >= sample['run_ns'] > 0 and
                    all(tile > 0 for tile in sample['tiles']), 'invalid sample')
    reuse = report['reuse']
    require((reuse['n'], reuse['k']) == REUSE_SHAPE and
            reuse['calls'] == REUSE_CALLS and reuse['rounds'] == REUSE_ROUNDS and
            len(reuse['single_ns']) == len(reuse['alternating_ns']) ==
            REUSE_CALLS * REUSE_ROUNDS and
            all(ns > 0 for ns in reuse['single_ns'] + reuse['alternating_ns']),
            'invalid reuse capture')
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
    print(json.dumps(summarize(json.loads(args.report.read_text())), indent=2))


if __name__ == '__main__':
    main()
