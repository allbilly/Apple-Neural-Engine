"""Host-timed input-density experiment at fixed weights (E3 analogue).

A 72 MiB uncapped projection is measured with a fully dense 32-row input and
with a single active row.  If the engine skips zero rows the single-row call
is much cheaper; if cost follows weight transfer both are equal.  Uses the
verified uncapped runtime, bit-exact output checks and no TM telemetry, so it
runs without root.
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


SCHEMA = 'freeane-m1-input-density-v1'
LIBRARY = Path('build/cliff-matched-uncapped.so')
PARAMS = Path('/sys/module/ane/parameters')
SHAPE = (9216, 4096)
MODES = ('dense', 'single-row')
REPEATS = 16
WARMUPS = 1
BLOCKS = 4
REPO = Path(__file__).resolve().parent.parent


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def inputs(weights, mode):
    rows, k = 32, weights.shape[1]
    if mode == 'dense':
        x = np.ones((rows, k), '<f4')
    elif mode == 'single-row':
        x = np.zeros((rows, k), '<f4')
        x[0] = 1
    else:
        raise ValueError(f'unknown mode {mode!r}')
    total = weights.sum(axis=1, dtype='<f4')
    expected = np.zeros((rows, weights.shape[0]), '<f4')
    if mode == 'dense':
        expected[:] = total
    else:
        expected[0] = total
    return x, expected


def capture():
    require(b'apple,t8103\0' in Path('/proc/device-tree/compatible').read_bytes(),
            'requires base M1')
    with (Path.home()/'ane.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        driver = host_state(PARAMS)
        runtime = Runtime('uncapped', REPO/LIBRARY, PARAMS)
        runtime.open()
        try:
            weights, _, _ = vectors(*SHAPE)
            plan = runtime.prepare(*SHAPE, weights)
            try:
                info = runtime.plan_info(plan, *SHAPE)
                require(info['tile_count'] == 1, 'expected one tile')
                vectors_by_mode = {mode: inputs(weights, mode) for mode in MODES}
                y = np.empty((32, SHAPE[0]), '<f4')
                samples = {mode: [] for mode in MODES}
                for block in range(BLOCKS):
                    order = MODES[block % len(MODES):] + MODES[:block % len(MODES)]
                    for mode in order:
                        x, expected = vectors_by_mode[mode]
                        for _ in range(WARMUPS):
                            y.fill(np.nan)
                            runtime.run(plan, len(x), x, y)
                            require(np.array_equal(y.view('I'), expected.view('I')),
                                    'warmup mismatch')
                        for _ in range(REPEATS):
                            y.fill(np.nan)
                            call = runtime.run(plan, len(x), x, y)
                            require(call['submissions'] == 1 and
                                    np.array_equal(y.view('I'), expected.view('I')),
                                    'output mismatch')
                            samples[mode].append(dict(
                                run_ns=call['run_ns'],
                                blocking_ns=call['profile'][0]['blocking_ns'],
                                wait_ns=call['profile'][0]['wait_ns'],
                                block=block))
                report = dict(
                    schema=SCHEMA, kernel=platform.release(), device='apple,t8103',
                    driver=driver, shape=list(SHAPE),
                    library=dict(path=str(LIBRARY),
                                 sha256=sha256((REPO/LIBRARY).read_bytes()).hexdigest()),
                    plan=info, modes=list(MODES), repeats=REPEATS,
                    warmups=WARMUPS, blocks=BLOCKS, samples=samples)
                require(host_state(PARAMS) == driver, 'driver state changed')
                return report
            finally:
                runtime.free_plan(plan)
        finally:
            runtime.close()


def summarize(report):
    medians = {mode: median(sample['run_ns'] for sample in samples)/1000
               for mode, samples in report['samples'].items()}
    return dict(median_us=medians,
                dense_over_single_row=medians['dense']/medians['single-row'])


def validate(report):
    require(report.get('schema') == SCHEMA and report.get('device') == 'apple,t8103',
            'unexpected archive metadata')
    require(report['driver']['profile_submit'] == 'enabled' and
            report['driver']['poll_sleep_us'] == 1, 'unexpected driver state')
    require(report['shape'] == list(SHAPE) and
            report['modes'] == list(MODES) and
            report['repeats'] == REPEATS and report['warmups'] == WARMUPS and
            report['blocks'] == BLOCKS and report['plan']['tile_count'] == 1,
            'unexpected capture parameters')
    require(len(report['library']['sha256']) == 64 and
            report['library']['path'] == str(LIBRARY), 'unexpected library')
    for mode, samples in report['samples'].items():
        require(mode in MODES and len(samples) == REPEATS * BLOCKS, 'incomplete samples')
        require(all(sample['run_ns'] > 0 and sample['blocking_ns'] > 0
                    for sample in samples), 'invalid sample')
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
    print(json.dumps(summarize(validate(json.loads(args.report.read_text()))), indent=2))


if __name__ == '__main__':
    main()
