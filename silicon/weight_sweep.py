"""Fine host-timed weight sweep around the 64 MiB knee (E1 analogue).

The TM sweep needs the privileged telemetry module.  This host-timed version
uses the verified uncapped runtime and bit-exact output checks, and reports the
cost per MiB of each consecutive segment so a slope change is visible without
telemetry.
"""
import argparse
import fcntl
import json
from hashlib import sha256
from pathlib import Path
import platform
from statistics import median

from silicon.cliff_compare import Runtime, host_state
from silicon.weight_factorization import (
    LIBRARY, PARAMS, REPEATS, REPO, WARMUPS, measure, require)


SCHEMA = 'freeane-m1-weight-sweep-v1'
SHAPES = ((7680, 4096), (7936, 4096), (8064, 4096), (8192, 4096),
          (8320, 4096), (8448, 4096), (8704, 4096))
BLOCKS = 4


def capture():
    require(b'apple,t8103\0' in Path('/proc/device-tree/compatible').read_bytes(),
            'requires base M1')
    with (Path.home()/'ane.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        driver = host_state(PARAMS)
        runtime = Runtime('uncapped', REPO/LIBRARY, PARAMS)
        runtime.open()
        try:
            cases = []
            for block in range(BLOCKS):
                order = SHAPES[block:] + SHAPES[:block]
                for n, k in order:
                    case = measure(runtime, n, k)
                    case['block'] = block
                    cases.append(case)
            report = dict(schema=SCHEMA, kernel=platform.release(),
                          device='apple,t8103', driver=driver,
                          library=dict(path=str(LIBRARY),
                                       sha256=sha256((REPO/LIBRARY).read_bytes()).hexdigest()),
                          repeats=REPEATS, warmups=WARMUPS, blocks=BLOCKS,
                          cases=cases)
            require(host_state(PARAMS) == driver, 'driver state changed')
            return report
        finally:
            runtime.close()


def summarize(report):
    grouped = {}
    for case in report['cases']:
        grouped.setdefault((case['n'], case['k']), []).extend(
            sample['run_ns'] for sample in case['samples'])
    rows = []
    for (n, k), samples in grouped.items():
        require(len(samples) == report['repeats'] * report['blocks'] and
                min(samples) > 0, 'incomplete samples')
        rows.append(dict(MiB=2*n*k/2**20, n=n, k=k,
                         run_us=median(samples)/1000,
                         min_us=min(samples)/1000,
                         max_us=max(samples)/1000))
    rows.sort(key=lambda row: row['MiB'])
    for previous, current in zip(rows, rows[1:]):
        delta_mib = current['MiB'] - previous['MiB']
        current['segment_us_per_MiB'] = (
            current['run_us'] - previous['run_us']) / delta_mib
    return rows


def validate(report):
    require(report.get('schema') == SCHEMA and report.get('device') == 'apple,t8103',
            'unexpected archive metadata')
    require(report['driver']['profile_submit'] == 'enabled' and
            report['driver']['poll_sleep_us'] == 1, 'unexpected driver state')
    require(len(report['library']['sha256']) == 64 and
            report['library']['path'] == str(LIBRARY), 'unexpected library')
    require(report['repeats'] == REPEATS and report['warmups'] == WARMUPS and
            report['blocks'] == BLOCKS and
            sorted((c['block'], c['n'], c['k']) for c in report['cases']) ==
            sorted((block, n, k) for block in range(BLOCKS) for n, k in SHAPES),
            'unexpected capture parameters')
    for case in report['cases']:
        require(case['MiB'] == 2*case['n']*case['k']/2**20 and
                case['tiles'] == 1 and len(case['samples']) == REPEATS and
                len(case['output_sha256']) == 64, 'invalid case')
        require(all(s['run_ns'] > 0 and s['blocking_ns'] > 0
                    for s in case['samples']), 'invalid sample')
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
