"""Compare matched capped and historical uncapped FreeANE M1 projections.

The probe libraries built by ``profile_runtime.py --inspect`` expose prepared
tile metadata, host submission timestamps and the driver's per-submission
``profile_last`` stages. This script verifies exact outputs and records actual
tile plans and submission counts so logical weight sizes above 64 MiB are not
mistaken for single-buffer runs. It does not infer DMA, compute or stall
activity from these host-visible measurements.
"""
import argparse
import ctypes as c
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import median
import time

import numpy as np

from silicon.driver_timing import parse_profile, status
from silicon.weight_split import vectors


SCHEMA = 'freeane-m1-tm-cliff-v1'
SHAPES = ((8192, 4096), (8704, 4096), (9216, 4096))
REPEATS = 32
WARMUPS = 4
CAPPED_LIMIT = 64 * 2**20
MODULE = Path('/sys/module/ane')
TILE_FIELDS = ('col', 'inner', 'n', 'k', 'pitch_n', 'pitch_k', 'split',
               'padded_weight_bytes', 'weight_buffer_bytes')
OBSERVER = c.CFUNCTYPE(None, c.c_longlong)
POINTER, INT, LONG = c.c_void_p, c.c_int, c.c_longlong


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


class Runtime:
    def __init__(self, label, library, params):
        self.label = label
        self.library = Path(library).resolve()
        self.params = params
        self.lib = c.CDLL(str(self.library))
        self.lib.freeane_open.restype = POINTER
        self.lib.freeane_prepare.argtypes = [POINTER, INT, INT, POINTER]
        self.lib.freeane_prepare.restype = POINTER
        self.lib.freeane_run.argtypes = [POINTER, INT, POINTER, POINTER]
        self.lib.freeane_run.restype = INT
        self.lib.freeane_submissions.argtypes = [POINTER]
        self.lib.freeane_submissions.restype = c.c_uint64
        self.lib.freeane_plan_info.argtypes = [POINTER, c.POINTER(LONG), INT]
        self.lib.freeane_plan_info.restype = INT
        self.lib.phase_us.argtypes = [INT]
        self.lib.phase_us.restype = c.c_double
        self.lib.observe_submit.argtypes = [OBSERVER]
        self.lib.observe_submit.restype = None
        self.lib.freeane_weight_free.argtypes = [POINTER]
        self.lib.freeane_weight_free.restype = None
        self.lib.freeane_close.argtypes = [POINTER]
        self.lib.freeane_close.restype = None
        self.device = None
        self.callback = None
        self.pending = []
        self.errors = []
        self.plans = []

    def open(self):
        self.device = self.lib.freeane_open()
        require(self.device, f'{self.label}: FreeANE open failed')

        @OBSERVER
        def observe(blocking_ns):
            try:
                line = (self.params/'profile_last').read_text()
                record = parse_profile(line, tasks=4, host_ns=blocking_ns)
                record['blocking_ns'] = blocking_ns
                self.pending.append(record)
            except Exception as exc:
                self.errors.append(exc)

        self.callback = observe
        self.lib.observe_submit(observe)

    def prepare(self, n, k, weights):
        plan = self.lib.freeane_prepare(self.device, n, k, weights.ctypes.data)
        require(plan, f'{self.label}: prepare failed for {(n, k)}')
        self.plans.append(plan)
        return plan

    def free_plan(self, plan):
        self.lib.freeane_weight_free(plan)
        self.plans.remove(plan)

    def plan_info(self, plan, n, k):
        buffer = (LONG * (4 + 9 * 512))()
        length = self.lib.freeane_plan_info(plan, buffer, len(buffer))
        require(length >= 4 and length <= len(buffer) and (length-4) % 9 == 0,
                f'{self.label}: invalid plan_info length {length}')
        dim_n, dim_k, count, chunks = map(int, buffer[:4])
        require((dim_n, dim_k) == (n, k) and count > 0 and chunks > 0 and
                length == 4 + 9*count, f'{self.label}: invalid plan identity')
        tiles = []
        for i in range(count):
            values = list(map(int, buffer[4+9*i:4+9*(i+1)]))
            tile = dict(zip(TILE_FIELDS, values))
            require(0 <= tile['col'] < n and 0 <= tile['inner'] < k and
                    1 <= tile['n'] <= n-tile['col'] and
                    1 <= tile['k'] <= k-tile['inner'] and
                    tile['pitch_n'] >= tile['n'] and tile['pitch_k'] >= tile['k'] and
                    tile['pitch_n'] % 32 == tile['pitch_k'] % 32 == 0 and
                    tile['split'] in (0, 1) and
                    tile['padded_weight_bytes'] == tile['pitch_n']*tile['pitch_k']*2 and
                    tile['weight_buffer_bytes'] == tile['padded_weight_bytes'],
                    f'{self.label}: invalid tile metadata {tile}')
            tiles.append(tile)
        return dict(n=n, k=k, tile_count=count, chunks=chunks, tiles=tiles)

    def run(self, plan, m, x, y):
        self.pending.clear()
        self.errors.clear()
        before = self.lib.freeane_submissions(self.device)
        start = time.perf_counter_ns()
        ok = self.lib.freeane_run(plan, m, x.ctypes.data, y.ctypes.data)
        elapsed = time.perf_counter_ns() - start
        submitted = self.lib.freeane_submissions(self.device) - before
        if self.errors:
            raise self.errors[0]
        require(ok == 1, f'{self.label}: projection failed')
        require(len(self.pending) == submitted and submitted > 0,
                f'{self.label}: submission and snapshot counts differ')
        accounted = sum(record['blocking_ns'] for record in self.pending)
        phase_ns = self.lib.phase_us(1) * 1000
        require(abs(accounted - phase_ns) <= 1,
                f'{self.label}: host submission times differ from phase counter')
        return dict(run_ns=elapsed, submissions=submitted,
                    profile=[dict(record) for record in self.pending])

    def close(self):
        for plan in list(self.plans):
            self.lib.freeane_weight_free(plan)
        self.plans.clear()
        if self.callback is not None:
            self.lib.observe_submit(OBSERVER())
            self.callback = None
        if self.device is not None:
            self.lib.freeane_close(self.device)
            self.device = None

    def describe(self):
        return dict(library_sha256=sha256(self.library.read_bytes()).hexdigest())


def host_state(params):
    require(b'apple,t8103\0' in Path('/proc/device-tree/compatible').read_bytes(),
            'requires base M1 apple,t8103')
    mode = status(params)
    require(mode == 'enabled', f'ANE profile_submit {mode}; needs profile_submit=1')
    poll = int((params/'poll_sleep_us').read_text())
    require(0 <= poll <= 1000, 'invalid poll_sleep_us')
    note = MODULE/'notes/.note.gnu.build-id'
    return dict(
        module_build_id=note.read_bytes()[16:].hex() if note.exists() else None,
        profile_submit=mode,
        poll_sleep_us=poll,
        profile_events_parameter=(params/'profile_events').exists(),
        ane_stats_attribute=Path('/sys/class/accel/accel0/device/ane_stats').exists(),
    )


def measure_case(runtimes, n, k, repeats=REPEATS, warmups=WARMUPS):
    weights, x, expected = vectors(n, k)
    case = dict(
        n=n, k=k, m=len(x), logical_weight_bytes=2*n*k,
        logical_weight_MiB=2*n*k/2**20,
        output_sha256=sha256(expected.tobytes()).hexdigest(),
        plans={}, calls={},
    )
    plans, outputs = {}, {}
    try:
        for label in ('capped', 'uncapped'):
            runtime = runtimes[label]
            plan = runtime.prepare(n, k, weights)
            plans[label] = plan
            case['plans'][label] = runtime.plan_info(plan, n, k)
            outputs[label] = np.empty_like(expected)
        # The driver owns its prepared copies; release the host fixture first.
        del weights
        for label in ('capped', 'uncapped'):
            case['calls'][label] = []
        for iteration in range(-warmups, repeats):
            order = ('capped', 'uncapped') if iteration % 2 == 0 else ('uncapped', 'capped')
            for position, label in enumerate(order):
                runtime = runtimes[label]
                output = outputs[label]
                output.fill(np.nan)
                sample = runtime.run(plans[label], len(x), x, output)
                require(np.array_equal(output.view('I'), expected.view('I')),
                        f'{label}: output mismatch for {(n, k)}')
                if iteration >= 0:
                    sample.update(iteration=iteration, position=position)
                    case['calls'][label].append(sample)
    finally:
        for label, plan in plans.items():
            runtimes[label].free_plan(plan)
    return case


def capture(capped, uncapped):
    params = MODULE/'parameters'
    with (Path.home()/'ane.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        driver_before = host_state(params)
        runtimes = {
            'capped': Runtime('capped', capped, params),
            'uncapped': Runtime('uncapped', uncapped, params),
        }
        report = dict(
            schema=SCHEMA,
            kernel=platform.release(),
            device='apple,t8103',
            driver=driver_before,
            repeats=REPEATS,
            warmups=WARMUPS,
            shapes=[list(shape) for shape in SHAPES],
            runtimes={label: runtime.describe() for label, runtime in runtimes.items()},
            cases=[],
        )
        try:
            for runtime in runtimes.values():
                runtime.open()
            for n, k in SHAPES:
                report['cases'].append(measure_case(runtimes, n, k))
            require(host_state(params) == driver_before,
                    'driver state changed during capture')
        finally:
            for runtime in runtimes.values():
                runtime.close()
    return report


def summarize(report):
    for case in report['cases']:
        row = dict(n=case['n'], k=case['k'], MiB=case['logical_weight_MiB'],
                   output_sha256=case['output_sha256'])
        for label in ('capped', 'uncapped'):
            calls = case['calls'][label]
            plans = case['plans'][label]
            profiles = [p for call in calls for p in call['profile']]
            tiles = plans['tiles']
            width = max(len(call['profile']) for call in calls)
            row[label] = dict(
                tiles=plans['tile_count'],
                tile_widths=[t['n'] for t in tiles],
                max_tile_MiB=max(t['padded_weight_bytes'] for t in tiles)/2**20,
                calls=len(calls),
                submissions=len(profiles),
                submissions_per_call=sorted({call['submissions'] for call in calls}),
                median_us=median(call['run_ns'] for call in calls)/1000,
                blocking_sum_median_us=median(
                    sum(p['blocking_ns'] for p in call['profile']) for call in calls)/1000,
                wait_sum_median_us=median(
                    sum(p['wait_ns'] for p in call['profile']) for call in calls)/1000,
                cleanup_sum_median_us=median(
                    sum(p['cleanup_ns'] for p in call['profile']) for call in calls)/1000,
                per_tile_blocking_median_us=[
                    median(call['profile'][i]['blocking_ns'] for call in calls)/1000
                    for i in range(width)],
                per_tile_wait_median_us=[
                    median(call['profile'][i]['wait_ns'] for call in calls)/1000
                    for i in range(width)],
            )
        row['capped_over_uncapped'] = row['capped']['median_us']/row['uncapped']['median_us']
        yield row


def validate(report):
    require(report['schema'] == SCHEMA and report['device'] == 'apple,t8103' and
            report['repeats'] == REPEATS and report['warmups'] == WARMUPS and
            report['driver']['profile_submit'] == 'enabled' and
            report['driver']['poll_sleep_us'] == 1, 'unexpected capture metadata')
    require(list(report['runtimes']) == ['capped', 'uncapped'] and
            all(len(rt['library_sha256']) == 64 for rt in report['runtimes'].values()) and
            len({rt['library_sha256'] for rt in report['runtimes'].values()}) == 2,
            'missing or identical runtime hashes')
    require([(c['n'], c['k']) for c in report['cases']] == list(SHAPES), 'shape order')
    for case in report['cases']:
        n, k = case['n'], case['k']
        require(case['logical_weight_bytes'] == 2*n*k and
                len(case['output_sha256']) == 64, 'case identity')
        for label in ('capped', 'uncapped'):
            plan = case['plans'][label]
            tiles = plan['tiles']
            require(plan['n'] == n and plan['k'] == k and
                    plan['tile_count'] == len(tiles) and plan['chunks'] == 1 and
                    0 < len(tiles) <= 2, 'unexpected plan')
            require(all(t['split'] == 0 for t in tiles), 'unexpected split schedule')
            require(all(t['col'] >= 0 and t['n'] > 0 and t['k'] == k and
                        t['inner'] == 0 and t['pitch_n'] >= t['n'] and
                        t['pitch_n'] % 32 == 0 and t['pitch_k'] >= k and
                        t['pitch_k'] % 32 == 0 and
                        t['padded_weight_bytes'] == t['pitch_n']*t['pitch_k']*2 and
                        t['weight_buffer_bytes'] == t['padded_weight_bytes']
                        for t in tiles), 'tile metadata')
            require(sum(t['n'] for t in tiles) == n and
                    [t['col'] for t in tiles] == [0, tiles[0]['n']][:len(tiles)],
                    'tile coverage')
            calls = case['calls'][label]
            require(len(calls) == REPEATS and
                    [c['iteration'] for c in calls] == list(range(REPEATS)) and
                    [c['position'] for c in calls] ==
                    ([0, 1]*16 if label == 'capped' else [1, 0]*16),
                    'incomplete samples')
            expected_submissions = len(tiles)
            for call in calls:
                require(call['submissions'] == expected_submissions == len(call['profile']),
                        'submission count')
                require(call['run_ns'] >= sum(p['blocking_ns'] for p in call['profile']),
                        'host interval inconsistent with blocking times')
                for p in call['profile']:
                    require(p['tasks'] == 4 and p['result'] == 0 and
                            p['irq0'] + p['irq1'] > 0 and p['blocking_ns'] > 0 and
                            all(p[key] >= 0 for key in (
                                'enqueue_ns', 'push_ns', 'wait_ns', 'irq_ns', 'release_ns')),
                            'invalid driver snapshot')
        capped = case['plans']['capped']
        uncapped = case['plans']['uncapped']
        require(uncapped['tile_count'] == 1 and
                max(t['padded_weight_bytes'] for t in uncapped['tiles']) == 2*n*k,
                'uncapped plan was tiled')
        require(max(t['padded_weight_bytes'] for t in capped['tiles']) <= CAPPED_LIMIT,
                'capped tile exceeds limit')
        if n > 8192:
            require(capped['tile_count'] == 2 and
                    [t['n'] for t in capped['tiles']] == [8192, n-8192] and
                    [t['padded_weight_bytes'] for t in capped['tiles']] ==
                    [CAPPED_LIMIT, 8192*(n-8192)], 'unexpected capped tiles')
        else:
            require(capped['tile_count'] == 1, 'unexpected capped single tile')
        expected_capped = [(n, k)] if n <= 8192 else [(8192, k), (n-8192, k)]
        require([(t['n'], t['k']) for t in capped['tiles']] == expected_capped,
                'unexpected capped tile list')
        require([(t['n'], t['k']) for t in uncapped['tiles']] == [(n, k)],
                'unexpected uncapped tile list')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--capture', nargs=2, type=Path, metavar=('CAPPED', 'UNCAPPED'))
    args = parser.parse_args()
    if args.capture:
        if args.report.exists():
            parser.error('choose a new output file')
        report = capture(*args.capture)
        with args.report.open('x') as stream:
            json.dump(report, stream, indent=2)
            stream.write('\n')
    for row in summarize(validate(json.loads(args.report.read_text()))):
        print(json.dumps(row, sort_keys=True))


if __name__ == '__main__':
    main()
