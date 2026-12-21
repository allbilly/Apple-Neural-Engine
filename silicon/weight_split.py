"""Compare a single prepared M1 projection with two equal output tiles."""
import argparse
from contextlib import ExitStack
import csv
import ctypes as c
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from silicon.schedule import estimate, fit_latency


SHAPES = [(n, k) for k, widths in ((4096, (7680, 8192, 8704, 9216)),
                                  (3072, (10240, 11264, 12288))) for n in widths]
REPEATS = 32


def coefficients():
    with Path(__file__).with_name('m1_latency.csv').open() as stream:
        return fit_latency([dict(m=int(r['m']), n=int(r['n']), k=int(r['k']),
                                 held_out=int(r['held_out']), median_us=float(r['median_us']))
                            for r in csv.DictReader(stream)])


def vectors(n, k, *, rows=32, seed=None):
    # Equal absolute row sums keep both tiles on the same scaling path.
    rng = np.random.default_rng(n*k + k if seed is None else seed)
    w = rng.integers(0, 2, size=(n, k), dtype=np.int8)
    w = (2*w-1).astype('<f2')
    x = np.zeros((rows, k), '<f4')
    expected = np.empty((rows, n), '<f4')
    for row in range(rows):
        cols = rng.choice(k, 31, replace=False)
        x[row, cols] = 1
        expected[row] = w[:, cols].sum(axis=1, dtype='<f4')
    return w, x, expected


def measure(lib, device, n, k):
    w, x, expected = vectors(n, k)
    times = {'whole': [], 'split': []}
    with ExitStack() as stack:
        calls = {}
        for mode, count in [('whole', 1), ('split', 2)]:
            calls[mode] = []
            for tile in np.split(w, count):
                plan = lib.freeane_prepare(device, *tile.shape, tile.ctypes.data)
                if not plan:
                    raise RuntimeError('prepare failed')
                stack.callback(lib.freeane_weight_free, plan)
                y = np.empty((32, len(tile)), '<f4')
                calls[mode].append(((plan, 32, x.ctypes.data, y.ctypes.data), y))
        for iteration in range(-4, REPEATS):
            for mode in (('whole', 'split') if iteration % 2 == 0 else ('split', 'whole')):
                parts = calls[mode]
                for _, y in parts:
                    y.fill(np.nan)
                before = lib.freeane_submissions(device)
                start = time.perf_counter_ns()
                for args, _ in parts:
                    if lib.freeane_run(*args) != 1:
                        raise RuntimeError('projection failed')
                elapsed = time.perf_counter_ns() - start
                if lib.freeane_submissions(device) - before != len(parts):
                    raise RuntimeError('unexpected submission count')
                for (_, y), reference in zip(parts, np.split(expected, len(parts), axis=1)):
                    if not np.array_equal(y.view('I'), reference.view('I')):
                        raise RuntimeError(f'wrong output: {mode} {n} {k}')
                if iteration >= 0:
                    times[mode].append(elapsed)
    return dict(n=n, k=k, output_sha256=sha256(expected).hexdigest(), ns=times)


def capture(library):
    if b'apple,t8103\0' not in Path('/proc/device-tree/compatible').read_bytes():
        raise RuntimeError('requires base M1')
    lib = c.CDLL(str(library.resolve()))
    ptr = c.c_void_p
    lib.freeane_open.restype = lib.freeane_prepare.restype = ptr
    lib.freeane_prepare.argtypes = [ptr, c.c_int, c.c_int, ptr]
    lib.freeane_run.argtypes = [ptr, c.c_int, ptr, ptr]
    lib.freeane_submissions.argtypes = [ptr]
    lib.freeane_submissions.restype = c.c_uint64
    lib.freeane_close.argtypes = lib.freeane_weight_free.argtypes = [ptr]
    lib.freeane_close.restype = lib.freeane_weight_free.restype = None
    with (Path.home()/'ane.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        device = lib.freeane_open()
        if not device:
            raise RuntimeError('device unavailable')
        try:
            return dict(library_sha256=sha256(library.read_bytes()).hexdigest(),
                        module=Path('/sys/module/ane/notes/.note.gnu.build-id').read_bytes()[16:].hex(),
                        cases=[measure(lib, device, n, k) for n, k in SHAPES])
        finally:
            lib.freeane_close(device)


def summarize(report):
    coef = coefficients()
    for row in report['cases']:
        n, k = row['n'], row['k']
        values = {}
        for mode, count in [('whole', 1), ('split', 2)]:
            samples = row['ns'][mode]
            if len(samples) != REPEATS or min(samples) <= 0:
                raise ValueError('incomplete timing samples')
            values[mode] = np.median(samples)/1000
            values[mode+'_fit'] = count*estimate(32, n//count, k, coef)
        yield dict(n=n, k=k, MiB=2*n*k/2**20, **values,
                   ratio=values['whole']/values['split'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--capture', type=Path, metavar='HW_LIBRARY')
    parser.add_argument('--reverse', action='store_true', help='capture shapes in reverse order')
    args = parser.parse_args()
    if args.reverse:
        if not args.capture:
            parser.error('--reverse requires --capture')
        SHAPES.reverse()
    if args.capture:
        if args.report.exists():
            parser.error('choose a new output file')
        report = capture(args.capture)
        with args.report.open('x') as stream:
            json.dump(report, stream, indent=2)
            stream.write('\n')
    for row in summarize(json.loads(args.report.read_text())):
        print(' '.join(f'{key}={value:.2f}' for key, value in row.items()))
