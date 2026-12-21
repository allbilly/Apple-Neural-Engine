"""Matched timing around the 64 MiB boundary. No counters, driver changes or sudo.

Phase 1: L/B/H are prefixes of one W fixture with identical inputs and reference
outputs. Phase 2 compares the capped and uncapped runtimes at the same shape,
weights and inputs. Reports host call medians only; this cannot attribute cause.
"""
import ctypes as c
import fcntl
from hashlib import sha256
from pathlib import Path
from statistics import median
import time

import numpy as np

from silicon.t6_controls import fixtures

LIBRARIES = {'capped': Path('build/cliff-capped.so'),
             'uncapped': Path('build/cliff-matched-uncapped.so')}
LIB_SHA256 = {'capped': '183bb2b01c599014b535e3e12625ebc28ebe8374695065ce3c1179f3adcb2ef9'}
WIDTHS = {'L': 8064, 'B': 8192, 'H': 8320, 'X': 8704, 'W': 9216}
REPEATS, WARMUPS = 21, 2
POINTER, INT, LONG = c.c_void_p, c.c_int, c.c_longlong


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def load(path):
    lib = c.CDLL(str(path))
    for name, result, args in [
            ('open', POINTER, []), ('close', None, [POINTER]),
            ('prepare', POINTER, [POINTER, INT, INT, POINTER]),
            ('plan_info', INT, [POINTER, c.POINTER(LONG), INT]),
            ('submissions', c.c_uint64, [POINTER]),
            ('run', INT, [POINTER, INT, POINTER, POINTER]),
            ('weight_free', None, [POINTER])]:
        fn = getattr(lib, 'freeane_' + name)
        fn.restype, fn.argtypes = result, args
    return lib


def tiles(lib, plan):
    info = (LONG*(4+9*512))()
    length = lib.freeane_plan_info(plan, info, len(info))
    require(length >= 4 and (length-4) % 9 == 0, 'plan info')
    return [list(info[4+9*i:4+9*(i+1)]) for i in range((length-4)//9)]


def time_calls(entries, inputs, outputs):
    """entries: label -> (lib, device, plan). Run every call; return medians."""
    samples = {label: [] for label in entries}
    order = list(entries)
    for iteration in range(-WARMUPS, REPEATS):
        for label in (order if iteration % 2 == 0 else order[::-1]):
            lib, device, plan = entries[label]
            out = outputs[label]
            out.fill(np.nan)
            before = lib.freeane_submissions(device)
            start = time.perf_counter_ns()
            ok = lib.freeane_run(plan, 32, inputs.ctypes.data, out.ctypes.data)
            elapsed = time.perf_counter_ns() - start
            submitted = lib.freeane_submissions(device) - before
            require(ok == 1, f'{label}: run failed')
            require(np.array_equal(out.view('I'), outputs[label + ':expected'].view('I')),
                    f'{label}: output mismatch')
            if iteration >= 0:
                samples[label].append((elapsed, submitted))
    return {label: dict(submissions=samples[label][0][1],
                        median_ms=median(v[0] for v in samples[label])/1e6,
                        min_ms=min(v[0] for v in samples[label])/1e6,
                        max_ms=max(v[0] for v in samples[label])/1e6)
            for label in samples}


def show(label, row, mib):
    print(f"{label} {mib:.0f} MiB subs={row['submissions']} median={row['median_ms']:.3f} ms "
          f"({row['median_ms']*1e6/mib:.0f} ns/MiB) range={row['min_ms']:.3f}-{row['max_ms']:.3f}")


def main():
    require(b'apple,t8103\0' in Path('/proc/device-tree/compatible').read_bytes(),
            'requires base M1')
    for label, path in LIBRARIES.items():
        digest = sha256(path.read_bytes()).hexdigest()
        require(LIB_SHA256.get(label, digest) == digest, f'{label} library changed')
        print(f'{label} library sha256 {digest}')
    libs = {label: load(path) for label, path in LIBRARIES.items()}
    data = {label: (w, x, y) for label, w, x, y in fixtures('discovery') if label == 'W'}
    weights, inputs, reference = data['W']
    data = {key: (weights[:n], inputs, np.ascontiguousarray(reference[:, :n]))
            for key, n in WIDTHS.items()}
    with (Path.home()/'ane.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        devices = {label: lib.freeane_open() for label, lib in libs.items()}
        require(all(devices.values()), 'open failed')
        plans, rows = {}, {}
        try:
            for key, n in WIDTHS.items():
                weights, x, expected = data[key]
                entries, outputs = {}, {}
                for label, lib in libs.items():
                    plan = lib.freeane_prepare(devices[label], n, 4096, weights.ctypes.data)
                    require(plan, f'{key}/{label}: prepare failed')
                    plans[key, label] = plan
                    widths = [tile[2] for tile in tiles(lib, plan)]
                    require(widths == ([n] if key in 'LB' or label == 'uncapped'
                                       else [8192, n - 8192]),
                            f'{key}/{label}: unexpected tiles {widths}')
                    entries[f'{key}/{label}'] = (lib, devices[label], plan)
                    outputs[f'{key}/{label}'] = np.empty_like(expected)
                    outputs[f'{key}/{label}:expected'] = expected
                for label, row in time_calls(entries, x, outputs).items():
                    rows[label] = row
                    show(label, row, n/128)
            for key in WIDTHS:
                capped, uncapped = rows[f'{key}/capped'], rows[f'{key}/uncapped']
                print(f'{WIDTHS[key]} width: uncapped/capped median = '
                      f'{uncapped["median_ms"]/capped["median_ms"]:.3f}')
        finally:
            for (_, label), plan in plans.items():
                libs[label].freeane_weight_free(plan)
            for label, device in devices.items():
                libs[label].freeane_close(device)


if __name__ == '__main__':
    main()
