"""Fit warm M1 calls, reserving entire N,K pairs for validation."""
import ctypes as c
import json
import sys
import time
from pathlib import Path

import numpy as np
from schedule import estimate, fit_latency, meets_targets


def percentiles(values):
    return dict(zip(('p50', 'p95', 'p99'), np.percentile(values, [50, 95, 99]).tolist()))


held_out = {(736, 768), (768, 800), (1024, 1024), (1536, 1536), (3072, 768)}
extra = {(512, 1024), (1280, 768), (768, 1280), (2048, 1536), (1536, 2048)}

lib = c.CDLL(str(Path(sys.argv[1]).resolve()))
P, I = c.c_void_p, c.c_int
lib.freeane_open.restype = P
lib.freeane_prepare.argtypes = [P, I, I, P]
lib.freeane_prepare.restype = P
lib.freeane_run.argtypes = [P, I, P, P]
lib.freeane_weight_free.argtypes = [P]
lib.freeane_close.argtypes = [P]
profile = hasattr(lib, 'phase_us')
if profile:
    lib.phase_us.restype = c.c_double
    lib.phase_us.argtypes = [I]
d = lib.freeane_open()
if not d:
    raise RuntimeError('device unavailable')
samples = []
try:
    for n, k in [(192, 192), (768, 768), (1536, 768), (768, 1536),
                 (2048, 1024), (4096, 768), (768, 4096), (2048, 2048),
                 (800, 768), (768, 736), (992, 1024), (1056, 1024),
                 (1024, 992), (1024, 1056)] + sorted(held_out) + sorted(extra):
        w = np.full((n, k), 2**-10, 'e')
        # Keep the scaled dot below saturation for power-of-two K.
        w[:, 3::4] *= -1
        for m in (1, 16, 31, 32, 33):
            for pattern in ('ones', 'signed'):
                x, y = np.ones((m, k), 'f'), np.empty((m, n), 'f')
                if pattern == 'signed':
                    x[:, 1::2] = -1
                expected = float(x[0] @ w[0].astype('f'))
                phases = {key: [] for key in ('prepare', 'cold', 'warm')}
                if profile:
                    phases.update(pack=[], submit_to_completion=[], convert=[])
                for _ in range(10):
                    start = time.perf_counter_ns()
                    p = lib.freeane_prepare(d, n, k, w.ctypes.data)
                    phases['prepare'].append((time.perf_counter_ns()-start)/1000)
                    if not p:
                        raise RuntimeError((n, k))
                    try:
                        for call in range(11):
                            start = time.perf_counter_ns()
                            ok = lib.freeane_run(p, m, x.ctypes.data, y.ctypes.data)
                            elapsed = (time.perf_counter_ns()-start)/1000
                            if not ok or not (y == expected).all():
                                raise RuntimeError((m, n, k, pattern))
                            phases['warm' if call else 'cold'].append(elapsed)
                            if profile and call:
                                for i, key in enumerate(('pack', 'submit_to_completion', 'convert')):
                                    phases[key].append(lib.phase_us(i))
                    finally:
                        lib.freeane_weight_free(p)
                stats = {key: percentiles(vals) for key, vals in phases.items()}
                samples.append(dict(m=m, n=n, k=k, pattern=pattern, us=stats,
                                    held_out=(n, k) in held_out | extra,
                                    median_us=stats['warm']['p50']))
finally:
    lib.freeane_close(d)
coefficients = fit_latency(samples)
for s in samples:
    s['estimated_us'] = estimate(s['m'], s['n'], s['k'], coefficients)
    s['relative_error'] = abs(s['estimated_us']/s['median_us']-1)
error = [s['relative_error'] for s in samples if not s['held_out']]
validation = [s['relative_error'] for s in samples if s['held_out']]
stats = dict(**percentiles(validation), maximum=max(validation))
print(json.dumps(dict(samples=samples, coefficients_us=coefficients,
    held_out_relative_error=stats,
    meets_targets=meets_targets(stats),
    median_relative_fit_error=float(np.median(error)), max_relative_fit_error=float(max(error))), indent=2))
