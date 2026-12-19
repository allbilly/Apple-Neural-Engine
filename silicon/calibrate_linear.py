"""Fit a host-visible latency model for prepared single-batch linear calls."""
import ctypes as c
import json
import sys
import time
from pathlib import Path

import numpy as np

lib = c.CDLL(str(Path(sys.argv[1]).resolve()))
P, I = c.c_void_p, c.c_int
lib.freeane_open.restype = P
lib.freeane_prepare.argtypes = [P, I, I, P]
lib.freeane_prepare.restype = P
lib.freeane_run.argtypes = [P, I, P, P]
lib.freeane_weight_free.argtypes = [P]
lib.freeane_close.argtypes = [P]
d = lib.freeane_open()
if not d:
    raise RuntimeError('device unavailable')
samples, features = [], []
try:
    for n, k in [(192, 192), (768, 768), (1536, 768), (768, 1536),
                 (2048, 1024), (4096, 768), (768, 4096), (2048, 2048)]:
        N, K = max(768, n), max(768, k)
        w = np.full((n, k), 2**-10, 'e')
        # Keep the scaled dot below saturation for power-of-two K.
        w[:, 3::4] *= -1
        p = lib.freeane_prepare(d, n, k, w.ctypes.data)
        if not p:
            raise RuntimeError((n, k))
        try:
            for m in (1, 16, 32):
                x, y = np.ones((m, k), 'f'), np.empty((m, n), 'f')
                times = []
                for _ in range(24):
                    start = time.perf_counter_ns()
                    ok = lib.freeane_run(p, m, x.ctypes.data, y.ctypes.data)
                    times.append((time.perf_counter_ns()-start)/1000)
                    assert ok and (y == k/2048).all(), (m, n, k)
                samples.append(dict(m=m, n=n, k=k, median_us=float(np.median(times[4:]))))
                # One submitted batch always uses 32 physical rows. Weight
                # bytes and MAC count are collinear, so fit one coefficient.
                features.append([1, 2*K*N/1e6, 64*(K+N)/1e6, m*k/1e6, m*n/1e6])
        finally:
            lib.freeane_weight_free(p)
finally:
    lib.freeane_close(d)
observed = np.array([s['median_us'] for s in samples])
matrix = np.array(features)
# Enumerate active sets for a non-negative least-squares fit (five variables).
fits = []
for mask in range(1, 1 << matrix.shape[1]):
    active = [i for i in range(matrix.shape[1]) if mask & (1 << i)]
    coef = np.zeros(matrix.shape[1])
    coef[active] = np.linalg.lstsq(matrix[:, active], observed, rcond=None)[0]
    if np.all(coef >= 0):
        fits.append(coef)
fit = min(fits, key=lambda c: np.linalg.norm(matrix @ c - observed))
error = np.abs(matrix @ fit - observed)/observed
print(json.dumps(dict(samples=samples, coefficients_us=dict(zip(
    ['submit', 'weight_MB', 'batch_io_MB', 'input_Melements', 'output_Melements'], fit.tolist())),
    median_relative_fit_error=float(np.median(error)), max_relative_fit_error=float(max(error))), indent=2))
