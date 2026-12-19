"""Reproduce the M1 warm-call fit without opening the accelerator."""
import csv
from pathlib import Path

import numpy as np

from silicon.schedule import estimate, features, fit_latency, meets_targets


def test_m1_latency():
    path = Path(__file__).resolve().parents[1] / 'silicon/m1_latency.csv'
    with path.open() as f:
        samples = [dict(m=int(r['m']), n=int(r['n']), k=int(r['k']),
                        held_out=bool(int(r['held_out'])), median_us=float(r['median_us']))
                   for r in csv.DictReader(f)]
    train = [s for s in samples if not s['held_out']]
    test = [s for s in samples if s['held_out']]
    assert (len(train), len(test)) == (140, 100)
    assert {(s['n'], s['k']) for s in train}.isdisjoint((s['n'], s['k']) for s in test)
    coefficients = fit_latency(samples)
    assert coefficients == fit_latency(train)
    assert min(coefficients.values()) >= 0
    errors = [abs(estimate(s['m'], s['n'], s['k'], coefficients)/s['median_us'] - 1)
              for s in test]
    stats = dict(zip(('p50', 'p95', 'maximum'), np.percentile(errors, [50, 95, 100]).tolist()))
    print('M1 held-out relative error:', stats)
    assert meets_targets(stats)


def test_readback_and_legacy_fit():
    terms = features(33, 192, 192)
    assert terms['submit'] == 2
    assert terms['readback_Melements'] == 33*768/1e6
    assert terms['output_Melements'] == 33*192/1e6
    legacy = dict(submit=3, weight_MB=0, batch_io_MB=0, input_Melements=0, output_Melements=0)
    assert estimate(33, 192, 192, legacy) == 6
