from hashlib import sha256
import json
from statistics import median
import numpy as np

from silicon.bench_sum import CASE
from silicon.h13_reduction import ROOT


def test_sum_comparison():
    report = json.loads((ROOT/'m1_sum_comparison.json').read_text())
    with np.load(ROOT/'m1_reduce_batch_b.npz') as z:
        x = z[CASE+'__x']
        assert report['case'] == CASE and sha256(x).hexdigest() == report['input_sha256']
        assert report['driver'] == json.loads(str(z['metadata']))['module_build_id']
        expected = x.view('<f2').astype('d').sum(-1).ravel().tolist()
        assert report['cpu'] == report['projection'] == report['fp64'] == expected
        assert report['native'] == z[CASE+'__'+CASE].view('<f2').ravel().tolist()
        assert report['native'] != expected
    for key, samples in report['ns'].items():
        skip = report['warmup'][key]
        assert min(samples) > 0 and len(samples) == 5*skip
        assert median(samples[skip:]) == report['median_ns'][key]
