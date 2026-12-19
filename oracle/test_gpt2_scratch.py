from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from silicon.gpt2_scratch import classify, verify
from silicon.sum32 import checked, precision, predict


ROOT = Path(__file__).resolve().parents[1]/'silicon'


def test_scratch_capture():
    path = ROOT/'m1_gpt2_scratch.npz'
    assert sha256(path.read_bytes()).hexdigest() == (
        '0c58417724fb0ab376c720e7973c1f35613744028fb440a37d8b744fd2062684')
    with np.load(path) as data:
        reports = dict(verify(data))
        assert np.unique(data['3072_finite_x']).size == 63488
        assert data['3072_finite_85_5'][2504:2506].tolist() == [0x7957, 0xf957]
    assert sum(r['untouched'] for r in reports.values()) == 368640
    assert sum(r['stable'] for r in reports.values()) == 0
    assert sum(r['exact_outputs'] for r in reports.values()) == 11520


def test_scratch_classification():
    a = np.array([0x5555, 0x5555, 0xaaaa, 0], '<u2')
    b = np.array([0xaaaa, 0x5555, 0xaaaa, 0], '<u2')
    assert classify(a, b).tolist() == [False, True, True, True]
    b[-1] = 1
    with pytest.raises(ValueError, match='fill-dependent'):
        classify(a, b)


def test_partial_merge():
    path = ROOT/'m1_sum32_merge.npz'
    assert sha256(path.read_bytes()).hexdigest() == (
        '7097ed66937ad3c664eba00f57a6ee4b67a538bc3c1bd15ded06dd4d8109d30e')
    count = 0
    with np.load(path) as data:
        for _, x, y in checked(data, precision):
            assert np.array_equal(predict(x).view('<u2'), y)
            count += len(y)
    assert count == 5376
    x = np.zeros((32, 3), '<f2')
    x[::8] = np.array([[-16384, 2**-10, 0, 16384],
                       [-16384, 0, 2**-10, 16384],
                       [-16384, 2**-10, 16384, 0]]).T
    assert predict(x).tolist() == [2**-9, 2**-10, 2**-10]
