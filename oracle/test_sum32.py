from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from silicon.sum32 import cancellation, checked, extremes, predict, predict_raw, special


def test_raw_hardware():
    root = Path(__file__).resolve().parents[1]/'silicon'
    plan = sha256()
    for corpus, digest, count in [
        (special, '4189b66038be24e10b4f90b459d0f78bb984cd8de231265a4088f661b9116f43', 6144),
        (cancellation, '06cb4ed281537319cf7e133cba686a8ddc3cb62797a20098f449e214433ca996', 3840),
    ]:
        path = root/f'm1_sum32_{corpus.__name__}.npz'
        assert sha256(path.read_bytes()).hexdigest() == digest
        with np.load(path) as data:
            for _, x, y in checked(data, corpus):
                p = predict_raw(x.view('<u2'))
                assert np.array_equal(p, y)
                count -= len(y)
                if corpus is cancellation:
                    plan.update(x.tobytes()+p.tobytes())
                    assert np.array_equal(y[64:], np.tile([0x5000]*32+[0xd000]*32, (len(y)-64)//64))
                elif len(y) == 3072:
                    assert np.all(y[64:768].reshape(32, 22) == [0]*3+[0x7c00, 0xfc00]*2+[0]*15)
                    assert np.all(y[768:1791] == 0x7c00)
                    assert np.all(y[1791:2814] == 0xfbff)
        assert count == 0
    assert plan.hexdigest() == '0d315b3281ff38d901fff63a8d6d437c6922c1155f5f7f7124e6e05338fa775e'


def test_sum32_hardware():
    path = Path(__file__).resolve().parents[1]/'silicon/m1_sum32.npz'
    assert sha256(path.read_bytes()).hexdigest() == (
        '2e09a35471bd65aeb684235ab5b39ab7d375721019a61276a95105c961825bc8')
    count = 0
    with np.load(path) as data:
        for _, x, y in checked(data):
            assert np.array_equal(predict(x).view('<u2'), y)
            count += len(y)
    assert count == 34560


def test_sum32_rounding_and_groups():
    x = np.ones((32, 32), '<f2')
    np.fill_diagonal(x, 4096)
    assert predict(x).tolist() == [4128, 4128, 4132, 4128, 4128, 4132, 4128, 4128]*4
    assert np.array_equal(predict(-x), -predict(x))
    x.fill(0)
    x[[0, 8, 16]] = [[4096], [1], [-4096]]
    assert (predict(x) == 1).all()
    with pytest.raises(ValueError):
        predict(x.T[:31])
    x.fill(65504)
    assert np.isposinf(predict(x)).all()
    x.fill(np.inf)
    with pytest.raises(ValueError):
        predict(x)


def test_sum32_overflow_recovery():
    path = Path(__file__).resolve().parents[1]/'silicon/m1_sum32_extremes.npz'
    assert sha256(path.read_bytes()).hexdigest() == (
        '0c50f7fdaf66576f2301cff0f201efe46bd9b18ad1a839d2989364dd6b2d5f65')
    count = 0
    with np.load(path) as data:
        for _, x, y in checked(data, extremes):
            assert np.array_equal(predict(x).view('<u2'), y)
            # 65504 + 15, +16, +17, each with and without a -65504 tail.
            assert y[68:74].tolist() == [0x7bff, 0, 0x7c00, 0x5000, 0x7c00, 0x5000]
            assert y[70+215:72+215].tolist() == [0xfc00, 0xd000]
            # Same three operands in three independent groups preserve 16.
            assert y[135] == 0x4c00
            count += len(y)
    assert count == 3840
