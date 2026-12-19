from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from silicon.sum32 import checked, extremes, predict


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
