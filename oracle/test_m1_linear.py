"""Independent scalar checks of the raw base-M1 linear profile."""
from pathlib import Path

import numpy as np

from oracle.m2_mac import LIMIT, NEG_INF, POS_INF, product_units, units_to_fp16


def linear_dot(x, w):
    total = 0
    infinity = None
    for a, b in zip(x, w):
        p = product_units(int(a), int(b))
        if abs(p) >= LIMIT:
            if infinity is not None and infinity != (p < 0):
                return 0
            infinity = p < 0
        elif infinity is None:
            total += p
            if total < -LIMIT or total >= LIMIT:
                infinity = total < 0
    if infinity is not None:
        return NEG_INF if infinity else POS_INF
    return units_to_fp16(total)


def test_raw():
    with np.load(Path(__file__).resolve().parents[1]/'silicon/m1_raw.npz') as data:
        x, w, y = (data[key].view('H') for key in ('x', 'w', 'y'))
        assert y.shape == (16, 192)
        for i, row in enumerate(x):
            for j, weights in enumerate(w):
                assert linear_dot(row, weights) == y[i, j], (i, j)
