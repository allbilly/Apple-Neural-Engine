"""Independent scalar checks of the raw base-M1 linear profile."""
from pathlib import Path

import numpy as np

from oracle.m1_linear import linear_dot


def test_raw():
    with np.load(Path(__file__).resolve().parents[1]/'silicon/m1_raw.npz') as data:
        x, w, y = (data[key].view('H') for key in ('x', 'w', 'y'))
        assert y.shape == (16, 192)
        for i, row in enumerate(x):
            for j, weights in enumerate(w):
                assert linear_dot(row, weights) == y[i, j], (i, j)
