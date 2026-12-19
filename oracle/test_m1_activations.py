"""Regression for the two captured base-M1 activation command streams."""
from pathlib import Path
import numpy as np


def test_m1_activations():
    root = Path(__file__).resolve().parents[1]/'silicon'
    with np.load(root/'m1_activations.npz') as m1:
        np.testing.assert_array_equal(m1['x'], np.arange(65536, dtype='H'))
        for op in ('sigmoid', 'relu'):
            with np.load(root/'vectors'/f'act_{op}.npz') as m2:
                np.testing.assert_array_equal(m1[op], m2['standalone'])
