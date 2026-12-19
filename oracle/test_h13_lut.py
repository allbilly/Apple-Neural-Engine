from pathlib import Path

import numpy as np

from silicon import h13_lut


def test_h13_sigmoid_all_65536():
    with np.load(Path(__file__).resolve().parents[1] / 'silicon/m1_activations.npz') as act:
        x = act['x']
        actual = act['sigmoid']
    pred = h13_lut.h13_sigmoid(x)
    assert pred.dtype == '<u2' and pred.shape == (65536,)
    assert int(np.count_nonzero(pred != actual)) == 0
    # Explicit boundary & exceptional checks
    assert int(pred[0x0000]) == 0x3800  # +0 -> 0.5
    assert int(pred[0x8000]) == 0x3800  # -0 -> 0.5
    assert int(pred[0x7c00]) == 0x3c00  # +inf -> 1.0
    assert int(pred[0xfc00]) == 0x0000  # -inf -> 0.0
    assert int(pred[0x7e01]) == 0x3c00  # +qNaN -> 1.0
    assert int(pred[0xfe01]) == 0x0000  # -qNaN -> 0.0
    assert int(pred[0xc800]) == 0x0d80  # -8.0 uses left linear tail
    assert int(pred[0xc781]) == 0x1083  # unclamped 11-bit delta witness


def test_h13_gpt2_gelu_all_98304():
    with np.load(Path(__file__).resolve().parents[1] / 'silicon/m1_gpt2_epilogues.npz') as epi:
        x = epi['gelu_32_3072_forward_x0']
        actual = epi['gelu_32_3072_forward'][0]
    pred = h13_lut.gpt2_gelu(x)
    assert pred.dtype == '<u2' and pred.shape == actual.shape
    assert int(np.count_nonzero(pred != actual)) == 0


def test_h13_lut_verify_all():
    rep = h13_lut.verify_all()
    assert rep == dict(
        sigmoid_words=65536,
        sigmoid_errors=0,
        gpt2_gelu_words=98304,
        gpt2_gelu_errors=0,
    )
