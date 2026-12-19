from pathlib import Path

import numpy as np
import pytest

from silicon import h13_lut
from silicon import softmax_reciprocal as rcp


def test_dyadic_softmax_transfer():
    with np.load(Path(rcp.__file__).with_name('m1_softmax_reciprocal.npz')) as archive:
        data = dict(archive)
    y = rcp.verify(data)
    assert np.array_equal(data['sums'][:1024].view('<u2'), np.arange(0x3c00, 0x4000))
    assert np.array_equal(y[1024:, 0]+1024, y[:1024:8, 0])
    delta = y[:, 0].astype(int)-data['predicted'][:, 0]
    assert np.bincount(delta+1).tolist() == [19, 1012, 121]
    assert rcp.vectors() == dict(rows=1536, words=49152, exact_reciprocal_word_errors=946,
        table_sha256='0b51c3f31b51f00f59c70c0ac3855050a217965dc492cba05cdee541fc593154')
    data['outputs'][0, 1, 0, 0] ^= 1
    with pytest.raises(ValueError, match='dual fill'):
        rcp.verify(data)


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


def test_h13_exp2_and_gpt2_softmax_partial():
    # Edge values in FP16 encoding
    edges = np.array([
        np.float16(-25.0).view('<u2'),
        np.float16(16.0).view('<u2'),
        np.float16(0.0).view('<u2'),
        np.float16(-15.0).view('<u2'),
        np.float16(-24.0).view('<u2'),
        0x7c00,
        0xfc00,
    ], dtype='<u2')
    out = h13_lut.h13_exp2(edges)
    assert [int(v) for v in out] == [
        0x0000,  # 2^-25 -> 0
        0x7c00,  # 2^16 -> +inf
        0x3c00,  # 2^0 -> 1.0
        0x0200,  # 2^-15 -> subnormal 2^-15
        0x0001,  # 2^-24 -> min subnormal
        0x7c00,  # +inf -> +inf
        0x0000,  # -inf -> 0
    ]

    info = h13_lut.analyze_gpt2_softmax()
    assert info['total_rows'] == 384
    assert info['exact_rows_with_exact_rcp'] == 348
    assert info['exact_words_with_exact_rcp'] == 11172
    assert info['total_words'] == 12288
    assert info['rcp_ulp_offset_rows'] == 36
    assert info['rcp_ulp_offset_unique'] == [1]
