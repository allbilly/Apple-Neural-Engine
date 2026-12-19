from pathlib import Path

import numpy as np
import pytest

from silicon.layernorm_capture import verify


def test_nonzero_layernorm_capture():
    path = Path(__file__).resolve().parents[1]/'silicon/m1_layernorm_nonzero.npz'
    with np.load(path) as archive:
        data = dict(archive)
    result = verify(data)
    assert result['words'] == 24576
    assert result['measured'] == [31, 34, 34, 33, 34, 32, 32, 34]*2 + [33, 34, 33, 34, 33, 33, 32, 33]*2
    assert result['exact'] == []
    assert result['matches'] == dict(wide=6, four192=8, stride4=12, adjacent=12,
                                     pair1=14, pair8=8, pair48=8, final_descriptor=6,
                                     final_lower=8, final_upper=14, prefix1=10, prefix2=14,
                                     prefix3=6, prefix4=8, input=14, pairs=12, triples=16,
                                     six_and_two=14)
    fit = result['reconstruction']
    assert fit['gain_bits'] == [9428]*16 + [9454]*16
    assert fit['direct_mismatches'] == fit['extended_mismatches'] == 0
    assert fit['remaining_words'] == 22432
    data['outputs'].view('<u2')[0, 0, 0, 0, -1] ^= 1
    with pytest.raises(ValueError, match='dual-fill'):
        verify(data)
    data['outputs'].view('<u2')[1, 0, 0, 0, -1] ^= 1
    with pytest.raises(ValueError, match='hardware output'):
        verify(data)
    data['bootstrap'] = 'invalid'
    with pytest.raises(ValueError, match='provenance'):
        verify(data)
