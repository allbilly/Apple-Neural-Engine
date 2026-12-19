from pathlib import Path

import numpy as np
import pytest

from silicon.whisper_scratch import verify


def test_whisper_zero_mel():
    with np.load(Path(__file__).resolve().parents[1]/'silicon/m1_whisper_scratch.npz') as z:
        data = dict(z)
    result = verify(data)
    assert (result['stable_words'], result['untouched_words']) == (4006272, 40576)
    assert result['max_abs_mean'] < 0.0005 and result['max_std_error'] < 0.0014
    assert result['direct_mismatches'] == [657*384+152]
    assert data['output'][657*384+152] == 0x83d4
    assert result['extended_mismatches'] == 0 and result['output_words'] == 576000
    assert result['gelu']['words'] == 2304000 and result['exp']['words'] == 454272
    assert result['gelu']['outside_m2_range'] == result['exp']['outside_m2_range'] == 0
    for field in ('scratch', 'output', 'affine'):
        data[field][0] ^= 1
        with pytest.raises(ValueError):
            verify(data)
        data[field][0] ^= 1


def test_whisper_base_held_out():
    with np.load(Path(__file__).resolve().parents[1]/'silicon/m1_whisper_base_scratch.npz') as z:
        result = verify(z)
    assert (result['stable_words'], result['untouched_words']) == (4784256, 24448)
    assert result['output_words'] == 768000
    assert result['extended_indices'] == result['direct_mismatches'] == []
    assert result['max_abs_mean'] < 0.00028 and result['max_std_error'] < 0.00143
    assert result['gelu']['words'] == 3072000 and result['exp']['words'] == 176256
    assert result['gelu']['outside_m2_range'] == result['exp']['outside_m2_range'] == 0
    assert result['unclassified_words'] == 768000
