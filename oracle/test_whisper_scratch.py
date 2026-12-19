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
    for field in ('scratch', 'output', 'affine'):
        data[field][0] ^= 1
        with pytest.raises(ValueError):
            verify(data)
        data[field][0] ^= 1
