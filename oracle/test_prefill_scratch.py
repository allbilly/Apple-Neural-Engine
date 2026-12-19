from pathlib import Path

import numpy as np
import pytest

from silicon.prefill_scratch import verify


def test_prefill_layouts():
    with np.load(Path(__file__).resolve().parents[1]/'silicon/m1_prefill_scratch.npz') as z:
        data = dict(z)
    assert verify(data) == (49152, 0)
    for index, error in [(0, 'query layout'), (24576, 'value layout')]:
        for fill in (85, 170):
            data[f'b3_{fill}'][index] ^= 1
        with pytest.raises(ValueError, match=error):
            verify(data)
        for fill in (85, 170):
            data[f'b3_{fill}'][index] ^= 1
