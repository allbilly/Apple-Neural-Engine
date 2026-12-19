from pathlib import Path

import numpy as np
import pytest

from silicon.softmax_readout import verify


def test_softmax_gradient_readout():
    with np.load(Path(__file__).parents[1]/'silicon/m1_softmax_readout.npz') as archive:
        data = dict(archive)
    assert verify(data) == dict(rows=384, words=12288, word_errors=0,
                                errors=dict(wide=214, axis2=0, forward=221, reverse=221, balanced=156))
    data['outputs'][1].view('<u2').flat[0] ^= 0x8000
    with pytest.raises(ValueError, match='dual fill'):
        verify(data)
