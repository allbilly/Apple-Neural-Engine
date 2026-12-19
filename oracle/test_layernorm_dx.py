from pathlib import Path

import numpy as np
import pytest

from silicon.layernorm_dx import design, verify


def test_scale_isolation():
    d = design()
    x, g = d['x'].astype('d'), d['grad'].astype('d')
    for v in (x, g, x*g):
        assert np.all(v.reshape(-1, 4).sum(1) == 0)
    assert np.all(x*x == x[..., :1]**2)
    assert len(np.unique(d['predicted'], axis=0)) == 5
    with np.load(Path(__file__).parents[1]/'silicon/m1_layernorm_dx.npz') as f:
        data = dict(f)
    result = verify(data)
    assert result['words'] == 24576
    assert result['errors'] == dict(wide=9216, decimal=16896, square=12288,
                                    argument=13824, staged=15360)
    assert result['scale_bits'][-2:] == [0x3bff, 0x2fff]
    data['outputs'][1].flat[0] = 0
    with pytest.raises(ValueError, match='dual fill'):
        verify(data)
