from pathlib import Path

import numpy as np
import pytest

from silicon.layernorm_capture import verify
from silicon.layernorm_sparse import folded


@pytest.mark.parametrize('kind,archive', [('stride', 'sparse'), ('folded', 'folded')])
def test_sparse_replay(kind, archive):
    path = Path(__file__).resolve().parents[1]/'silicon'/f'm1_layernorm_{archive}.npz'
    with np.load(path) as z:
        data = dict(z)
    result = verify(data, sparse=kind)
    x = data['x'].reshape(32, 768)
    assert np.all(np.count_nonzero(x, axis=1) == 3)
    assert np.all(abs(x.astype('d').sum(1)) == 1/64)
    signs = np.array(result['signs'])
    assert np.array_equal(signs*0x8068, result['blank_bits'])
    if kind == 'stride':
        assert result['scores']['contiguous_8'] == max(result['scores'].values()) == 27
        assert np.flatnonzero(signs != data['predictions'][3]).tolist() == [0, 25, 26, 27, 31]
        assert np.array_equal(np.sign(folded(x)['fold_tree']), signs)
    else:
        assert signs.tolist() == ([0]*6+[1, 1])*4
        assert result['scores'] == dict(fold_tree=18, fold_block=8, tree_first=8, separate=8)
    bits = data['outputs'].view('<u2')
    bits[0, 0, 0, 0, 0] ^= 1
    with pytest.raises(ValueError, match='dual-fill'):
        verify(data, sparse=kind)
