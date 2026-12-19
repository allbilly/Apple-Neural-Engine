from pathlib import Path

import numpy as np
import pytest

from silicon.layernorm_capture import verify
from silicon.layernorm_sparse import folded
from silicon.whisper_center import half, scale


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


@pytest.mark.parametrize('kind', ['rotated', 'translated'])
def test_sparse_group_exchange(kind):
    path = Path(__file__).resolve().parents[1]/'silicon'/f'm1_layernorm_{kind}.npz'
    with np.load(path) as z:
        data = dict(z)
    result = verify(data, sparse=kind)
    x = data['x'].reshape(32, 768)
    assert np.all(np.count_nonzero(x, axis=1) == 3)
    assert np.all(x[np.arange(32)[:, None], data['channels']] == [64, -64, 1/64])
    residual = data['channels'][:, 2]
    survived = (residual >= 576) & (residual % 8 >= 6)
    assert np.array_equal(survived, result['signs'])
    assert np.array_equal(np.where(survived, 0x8068, 0), result['blank_bits'])
    if kind == 'rotated':
        assert result['scores'] == dict(fixed=28, positive=12, negative=20, xor2=2,
                                        adjacent=22, rotated=26, wide=4)
    else:
        assert result['scores'] == dict(group3=32, first=28, original_groups=30,
                                        all_groups=30, none=26)
    data['outputs'].view('<u2')[:, 0, 0, 0, data['channels'][0, 2]] ^= 1
    with pytest.raises(ValueError, match='unexpected sparse output'):
        verify(data, sparse=kind)


def test_sparse_crossing():
    root = Path(__file__).resolve().parents[1]/'silicon'
    with np.load(root/'m1_layernorm_translated.npz') as base, np.load(root/'m1_layernorm_crossing.npz') as data:
        aligned = verify(base, sparse='translated')
        result = verify(data, sparse='crossing')
        # Post-capture consistency check without fitting the gain to any output.
        x = data['x'].reshape(32, 768).astype('d')
        p, n, r = (data['channels'] % 192 // 8).T
        mean = half(((r != p) & (r != n))[:, None]/(64*768))
        gain = half(1/np.sqrt(x.var(1, keepdims=True)+1e-5))
        predicted = scale(half(x-mean), gain)
        assert np.array_equal(predicted, data['outputs'][0].reshape(32, 768).view('<u2'))
        assert aligned['signs'][16:24] == [0]*6+[1, 1]
        assert len(np.unique(data['predictions'], axis=0)) == 9
        for i, (operand, step) in enumerate([(0, 8), (1, 8), (2, 8), (2, -8)]):
            rows = base['x'].reshape(32, 768)[16:24].copy()
            src = base['channels'][16:24, operand].astype(int)
            dst = src+step
            assert np.array_equal(src//192, dst//192)
            assert np.array_equal(src % 8, dst % 8)
            idx = np.arange(8)
            assert np.all(rows[idx, dst] == 0)
            rows[idx, dst] = rows[idx, src]
            rows[idx, src] = 0
            assert np.array_equal(rows, data['x'].reshape(4, 8, 768)[i])
    assert result['blank_bits'] == [0]*16+[0x8068]*16
    assert result['scores'] == dict(lane=16, isolated=32, isolated_or_tail=28,
                                    positive_or_tail=22, negative_or_tail=22,
                                    later_or_tail=22, earlier_or_tail=22, lost=16, wide=16)
