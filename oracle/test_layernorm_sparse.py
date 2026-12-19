from pathlib import Path
from itertools import permutations

import numpy as np
import pytest

from silicon.layernorm_capture import verify
from silicon.layernorm_sparse import folded
from silicon.whisper_center import half, scale


@pytest.mark.parametrize('kind', ['multiple', 'multiple_bias'])
def test_multiple_residuals(kind):
    path = Path(__file__).resolve().parents[1]/'silicon'/f'm1_layernorm_{kind}.npz'
    with np.load(path) as data:
        report = verify(data, sparse=kind)
        x = data['x'].reshape(32, 768)
        assert np.all(np.count_nonzero(x.reshape(32, 4, 24, 8), axis=(1, 3)) == 1)
        assert np.all((x == 64).sum(1) == 1) and np.all((x == -64).sum(1) == 1)
        assert np.all(data['bias'].view('<u2') == 0)
        assert np.all(data['predictions'].shape[1:] == np.array([32, 768]))
    errors = report['mismatches']
    assert min(e['words'] for e in errors.values()) > 0
    if kind == 'multiple':
        assert errors['wide']['numeric'] == 0
        assert errors['wide']['blank'] == errors['wide']['words'] == 2976
        assert errors['forward_20']['numeric'] == 6960
        assert errors['reverse_20']['numeric'] == 7682
    else:
        assert errors['wide']['numeric'] == 1488
        assert errors['forward_20']['numeric'] == errors['reverse_20']['numeric'] == 16984
        assert errors['forward_24']['blank'] == 0
        assert errors['forward_24']['words'] == errors['forward_24']['residual'] == 264
        assert np.array(report['blank_bits'])[2::8].tolist() == [0, 0x8001, 0, 0x8001]


@pytest.mark.parametrize('kind', ['distinct', 'precision'])
def test_three_occupied_octets(kind):
    path = Path(__file__).resolve().parents[1]/'silicon'/f'm1_layernorm_{kind}.npz'
    with np.load(path) as data:
        result = verify(data, sparse=kind)
        x = data['x'].reshape(32, 768)
        channels = data['channels']
        assert np.all(channels//192 == [1, 2, 3])
        assert np.all(channels % 8 == [7, 0, 0])
        octets = channels % 192 // 8
        assert np.all(np.diff(np.sort(octets, axis=1).astype(int), axis=1) > 0)
        operands = x[np.arange(32)[:, None], channels]
        assert np.all(operands[:, :2] == [64, -64])
    assert result['mismatches']['wide']['words'] == 0
    if kind == 'distinct':
        for group in octets[:30].reshape(5, 6, 3):
            assert set(map(tuple, group)) == set(permutations(group[0]))
        assert result['scores'] == dict(wide=32, forward=12, reverse=10, adjacent=10,
                                        butterfly=10, lanes2=10, lanes3=23, lanes4=20,
                                        lanes6=27, lanes8=28, lanes12=28)
        assert result['blank_bits'] == [0x8068]*32
    else:
        assert np.all(operands[:, 2].reshape(4, 8) == np.exp2(np.arange(-6, -14, -1)))
        assert result['blank_bits'] == [0x8000+n for n in [104, 52, 26, 13, 6, 3, 2, 1]]*4
        for direction, row in [('forward', 15), ('reverse', 31)]:
            errors = result['mismatches']
            assert all(errors[f'{direction}_{b}']['words'] for b in range(12, 19))
            assert errors[f'{direction}_19'] == dict(words=765, rows=[row])
            assert errors[f'{direction}_20']['words'] == 0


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
