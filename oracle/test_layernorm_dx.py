from pathlib import Path

import numpy as np
import pytest

from silicon.layernorm_dx import design, verify
from silicon.layernorm_capture import verify as verify_forward


def test_center_witnesses():
    with np.load(Path(__file__).parents[1]/'silicon/m1_layernorm_witness.npz') as data:
        r = verify_forward(data, matched='witness')
        x = data['x'].astype('d').reshape(32, 768)
        assert np.all(x.mean(1) == 0)
        assert np.array_equal(x.var(1), np.repeat([1, 64], 16))
        assert np.all((x == 0).sum(1) == 12)
        assert r['witnesses'] == 384 and r['witness_bits'] == [0]
        assert r['errors'] == dict(transfer=0, uniform=6048, exact=24192,
                                   positive=18496, negative=18496)
        assert r['changed'] == [372, 372, 372, 384, 384, 384, 372, 384]*2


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


def test_matched_forward():
    with np.load(Path(__file__).parents[1]/'silicon/m1_layernorm_matched.npz') as archive:
        data = dict(archive)
    result = verify_forward(data, matched=True)
    assert result['words'] == 24576 and not result['transfer_errors']
    assert result['errors'] == dict(backward=0, wide=7680, decimal=13824, square=10752,
                                    argument=12288, staged=13824)
    assert len(np.unique(data['predicted'], axis=0)) == 6
    rows = [14, 15, 30, 31]
    assert np.all(np.abs(data['outputs'].reshape(2, 32, 768)[:, rows]).view('<u2') == 0x3bff)
    assert np.all(np.abs(data['predicted'][1:, rows]) == 1)
    data['outputs'][1].flat[0] = -0.
    with pytest.raises(ValueError, match='dual fill'):
        verify_forward(data, matched=True)


def test_equal_variance():
    root = Path(__file__).parents[1]/'silicon'
    with np.load(root/'m1_layernorm_variance.npz') as data:
        report = verify(data, equal=True)
        x = data['x'].astype('d').reshape(4, 8, 768)
        assert np.all(x.mean(2) == 0)
        assert np.all(x.var(2) == np.array([2**-26, 2**-22, 1, 64])[:, None])
        assert np.array_equal(np.sort(x[:, 2:5]), np.sort(x[:, 5:8]))
        assert len(np.unique(data['predicted'], axis=0)) == 5
    assert report['errors'] == dict(invariant=1536, wide=18432, square=19200,
                                    serial32=19200, serial192=17664)
    bits = np.array(report['scale_bits'])
    assert np.flatnonzero(bits != bits[:, :1]).tolist() == [20, 28]
    assert np.all(bits[2:, 4] == bits[2:, 7]-1)
    with np.load(root/'m1_layernorm_relocated.npz') as data:
        moved = verify(data, move=True)
        assert moved['errors'] == dict(placement=0, row=3072)
        assert np.array_equal(moved['scale_bits'], np.roll(bits, 3, axis=1))


def test_equal_forward():
    with np.load(Path(__file__).parents[1]/'silicon/m1_layernorm_equal_forward.npz') as data:
        report = verify_forward(data, matched='variance')
        assert len(np.unique(data['predicted'], axis=0)) == 6
        assert report['transfer_errors'] == []
        assert report['errors'] == dict(backward=0, invariant=768, wide=16704, square=17472,
                                        serial32=16704, serial192=15744)
        assert report['aligned_differences'] == [[0, 0, 0]]*2+[[0, 0, 384]]*2
        x = data['x'].reshape(32, 768)
        y = data['outputs'][0].reshape(32, 768)
        for row in (20, 28):
            # Independently match by signed input value instead of quartet index.
            i, j = np.argsort(x[row]), np.argsort(x[row+3])
            assert np.array_equal(x[row, i], x[row+3, j])
            delta = abs(y[row+3, j]).view('<u2').astype(int)-abs(y[row, i]).view('<u2')
            assert np.bincount(delta).tolist() == [384, 384]
