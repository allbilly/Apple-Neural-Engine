import numpy as np
import pytest

from silicon.layernorm_design import COUNT, design, readout, report


def test_nonzero_permutation_controls():
    data = design()
    x = data['x']
    assert x.shape == (1, 1, 32, 768) and x.dtype == '<f2'
    for key, value in [('gain', 1), ('bias', 0)]:
        assert data[key].shape == (1, 1, 1, 768) and np.all(data[key] == value)
    groups = x.reshape(2, 2, 8, 768).astype('d')
    assert np.array_equal(groups[:, 0], -groups[:, 1])
    assert np.all(groups[:, 0].mean(-1) == 1.5)
    ordered = np.sort(groups, axis=-1)
    assert np.all(ordered == ordered[:, :, :1])
    assert report(data) == dict(rows=32, hypotheses=18, pairs=153, min_differences=[2]*4,
                                input_sha256='ef6fd12979e2fbbdd897f6d536bd590c82db0f0537a6b630a09c3ae4406bb6e9')


def test_zero_channel_readout():
    data = design()
    x = data['x'].reshape(32, 768).astype('d')
    for channels in data['zero_channels']:
        # Synthetic final outputs, with positive scales varying by row.
        centered = x-x[np.arange(32), channels, None]
        normalized = centered/np.sqrt((centered**2).mean(1, keepdims=True)+1e-5)
        pair = np.repeat(normalized.astype('<f2')[None, None, None], 2, axis=0)
        assert np.array_equal(readout(pair), channels)
    pair[1, 0, 0, 0, -1] += 1
    with pytest.raises(ValueError, match='dual-fill'):
        readout(pair)
    pair[1] = pair[0]
    pair[:, 0, 0, 0, :COUNT] = 0
    with pytest.raises(ValueError, match='nonmonotonic'):
        readout(pair)
