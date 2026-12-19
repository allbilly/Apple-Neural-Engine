from pathlib import Path

import numpy as np
import pytest

from silicon.layernorm_capture import verify
from silicon.layernorm_swaps import design, fingerprint, PLAN


def test_single_swap_controls():
    data = design()
    assert fingerprint(data) == PLAN
    rows = data['x'].reshape(4, 8, 768)
    p = data['zero_channels'].reshape(2, 4, 8)
    assert np.all(p[0, :, 1:4] == p[0, :, :1])
    assert np.all(p[0, :, 4:7] != p[0, :, :1])
    assert np.all(p[1, :, 1:4] != p[1, :, :1])
    assert np.all(p[1, :, 4:7] == p[1, :, :1])
    assert np.array_equal(p[:, :, 7], p[:, :, 0])
    for group, swaps in zip(rows, data['swaps']):
        assert len(np.unique(swaps)) == 14
        for row, (i, j) in zip(group[1:], swaps):
            assert np.array_equal(np.flatnonzero(row != group[0]), [i, j])
            assert np.array_equal(row[[i, j]], group[0, [j, i]])


def test_hardware_swaps():
    with np.load(Path(__file__).resolve().parents[1]/'silicon/m1_layernorm_swaps.npz') as archive:
        data = dict(archive)
    result = verify(data, swaps=True)
    assert result['scores'] == dict(contiguous=dict(positions=8, shifts=17, changed_flags=18),
                                    interleaved=dict(positions=9, shifts=13, changed_flags=14))
    shifts = np.array(result['shifts'])
    assert np.argwhere(shifts).tolist() == [[0, 3], [2, 4], [2, 5], [3, 1]]
    assert np.all(shifts[shifts != 0] == 1)
    words = np.array(result['changed_words'])
    assert np.array_equal(words != 0, shifts != 0)
    assert words[words != 0].tolist() == [96, 95, 95, 104]
    fit = result['reconstruction']
    assert fit['extended_mismatches'] == 0 and fit['direct_mismatches'] == 16
    # Rows 16–23 repeat the same two signed products. Compute in units
    # of the subnormal step, using the scale fitted outside the ladder.
    output = data['outputs'][0].reshape(32, 768).view('<u2')
    for row in range(16, 24):
        gain = np.uint16(fit['gain_bits'][row]).view('<f2')
        assert float(gain)*3*2**14 == 908.25
        center = result['measured'][row]
        assert output[row, center-3] == 0x8000+909
        assert output[row, center+3] == 909
    data['outputs'].view('<u2')[:, 0, 0, 0, -1] ^= 1
    with pytest.raises(ValueError, match='swap output'):
        verify(data, swaps=True)
