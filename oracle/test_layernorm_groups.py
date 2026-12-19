from pathlib import Path

import numpy as np

from silicon.layernorm_groups import candidates, evaluate, four


def test_four_group_rounding():
    # Pairing opposite signs first avoids a rounded tie in each partial.
    x = np.array([[2048., 1., -2048., 1.]])
    variants = dict(four(x))
    assert variants['01_11_11'][0] == 3
    assert variants['02_11_11'][0] == 2
    assert variants['wide'][0] == 2
    # Every input position contributes once for exactly representable sums.
    rows = np.zeros((4, 768))
    rows[0] = 1
    rows[1, ::4] = 1
    rows[2, 192:384] = -1
    rows[3, 767] = 2
    for config, totals in candidates(rows):
        assert np.array_equal(totals, [768, 192, -192, 2]), config


def test_nonzero_hardware_groups():
    path = Path(__file__).resolve().parents[1]/'silicon/m1_layernorm_nonzero.npz'
    with np.load(path) as archive:
        result = evaluate(archive)
    assert result['reachability'] == {
        'descriptor': dict(unreachable=[1.5+2/1024], rows=12),
        'lower': dict(unreachable=[1.5-1/1024], rows=2),
        'upper': dict(unreachable=[1.5], rows=6),
    }
    assert result['configurations'] == 10140
    assert result['best_matches'] == result['best_widened'] == 20
    assert len(result['leaders']) == 3
    for item in result['leaders']:
        hits = np.array(item['predictions']) == result['measured']
        assert hits.shape == (32,) and hits.sum() == 20
        assert np.flatnonzero(~hits).tolist() == item['mismatches']
        assert np.array_equal(hits.reshape(2, 2, 8)[:, 0], hits.reshape(2, 2, 8)[:, 1])
