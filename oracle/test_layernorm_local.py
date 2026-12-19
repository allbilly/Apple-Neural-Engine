from pathlib import Path

import numpy as np

from silicon.layernorm_capture import verify
from silicon.layernorm_local import boundary, dense, evaluate


def test_local_overlap():
    report = evaluate()
    assert report['four']['best'][:2] == (85, 65110)
    assert report['balanced']['best'][:2] == (18, 13788)
    assert report['split']['best'][:2] == (26, 19916)
    assert report['three']['tested'] == 465
    assert report['three']['exact'] == [(16, 14, 2)]
    assert dense() == {'nonzero': 8, 'swaps': 9}


def test_boundary_holdout():
    d = boundary()
    assert len(np.unique(d['predictions'].reshape(9, -1), axis=0)) == 9
    assert np.all((d['channels'] % 192)//8 == 11)
    with np.load(Path(__file__).parents[1]/'silicon/m1_layernorm_boundary.npz') as data:
        result = verify(data, sparse='boundary')
    assert result['blank_bits'] == [33186]*4+[32977]*4+[0]*6+[32872]*2+[0]*16
    errors = result['mismatches']
    assert errors['split_16_30']['rows'] == list(range(16, 32))
    assert errors['split_16_30']['words'] == 12256
    assert min(v['words'] for v in errors.values()) == 6894
