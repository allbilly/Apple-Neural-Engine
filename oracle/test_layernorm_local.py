from pathlib import Path
import math

import numpy as np

from silicon.layernorm_capture import verify
from silicon.layernorm_local import boundary, dense, evaluate
from silicon.layernorm_nested import evaluate as nested
from silicon.layernorm_regional import shared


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


def test_nested_search():
    result = nested()
    assert (result['tested'], result['sparse_exact']) == (28224, 8192)
    assert result['sparse_words'] == 147456
    assert result['dense_exact'] == result['joint_exact'] == 0
    assert result['dense_max'] == 52 and result['best_count'] == 1
    assert result['best'] == ([0]*6, [22, 30], ('0132', 1, 1), ('1023', 2, -1))
    assert result['impossible'] == [[], []]


def test_nested_scalar_dense():
    def add(a, b):
        value = a+b
        step = 2.0**max(-24, math.frexp(value)[1]-11)
        return math.copysign(math.floor(abs(value)/step+0.5)*step, value)

    def local(v):
        a = b = 0
        for i in (0, 2, 8, 10, 4, 6, 12, 14):
            a = add(a, add(v[i], v[i+1]))
        for i in (28, 24, 20, 16):
            b = add(b, add(add(v[i], v[i+2] if i != 28 else 0),
                           add(v[i+1], v[i+3] if i != 28 else 0)))
        return add(add(a, b), add(v[30], v[31]))

    for kind, expected in [('nonzero', 22), ('swaps', 30)]:
        with np.load(Path(__file__).parents[1]/f'silicon/m1_layernorm_{kind}.npz') as data:
            positions = verify(data, swaps=kind == 'swaps')['measured']
            x = data['x'].reshape(32, 768)
            terms = [[local([row[g*192+j*8+i] for g in range(4) for i in range(8)])
                      for j in range(24)] for row in x.tolist()]
            assert (shared(np.array(terms)) == x[np.arange(32), positions]).sum() == expected
