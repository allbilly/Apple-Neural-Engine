from pathlib import Path

import numpy as np

from silicon.layernorm_irregular import INDICES, evaluate, select


def integer_center(row, config):
    """Sum in units of 2^-24, rounding with integer division at each block."""
    width, offset, bits, direction = map(int, config)
    terms = [sum(int(row[192*g+8*i+j]*2**24) for g in range(4) for j in range(8))
             for i in range(24)]
    terms = [0]*offset + terms
    blocks = [sum(terms[i:i+width]) for i in range(0, len(terms), width)]
    acc = 0
    for block in blocks[::direction]:
        acc += block
        step = 1 << max(0, abs(acc).bit_length()-bits)
        acc = (-1 if acc < 0 else 1)*((abs(acc)+step//2)//step)*step
    return (-1 if acc < 0 else 1)*((abs(acc)+384)//768)


def test_irregular_replay():
    assert select() == (INDICES, 8)
    path = Path(__file__).resolve().parents[1]/'silicon/m1_layernorm_irregular.npz'
    with np.load(path) as data:
        result = evaluate(data)
        rows = data['x'].reshape(32, 768).tolist()
        centers = [[integer_center(row, config) for row in rows] for config in data['models']]
        assert np.array_equal(centers, data['centers'].astype('d')*2**24)
    assert result['separation'] == 8
    assert result['rejection_rows'] == (0, 8, 29)
    assert result['best_rows'] == 22
    assert len(result['mismatches']) == 48
    assert min(m['words'] for m in result['mismatches'].values()) == 1558
    assert result['extended']['minimum_errors'] == 0
    assert all(len(s) == 1 for s in result['extended']['centers'])
    assert result['direct']['exact_rows'] == 16
    assert result['direct']['minimum_errors'] == 21
