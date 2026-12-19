import math
from pathlib import Path

import numpy as np

from silicon.layernorm_scaling import evaluate


def scalar_leaders(row):
    """Replay both leaders by explicit channel index, independent of batched reshapes."""
    def rnd(v, bits=11, storage=False):
        exponent = math.frexp(v)[1]-bits
        step = 2.**(max(-24, exponent) if storage else exponent)
        return math.copysign(math.floor(abs(v)/step+.5)*step, v)

    def tree(values):
        a, b, c, d, e, f, g, h = values
        left = rnd(rnd(a+b)+c)
        right = rnd(rnd(d+e)+f)
        return rnd(rnd(left+right)+rnd(g+h))

    x = row.tolist()
    upper = float.fromhex('0x1.558p-10')
    merged = []
    for i in range(192):
        a, b, c, d = [rnd(x[i+192*k]*upper, storage=True) for k in range(4)]
        merged.append(rnd(rnd(a+b, 12)+rnd(c+d, 12), 12))
    p = [tree(merged[16*(j//2)+j%2+2*k] for k in range(8)) for j in range(24)]
    first = rnd(sum(rnd(p[i]+p[i+12], 12) for i in range(12)), storage=True)

    acc = 0.
    for j in range(24):
        scaled = []
        for group in range(4):
            partial = tree(x[4*(64*(j//8)+j%8+8*k)+group] for k in range(8))
            scaled.append(float(np.float32(partial)*np.float32(1/768)))
        a, b, c, d = scaled
        value = rnd(rnd(rnd(d+c)+b)+a, 24)
        acc = rnd(acc+value, 12) if j else value
    return first, rnd(acc, storage=True)


def test_premerge_scaling():
    path = Path(__file__).resolve().parents[1]/'silicon/m1_layernorm_nonzero.npz'
    with np.load(path) as data:
        result = evaluate(data)
        x = data['x'].reshape(32, 768)
    assert result['priority_histogram'] == [65593, 24876, 791]
    assert result['overall']['count'] == 91260
    assert result['both']['matches'] == 20
    assert result['descriptor_both']['matches'] == 18
    assert result['overall']['matches'] == 24
    scalar = np.array([scalar_leaders(row) for row in x])
    leaders = result['overall']['leaders']
    assert len(leaders) == 2
    for i, leader in enumerate(leaders):
        assert leader['per_set'] == [6]*4
        assert leader['predictions'][0] != 31 and leader['predictions'][6] == 32
        assert np.array_equal(scalar[:, i], x[np.arange(32), leader['predictions']])
        assert np.count_nonzero(scalar[:, i] == x[np.arange(32), result['measured']]) == 24
