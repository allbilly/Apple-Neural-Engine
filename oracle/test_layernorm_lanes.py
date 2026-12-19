import numpy as np

from silicon.layernorm_centers import UNIT, output
from silicon.layernorm_interleaved import archives
from silicon.layernorm_lanes import evaluate, quantize
from silicon.whisper_center import half


def test_lane_ties():
    v = np.array([-7., -5., 5., 7.])
    for rule, expected in {
        'away': [-8, -6, 6, 8], 'even': [-8, -4, 4, 8],
        'toward': [-6, -4, 4, 6], 'truncate': [-6, -4, 4, 6],
        'up': [-6, -4, 6, 8], 'down': [-8, -6, 4, 6],
    }.items():
        assert np.array_equal(quantize(v, 2, rule), expected)


def test_protected_lane_search():
    r = evaluate()
    assert (r['tested'], r['accepted'], r['protected']) == (103200, 2048, 120704)
    assert r['initial_best'] == 80 and r['baseline'] == 169
    assert (r['fixed'], r['introduced'], r['best']) == (160, 41, 50)
    assert r['best_without_regression'] == 59
    assert r['remaining'] == [50, 0, 0, 0, 0]
    assert r['exact'] == 0


def test_integer_lane_fit():
    def round25(value):
        step = 1 << max(0, abs(value).bit_length()-25)
        return (-1 if value < 0 else 1)*((abs(value)+step//2)//step)*step

    x, y = archives()
    centers = []
    for row in x.tolist():
        lanes = [0, 0]
        for j in reversed(range(24)):
            lane = (j ^ (j >> 1) ^ (j >> 3) ^ (j in (7, 22))) & 1
            value = sum(int(row[192*g+8*j+k]/UNIT) for g in range(4) for k in range(8))
            lanes[lane] = round25(lanes[lane]+value)
        q, rem = divmod(round25(sum(lanes)), 768)
        centers.append((q+int(rem > 384 or (rem == 384 and q % 2)))*UNIT)
    gain = half(1/np.sqrt(x.var(1, keepdims=True)+1e-5))
    wrong = output(half(x-np.array(centers)[:, None]), gain, True).view('<u2') != y
    assert np.flatnonzero(wrong.any(1)).tolist() == [6, 22, 24, 26, 28, 29]
    assert wrong.sum() == 50 and not wrong[(x == 0) | (abs(x) == 64)].any()
