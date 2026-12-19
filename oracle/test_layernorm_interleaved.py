import numpy as np

from silicon.layernorm_centers import UNIT, output
from silicon.layernorm_interleaved import archives, evaluate, tree
from silicon.whisper_center import half


def test_interleaved_screen():
    report = evaluate()
    assert report['tested'] == 20389 and report['distinct'] == 10772
    assert report['exact'] == 0 and report['prior_exact'] == 604
    assert report['best_prior']['by_archive']['irregular'] == 21
    assert report['best_irregular']['by_archive']['irregular'] == 26
    assert report['best_rows']['matches'] == 150
    assert report['best_words']['errors'] == 169
    assert report['best_words']['blank'] == report['best_words']['large'] == 0
    assert report['witnesses'] == [0, 5, 11, 22, 23, 28]
    assert report['prior_witnesses'] == [3, 14, 28]


def test_integer_two_lane_replay():
    # Independent channel indexing and ties-away integer accumulation in 2^-24 units.
    x, y = archives()
    centers = []
    for row in x.tolist():
        lanes = [0, 0]
        for j in range(24):
            term = sum(int(row[192*g+8*j+k]/UNIT) for g in range(4) for k in range(8))
            value = lanes[j % 2]+term
            step = 1 << max(0, abs(value).bit_length()-24)
            lanes[j % 2] = (-1 if value < 0 else 1)*((abs(value)+step//2)//step)*step
        total = sum(lanes)
        centers.append((-1 if total < 0 else 1)*((abs(total)+384)//768)*UNIT)
    gain = half(1/np.sqrt(x.var(1, keepdims=True)+1e-5))
    predicted = output(half(x-np.array(centers)[:, None]), gain, True).view('<u2')
    errors = predicted != y
    assert errors.sum() == 169 and not errors[x == 0].any()
    assert errors.any(1).reshape(5, 32).sum(1).tolist() == [12, 2, 2, 0, 0]


def test_odd_lane_tree():
    seq = np.array([[2048., 1., 1., -2048., 4.]])
    assert tree(seq, 11, False)[0] == 7
    assert tree(seq, 11, True)[0] == 6
