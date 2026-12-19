import numpy as np

from silicon.layernorm_centers import UNIT, output
from silicon.layernorm_regional import balanced_ids, bounds, captures, evaluate, holdout, shared, trees
from silicon.whisper_center import half


def test_tree_bounds_and_numbering():
    terms = np.random.default_rng(108578).integers(-500, 501, (7, 8))*UNIT
    terms[:, 0] = 64
    terms[:, 5] = -64
    count, limits = bounds(terms, 24)
    all_values = trees(terms, 24)
    assert count == len(all_values) == 135135
    assert balanced_ids().sum() == 315
    assert np.array_equal(all_values.min(0), limits[0])
    assert np.array_equal(all_values.max(0), limits[1])
    assert np.array_equal(half(all_values[108578]/768), shared(np.pad(terms, ((0, 0), (0, 16)))))


def test_regional_search():
    for include, expected in [(False, 27437), (True, 1)]:
        result = evaluate(include)
        assert not any(result['shared_errors'].values())
        fits = [v for v in result['results'] if not v['impossible_words']]
        assert len(fits) == 1
        fit = fits[0]
        assert (fit['bits'], fit['merge']) == (24, [0, 1, 2])
        assert fit['exact_trees'] == expected
        assert fit['balanced'] == 0 and fit['shared'] == [108578]
        if include:
            assert fit['representatives'] == [[108578]*3]


def test_integer_regional_replay():
    def add(a, b):
        mag = abs(a+b)
        step = 1 << max(0, mag.bit_length()-24)
        return (-1 if a+b < 0 else 1)*((mag+step//2)//step)*step

    x, y = captures(True)
    centers = []
    for row in x.tolist():
        regions = []
        for region in range(3):
            lanes = [0, 0]
            for j in range(8):
                term = sum(int(row[192*g+64*region+8*j+k]/UNIT) for g in range(4) for k in range(8))
                lanes[j % 2] = add(lanes[j % 2], term)
            regions.append(add(*lanes))
        total = add(add(regions[0], regions[1]), regions[2])
        centers.append((-1 if total < 0 else 1)*((abs(total)+384)//768)*UNIT)
    gain = half(1/np.sqrt(x.var(1, keepdims=True)+1e-5))
    predicted = output(half(x-np.array(centers)[:, None]), gain, True).view('<u2')
    assert predicted.size == 196608 and np.array_equal(predicted, y)
    frozen = holdout()['predictions']
    assert np.array_equal(frozen[0], y[-32:])
    assert (frozen[1] != y[-32:]).sum() == 7657
