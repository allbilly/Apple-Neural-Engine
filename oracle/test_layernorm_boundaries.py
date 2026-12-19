from itertools import combinations
import math
from pathlib import Path

import numpy as np

from silicon.layernorm_boundaries import WIDTHS, evaluate, tiles


def test_no_boundary_wrap():
    groups = np.arange(1, 769).reshape(1, 4, 192)
    for width in WIDTHS:
        padded = tiles(groups, width, np.arange(width))
        for offset in range(width):
            lanes = padded[:, :, offset].reshape(1, 4, -1)
            assert not lanes[:, :, :offset].any()
            assert np.array_equal(lanes[:, :, offset:offset+192], groups)
            assert not lanes[:, :, offset+192:].any()


def scalar(row, config, tree='axis2'):
    layout, width, order, direction, bits, merge, offset, scale = config
    factor = float(np.float32(1/768))

    def rnd(value, precision=11, storage=False):
        exp = math.frexp(value)[1]-precision
        step = 2.**(max(-24, exp) if storage else exp)
        return math.copysign(math.floor(abs(value)/step+.5)*step, value)

    def tile(values):
        stride = width//8
        partial = []
        for i in range(stride):
            a, b, c, d, e, f, g, h = (values[8*i:8*i+8] if order == 'adjacent'
                                      else values[i::stride])
            lanes = [a, b, c, d, e, f, g, h]
            if tree == 'axis2':
                left, right = rnd(rnd(a+b)+c), rnd(rnd(d+e)+f)
                partial.append(rnd(rnd(left+right)+rnd(g+h)))
            elif tree in ('forward', 'reverse'):
                acc = 0.
                for v in lanes[::1 if tree == 'forward' else -1]:
                    acc = rnd(acc+v)
                partial.append(acc)
            else:
                # Permute the leaves, then reduce neighboring pairs.
                u, v, w = map(int, tree)
                seq = [lanes[j] for j in (0, u, v, u+v, w, w+u, w+v, 7)]
                while len(seq) > 1:
                    seq = [rnd(x+y) for x, y in zip(seq[::2], seq[1::2])]
                partial.append(seq[0])
        acc = 0.
        for p in partial[::direction]:
            acc = rnd(acc+p, bits)
        if scale == 'pre_half':
            return rnd(acc*factor, storage=True)
        if scale == 'pre_float':
            return float(np.float32(acc*factor))
        return acc

    def combine(v):
        if merge == 'wide':
            return sum(v)
        mode, first, last = merge.split('_')
        if mode in ('forward', 'reverse'):
            a, b, c, d = v if mode == 'forward' else v[::-1]
            return rnd(rnd(rnd(a+b, int(first))+c, int(first))+d, int(last))
        mate = int(mode[1])
        other = [v[i] for i in range(1, 4) if i != mate]
        return rnd(rnd(v[0]+v[mate], int(first))+rnd(sum(other), int(first)), int(last))

    total = 0.
    for start in range(-offset, 192, width):
        v = []
        for group in range(4):
            values = [0.]*width
            for j in range(max(0, start), min(192, start+width)):
                values[j-start] = row[192*group+j if layout == 'contiguous' else 4*j+group]
            v.append(tile(values))
        total += combine(v)
    if scale == 'post':
        total = float(np.float32(total)*np.float32(factor))
    return rnd(total, storage=True)


def test_all_boundary_finalists():
    root = Path(__file__).resolve().parents[1]/'silicon'
    with np.load(root/'m1_layernorm_nonzero.npz') as original, np.load(root/'m1_layernorm_swaps.npz') as swaps:
        result = evaluate(original, swaps)
        rows = np.vstack([d['x'].reshape(32, 768) for d in (original, swaps)]).tolist()
    assert result['counts'] == [509184, 22561, 1893, 728, 65, 40, 22, 16]
    assert result['exact'] == 0
    assert result['best']['total'] == 30 and result['best_shifts']['shifts'] == 26
    assert result['rejection_controls'] == [2, 23, 27, 29]
    common = set.intersection(*(set(s['misses']) for s in result['survivors']))
    assert common == {0, 8, *range(48, 56)}
    failures = [set(s['failed_controls']) for s in result['survivors']]
    assert all(f.intersection(result['rejection_controls']) for f in failures)
    assert all(any(f.isdisjoint(c) for f in failures) for c in combinations(range(32), 3))
    for item in result['survivors']:
        predicted = np.array([scalar(row, item['config']) for row in rows], '<f2')
        assert np.array_equal(predicted.view('<u2'), item['center_bits'])


def test_alternative_octets():
    from silicon.layernorm_trees import TREES
    root = Path(__file__).resolve().parents[1]/'silicon'
    with np.load(root/'m1_layernorm_nonzero.npz') as original, np.load(root/'m1_layernorm_swaps.npz') as swaps:
        rows = np.vstack([d['x'].reshape(32, 768) for d in (original, swaps)]).tolist()
        reports = [evaluate(original, swaps, tree) for tree in TREES]
    assert np.sum([r['counts'] for r in reports], axis=0).tolist() == [
        4073472, 158116, 8292, 846, 309, 27, 17, 9, 9]
    finalists = [(tree, s) for tree, r in zip(TREES, reports) for s in r['survivors']]
    assert len(finalists) == 9
    assert max(s['total'] for _, s in finalists) == 33
    assert max(s['shifts'] for _, s in finalists) == 25
    assert set.intersection(*(set(s['misses']) for _, s in finalists)) == {4, 12, 51, 52}
    for tree, item in finalists:
        predicted = np.array([scalar(row, item['config'], tree) for row in rows], '<f2')
        assert np.array_equal(predicted.view('<u2'), item['center_bits'])
