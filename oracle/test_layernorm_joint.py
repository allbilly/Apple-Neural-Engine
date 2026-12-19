from itertools import combinations
from pathlib import Path

import numpy as np

from silicon.layernorm_joint import evaluate, invariant


def test_structural_witnesses():
    assert invariant('contiguous', 'first', 2, '01', 420, 612)
    assert not invariant('contiguous', 'first', 2, '02', 420, 612)
    for i in (99, 100, 106):
        assert invariant('interleaved', 'middle', 8, 'reverse', i, i+32)
        assert not invariant('interleaved', 'middle', 4, 'reverse', i, i+32)


def test_joint_hardware_rejection():
    root = Path(__file__).resolve().parents[1]/'silicon'
    with np.load(root/'m1_layernorm_nonzero.npz') as original, np.load(root/'m1_layernorm_swaps.npz') as swaps:
        report = evaluate(original, swaps)
    assert report['pruned'] == 13910
    assert report['remaining']['count'] == 87490
    assert report['remaining']['best']['total'] == 40
    assert report['all_changed']['count'] == 220
    assert report['all_shifts']['count'] == 0
    assert report['histogram'] == [60545, 22054, 4298, 579, 14]
    assert report['survivors'] == [4863, 705, 210, 14, 13, 2, 0]
    finalists = report['finalists']
    assert max(r['total'] for r in finalists) == 29
    assert max(r['witness_positions'] for r in finalists) == 2
    failed = [set(r['failed_controls']) for r in finalists]
    assert report['rejection_controls'] == [3, 5, 6]
    assert all(f.intersection([3, 5, 6]) for f in failed)
    for pair in combinations(range(32), 2):
        assert any(f.isdisjoint(pair) for f in failed)
