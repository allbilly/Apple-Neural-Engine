from pathlib import Path

import numpy as np

from silicon.whisper_accum import evaluate, lane_orders, permuted, rounded
from silicon.whisper_mean import partials


def test_accumulator_ties_and_order():
    values = np.array([2049., -2049., 4097., -4097.])
    assert np.array_equal(rounded(values, 11), [2050., -2050., 4096., -4096.])
    assert np.array_equal(rounded(values, 12), [2049., -2049., 4098., -4098.])
    orders = lane_orders()
    assert np.unique(orders, axis=0).shape == (2520, 8)
    x = np.random.default_rng(42).normal(size=(3, 768)).astype('e').astype('d')
    for stride in (1, 2, 4, 8):
        assert np.array_equal(permuted(x, stride, orders[:1])[0], partials(x, stride))


def test_archived_accumulation_screen():
    path = Path(__file__).resolve().parents[1]/'silicon/m1_whisper_small_scratch.npz'
    with np.load(path) as archive:
        report = evaluate(archive)
    serial = report['serial']
    assert serial['screen_histogram'] == [1915, 122, 14, 1, 0, 0, 0, 0]
    assert serial['best_full'] == dict(config=(1, 24, 'contiguous', 1, 12),
                                       screen=0, matches=1299, cancellation=14)
    assert serial['best_screen']['matches'] == 630
    perms = report['permutations']
    assert perms['screen_histogram'] == [53474, 15300, 1685, 101, 0, 0, 0, 0]
    assert perms['rescored'] == 101
    assert perms['best_rescored']['matches'] == 1265
