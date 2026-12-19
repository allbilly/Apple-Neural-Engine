from pathlib import Path

import numpy as np
import pytest

from silicon.whisper_triples import evaluate, triple


def test_three_input_rounding():
    # The first pair is halfway; retaining the low bit allows cancellation.
    a = np.array([2048., -2048.])
    b = np.array([1., -1.])
    assert np.array_equal(triple(a, b, -a, 'pair11'), 2*b)
    assert np.array_equal(triple(a, b, -a, 'pair_even'), [0., 0.])
    for rule in ('single', 'single_even', 'pair12', 'pair13', 'pair24', 'trunc1'):
        assert np.array_equal(triple(a, b, -a, rule), b)
    assert np.array_equal(triple(a, b, -a, 'trunc0'), [0., 0.])
    assert np.array_equal(triple(a, b, -a, 'floor0'), [0., -2.])
    with pytest.raises(ValueError, match='unknown triple'):
        triple(a, b, -a, 'bad')


def test_small_triple_screen_and_full_replay():
    path = Path(__file__).resolve().parents[1]/'silicon/m1_whisper_small_scratch.npz'
    with np.load(path) as data:
        report = evaluate(data)
    assert report['rows'] == 1500 and report['configurations'] == 5400
    assert report['histogram'] == [3871, 1250, 229, 50, 0, 0, 0, 0]
    assert report['best']['matches'] == 1299
    assert report['best_screen']['matches'] == 759
    assert report['same_rule']['single']['matches'] == 929
    assert {k: v['matches'] for k, v in report['controlled'].items()} == {
        'pair11/pair11': 1299, 'pair11/single': 1112,
        'single/pair11': 1163, 'single/single': 906}
    assert report['missed_by_all'] == [536, 545, 633, 758, 881, 951, 1021, 1045, 1176, 1183, 1331]
