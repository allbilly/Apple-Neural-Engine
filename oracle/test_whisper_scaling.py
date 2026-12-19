from pathlib import Path

import numpy as np
import pytest

from silicon.whisper_scaling import ROWS, accumulate, evaluate, predictions


def test_scale_once_on_every_path():
    # One nonzero input per row covers every channel. The power-of-two
    # magnitude keeps all three scale constants away from underflow.
    x = np.eye(768, dtype='d')*768
    for config, values in predictions(x):
        assert np.all(abs(values-1) <= 2**-10), config
    with pytest.raises(ValueError, match='prefix'):
        accumulate(x[:, :96], 12, 0, 1., 'wide')


def test_reciprocal_screen():
    path = Path(__file__).resolve().parents[1]/'silicon/m1_whisper_small_scratch.npz'
    with np.load(path) as data:
        report = evaluate(data)
    assert report['rows'] == 1500 and report['configurations'] == 1566
    assert report['missed_by_all'] == []
    assert [report['screen_hits'][i] for i in ROWS] == [91, 7, 115, 50, 2, 6, 36]
    assert report['rare_row'] == 1285
    assert all(r['original'] == 1 for r in report['rare_results'])
    assert report['best']['original']['original'] == 2
    assert report['best']['matches']['matches'] == 1299
    assert report['combined']['additional'] == 11 and report['combined']['matches'] == 849
    assert [r['matches'] for r in report['controlled']] == [
        1226, 1220, 1234, 1255, 1277, 1279, 1245, 1273]
