from pathlib import Path

import numpy as np

from silicon.whisper_mean import predictions, residual, score


def test_small_mean_hypotheses():
    path = Path(__file__).resolve().parents[1]/'silicon/m1_whisper_small_scratch.npz'
    with np.load(path) as data:
        report = score(data)
        scratch = data['scratch']
    assert report['rows'] == 1500 and report['cancellation_rows'] == 79
    assert report['missed_by_all'] == [405, 449, 675, 907, 1285, 1391, 1468]
    assert report['cancellation_missed_by_all'] == 6
    assert report['scale_disagreements'] == 0
    scores = report['scores']
    assert len(scores) == 90 and max(s['matches'] for s in scores.values()) == 1285
    assert scores['tree8/descriptor_f32']['matches'] == 1091
    assert scores['axis2_chunks/descriptor_f32']['cancellation_matches'] == 24
    assert scores['wide/upper_half']['matches'] == 1278

    # Remove every block except the operands before computing the two leaders.
    x = residual({'scratch': scratch})
    scratch[:4*1152000] = 0
    stripped = residual({'scratch': scratch})
    assert np.array_equal(x, stripped)
    p = dict(predictions(stripped))
    assert (p['tree8_pair8/divide'] != p['tree8_pair48/divide']).sum() == 123


def test_mean_preserves_constant_rows():
    x = np.broadcast_to(np.array([1., -1., 0.])[:, None], (3, 768))
    expected = np.array([1., -1., 0.], '<f2').view('<u2')
    for name, bits in predictions(x):
        if name.endswith(('/divide', '/descriptor_f32')):
            assert np.array_equal(bits, expected)
