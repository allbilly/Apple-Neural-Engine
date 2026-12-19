import json
from pathlib import Path

import numpy as np

from silicon.schedule import prepared_estimates
from silicon.weight_split import SHAPES, coefficients, summarize, vectors


def test_paired_measurements():
    root = Path(__file__).resolve().parents[1]/'silicon'
    reports = [json.loads((root/f'm1_weight_split_{i}.json').read_text()) for i in (1, 2)]
    assert reports[0]['module'] == reports[1]['module']
    assert reports[0]['library_sha256'] == reports[1]['library_sha256']
    coef = coefficients()
    for report, order in zip(reports, (SHAPES, SHAPES[::-1])):
        assert [(r['n'], r['k']) for r in report['cases']] == order
        for row in summarize(report):
            fit = prepared_estimates(32, row['n'], row['k'], coef)
            assert ('warning' in fit) == (row['MiB'] > 64)
            assert (row['ratio'] > 1) == (row['MiB'] > 64)
            if 'warning' in fit:
                assert fit['estimated_split_us'] == row['split_fit']
    for a, b in zip(reports[0]['cases'], reversed(reports[1]['cases'])):
        assert a['output_sha256'] == b['output_sha256']


def test_reference_and_split_alignment():
    w, x, y = vectors(192, 192)
    assert np.array_equal(x @ w.astype('f').T, y)
    fit = prepared_estimates(32, 8224, 4096, coefficients())
    assert fit['split_columns'] == [4096, 4128]
    assert 'warning' not in prepared_estimates(64, 8192, 4096, coefficients())
