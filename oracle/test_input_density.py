import json
from pathlib import Path

from silicon import input_density as density


def archive():
    return json.loads((Path(density.__file__).parent / 'm1_input_density.json').read_text())


def test_physical_input_density_archive():
    report = density.validate(archive())
    summary = density.summarize(report)
    assert set(summary['median_us']) == {'dense', 'single-row'}
    # Reducing 32 active input rows to one does not measurably change cost:
    # the projection is dominated by weight handling, not input-row compute.
    assert 0.97 <= summary['dense_over_single_row'] <= 1.03
    # Every block recorded both modes.
    for mode, samples in report['samples'].items():
        assert sorted({sample['block'] for sample in samples}) == [0, 1, 2, 3]
