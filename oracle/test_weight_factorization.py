import json
from pathlib import Path

from silicon import weight_factorization as wf


def archive():
    return json.loads((Path(wf.__file__).parent / 'm1_weight_factorization.json').read_text())


def rows_by_shape():
    report = wf.validate(archive())
    return {(row['n'], row['k']): row for row in wf.summarize(report)}


def test_physical_factorization_archive():
    report = wf.validate(archive())
    assert [group['MiB'] for group in report['groups']] == [64, 72]
    for row in wf.summarize(report):
        assert row['MiB'] in (64, 72)
        assert 30 < row['us_per_MiB'] < 80
        assert row['min_us'] <= row['run_us'] <= row['max_us']


def test_runtime_splits_on_k_and_n_limits():
    rows = rows_by_shape()
    # Equal logical bytes, different executed geometry: K = 8192 is split into
    # two 4096-wide chunks, and N = 18432 into 16384 + 2048 columns.
    assert rows[(8192, 4096)]['tiles'] == 1
    assert rows[(4096, 8192)]['tiles'] == rows[(4096, 8192)]['chunks'] == 2
    assert rows[(18432, 2048)]['tiles'] == 2
    assert rows[(18432, 2048)]['max_tile_MiB'] == 64


def test_single_72_mib_buffer_is_the_slow_case():
    rows = rows_by_shape()
    whole = rows[(9216, 4096)]
    split = rows[(18432, 2048)]
    assert whole['tiles'] == 1 and whole['max_tile_MiB'] == 72
    assert split['run_us'] < 0.8 * whole['run_us']


def test_64_mib_factorizations_are_not_resolved():
    rows = rows_by_shape()
    values = [rows[shape]['run_us'] for shape in
              ((8192, 4096), (16384, 2048), (4096, 8192))]
    # Spread between shapes is within the within-shape min/max band, so this
    # archive does not separate geometry from noise at 64 MiB.
    assert max(values) / min(values) < 1.2
