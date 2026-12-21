import numpy as np
import pytest

from silicon import t6_controls as controls
from silicon import oracle_batch


def test_frozen_controls():
    batch = oracle_batch._batch_e_timing()
    assert batch['weight_controls_sha256'] == 'c31ac5de1466b4bb24213e7146d49b6853d6e37fe0882725e8ff02209314d6e5'
    plan = batch['weight_controls']
    assert batch['status'] == 'blocked-telemetry'
    assert plan['measured_jobs_per_family'] == 22
    first, second = plan['order_per_family']
    assert first == second[::-1]
    cases = plan['cases']
    assert cases['C']['logical_macs'] == cases['W']['logical_macs'] == cases['F']['logical_macs']
    assert cases['C']['submissions'] == 2 and cases['W']['submissions'] == 1
    assert plan['excluded_from_matched_execution'] == ['C']
    assert cases['S']['tile_widths'] == [8192, 1024]
    assert cases['L']['weight_bytes'] == 63 << 20
    assert cases['H']['weight_bytes'] == 65 << 20


def test_paired_fixtures():
    hashes = [controls.fixture_hashes(family) for family in controls.SEEDS]
    assert hashes[0]['W']['weights'] != hashes[1]['W']['weights']
    assert hashes[0]['W']['input'] != hashes[1]['W']['input']
    fixtures = {key: (w, x, y) for key, w, x, y in controls.fixtures('discovery')}
    weights, inputs, output = fixtures['W']
    for key, col, n in [('B', 0, 8192), ('T', 8192, 1024), ('S', 0, 9216)]:
        w, x, y = fixtures[key]
        assert np.shares_memory(weights, w) and np.array_equal(w, weights[col:col+n])
        assert np.array_equal(x, inputs) and np.array_equal(y, output[:, col:col+n])
    assert fixtures['C'][1].shape == (36, 4096)
    assert not fixtures['D'][1][1:].any() and not fixtures['D'][2][1:].any()


def test_dma_diagnostics_require_onset_and_both_split_tiles():
    cases = controls.plan()['cases']
    values = {key: [2 * width * case['k'] for width in case['tile_widths']]
              * len(case['row_batches']) for key, case in cases.items()}
    report = controls.dma_diagnostics(values)
    assert all(report['proportional'].values())
    assert not report['onset'] and not report['split_recovery']
    assert 'C' not in report['residual_bytes']
    values['W'][0] += 16 << 20
    values['H'][0] += 2 << 20
    report = controls.dma_diagnostics(values)
    assert report['onset'] and report['split_recovery']
    values['S'].reverse()
    assert not controls.dma_diagnostics(values)['split_recovery']
    values['S'].pop()
    with pytest.raises(ValueError, match='bad intervals'):
        controls.dma_diagnostics(values)


def test_score_measured_order(monkeypatch):
    hashes = controls.fixture_hashes('holdout')
    monkeypatch.setattr(controls, 'fixture_hashes', lambda family: hashes)
    records = [
        dict(identity=item, job_id=2*i, output_sha256=item['fixture']['output'],
             weight_read_bytes=2*item['width']*item['k'] +
             ((2 << 20) if item['case'] in ('H', 'W') else 0))
        for i, item in enumerate(controls.schedule('holdout'))]
    assert len(records) == 22
    assert [r['identity']['rows'] for r in records if r['identity']['case'] == 'C'] == [32, 4]*2
    assert controls.score_family('holdout', records)['dma_signature']
    records[2]['weight_read_bytes'] -= 2 << 20
    assert not controls.score_family('holdout', records)['dma_signature']
    with pytest.raises(ValueError):
        controls.score_family('holdout', records[:-1])
    records[4], records[5] = records[5], records[4]
    with pytest.raises(ValueError, match='identity'):
        controls.score_family('holdout', records)
