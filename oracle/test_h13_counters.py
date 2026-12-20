"""Check the archived M1 calibration without requiring Apple frameworks."""
import json
from pathlib import Path
from statistics import median

import pytest

from silicon.h13_ioreport import CASES
from silicon.h13_paired import analyze


ROOT = Path(__file__).resolve().parents[1] / 'silicon'


def check_dma(row, reads, writes):
    assert row['last_output_exact'] and row['mask'] == 2
    assert row['counter_bytes'] == 232
    assert row['deltas']['kANE_DMA_READ_BYTES'] == [reads] * 9
    assert row['deltas']['kANE_DMA_READWRITE_BYTES'] == [reads + writes] * 9


def test_m1_dma_calibration():
    data = json.loads((ROOT / 'm1_counters.json').read_text())
    for width in (64, 128, 256, 1024):
        rows = data['controls'][str(width)]
        check_dma(next(r for r in rows if r['mask'] == 2), width // 16, width // 32)
    for sizes in CASES:
        name = '+'.join(map(str, sizes))
        for i, size in enumerate(sizes):
            key = name if len(sizes) == 1 else f'{name}.{i}'
            check_dma(data['projections'][key], 16384 * size + 4096, 128 * size)


def test_m1_ioreport_normalization():
    rows = json.loads((ROOT / 'm1_ioreport.json').read_text())
    assert tuple(tuple(r['logical_mib']) for r in rows) == tuple(CASES)
    for row in rows:
        t = row['elapsed_ns']
        for key, value in row['net_per_repeat_mib'].items():
            active, idle = row['active_idle'][key]
            net = active - idle * t['active'] / t['idle']
            assert round(net / row['repeats'] / sum(row['logical_mib']), 7) == value


def test_paired_capture_and_prediction_misses():
    archive = json.loads((ROOT / 'm1_paired.json').read_text())
    plan = archive['plan']
    assert len(plan['models']) == 18
    for mask, report in zip((0, 2), archive['reports'], strict=True):
        assert report['mask'] == mask
        result = analyze(plan, report)
        assert result['verified_outputs'] == 232
        assert result['dma_checked'] == (231 if mask else 0)
        assert not result['dma_misses']
        assert all(len(v) == 8 for v in result['host_ns'].values())
        t = {k: median(v) for k, v in result['host_ns'].items()}
        assert t['72'] / 72 < 1.5 * t['64'] / 64
        assert all(t[k] > t['72'] for k in ('64+8', '36+36', '18+18+18+18'))
    compute = {k: v['kANE_NE_COMPUTE_CYCLES'] for k, v in result['cycle_medians'].items()}
    assert compute['64x16'] / compute['64'] > 0.6
    assert compute['64x16'] / compute['32'] > 1.2


def test_paired_analysis_detects_foreign_traffic_and_reordering():
    archive = json.loads((ROOT / 'm1_paired.json').read_text())
    report = archive['reports'][1]
    report['samples'][1]['counters']['kANE_DMA_READ_BYTES'] += 1
    result = analyze(archive['plan'], report)
    assert [m['call'] for m in result['dma_misses']] == [1, 2]
    report['samples'].pop(1)
    with pytest.raises(ValueError, match='invalid sample'):
        analyze(archive['plan'], report)
