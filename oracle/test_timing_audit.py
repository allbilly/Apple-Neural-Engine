from pathlib import Path

import pytest

from silicon.timing_audit import archived_counts, busy_overlap, experiments, inventory, shape


def test_archived_drain_signatures():
    path = Path(__file__).resolve().parents[1]/'silicon/m1_driver_timing.csv'
    assert archived_counts(path) == [
        dict(tasks=4, irq0=2, irq1=4, samples=2),
        dict(tasks=4, irq0=3, irq1=4, samples=2),
        dict(tasks=4, irq0=3, irq1=5, samples=996),
    ]


def test_missing_tracefs_is_unknown(tmp_path):
    (tmp_path/'bus/event_source/devices/software').mkdir(parents=True)
    assert inventory(tmp_path)['tracefs'] == dict(state='FileNotFoundError', candidates=None)
    events = tmp_path/'kernel/tracing/available_events'
    events.parent.mkdir(parents=True)
    events.write_text('sched:sched_switch\napple_ane:done\nane:submit\n')
    assert inventory(tmp_path)['tracefs']['candidates'] == ['apple_ane:done', 'ane:submit']


def test_experiment_controls():
    groups = experiments()
    a, b, c = groups['dma']['shapes']
    assert a['macs'] == b['macs'] == c['macs']
    assert a['weight_bytes'] == b['weight_bytes'] == c['weight_bytes']
    assert b['input_bytes'] == c['output_bytes'] > a['input_bytes']
    a, b, c = groups['banking']['shapes']
    assert a['macs'] - b['macs'] == 32**3 and b['macs'] == c['macs']
    assert len({r['input_bytes']+r['output_bytes'] for r in (a, b, c)}) == 1
    a, b, c = groups['tiles']['shapes']
    assert b['macs']-a['macs'] == c['macs']-b['macs'] > 0
    with pytest.raises(ValueError):
        shape(4097, 768)


def test_synthetic_busy_intervals():
    assert busy_overlap([(4, 8), (0, 6), (10, 12)], [(3, 5), (5, 11)]) == dict(
        dma_ticks=10, compute_ticks=8, simultaneous_ticks=6)
    assert busy_overlap([(1, 5)], [(5, 9)])['simultaneous_ticks'] == 0
    for bad in ([], [(2, 1)], [(3, 3)], [(-1, 2)], [(0, 1.5)]):
        with pytest.raises(ValueError):
            busy_overlap(bad, [(1, 2)])
