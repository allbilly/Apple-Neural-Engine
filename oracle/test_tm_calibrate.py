from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import pytest

from silicon import tm_calibrate as tm

TICK_HZ = 24_000_000
BASE_NS = 1_000_000_000


def tick_at(ns):
    return ns * TICK_HZ // 1_000_000_000 % 2**32


class Ring:
    def __init__(self):
        self.ns = BASE_NS
        self.id = 0
        self.records = []

    def add_job(self, base):
        self.id += 1
        nid, tasks = 0x40, 4
        first = tick_at(base + 10_000)
        terminal = tick_at(base + 50_000)
        rows = [
            ('B', -1, 0, 0, base + 1_000),
            ('P', -1, 0, 0, base + 5_000),
            ('E', 0, 0x03400000, first, base + 10_000),
            ('E', 1, 0x03400000, first, base + 11_000),
            ('E', 1, 0x01400003, tick_at(base + 20_000), base + 20_000),
            ('E', 0, 0x01400003, tick_at(base + 20_000), base + 21_000),
            ('E', 1, 0x03400003, tick_at(base + 30_000), base + 30_000),
            ('E', 1, 0x05400000, tick_at(base + 40_000), base + 40_000),
            ('E', 0, 0x05400003, terminal, base + 50_000),
            ('E', 1, 0x05400003, terminal, base + 51_000),
            ('F', -1, 0, 0, base + 90_000),
        ]
        for kind, line, info, tick, ns in rows:
            self.records.append((self.id, ns, nid, tasks, kind, line, info, tick, 0))


def profile_record():
    return dict(
        tasks=4, poll_sleep_us=1, enqueue_ns=100, push_ns=100, wait_ns=200,
        irq_ns=150, release_ns=50, irq0=3, irq1=5, result=0,
        blocking_ns=1000, submission_ns=200, cleanup_ns=200, unaccounted_ns=400,
    )


def stats_text(jobs, busy):
    return f'busy_ns {busy}\njobs {jobs}\nin_flight 0\n'


def empty_ring():
    return '# overwritten=0 head=0\n' + tm.HEADER + '\n'


def ring_text(records):
    lines = [f'# overwritten=0 head={len(records)}', tm.HEADER]
    for seq, (job, ns, nid, tasks, kind, line, info, tick, rc) in enumerate(records):
        lines.append(f'{seq} {job} {ns} {nid} {tasks} {kind} {line} {info} {tick} {rc}')
    return '\n'.join(lines) + '\n'


def tile(col, n, k):
    return dict(col=col, inner=0, n=n, k=k, pitch_n=n, pitch_k=k, split=0,
                padded_weight_bytes=n * k * 2, weight_buffer_bytes=n * k * 2)


def plan_for(label, n, k):
    widths = [n] if label != 'capped' or n <= 8192 else [8192, n - 8192]
    tiles, col = [], 0
    for width in widths:
        tiles.append(tile(col, width, k))
        col += width
    return dict(n=n, k=k, tile_count=len(tiles), chunks=1, tiles=tiles)


def make_sample(ring, recorded):
    start = ring.ns
    sample = dict(submissions=1, run_ns=1500, profile=[profile_record()],
                  host_start_ns=start, host_end_ns=start + 200_000)
    if recorded:
        ring.add_job(start)
    return sample


def calibration_archive():
    ring = Ring()
    state = dict(jobs=0, busy=0)

    def phase(events, count):
        before = stats_text(state['jobs'], state['busy'])
        samples = []
        for _ in range(count):
            samples.append(make_sample(ring, events == 1))
            ring.ns = samples[-1]['host_start_ns'] + 1_000_000
            state['jobs'] += 1
            state['busy'] += 12_345
        after = stats_text(state['jobs'], state['busy'])
        return dict(profile_events=events, stats_before=before, stats_after=after,
                    samples=samples)

    stats_before = stats_text(0, 0)
    warm = phase(0, tm.WARMUPS)
    rounds = []
    for rid in range(tm.ROUNDS):
        order = ['off', 'on'] if rid % 2 == 0 else ['on', 'off']
        phases = {}
        for mode in order:
            phases[mode] = phase(1 if mode == 'on' else 0, tm.JOBS_PER_PHASE)
        rounds.append(dict(round=rid, order=order, phases=phases))

    def gap(gap_ns, state_fields):
        before = stats_text(state['jobs'], state['busy'])
        first = make_sample(ring, True)
        ring.ns = first['host_end_ns'] + gap_ns
        second = make_sample(ring, True)
        ring.ns = second['host_start_ns'] + 1_000_000
        state['jobs'] += 2
        state['busy'] += 2 * 12_345
        report = dict(stats_before=before, stats_after=stats_text(state['jobs'], state['busy']),
                      work_before=first, work_after=second, idle_ns=gap_ns)
        report.update(state_fields)
        return report

    suspend = gap(6_000_000_000, dict(
        runtime_status_at_suspend='suspended', runtime_status_before='active',
        runtime_status_after='active', control='auto'))
    wrap = gap(tm.GAP_NS, dict(
        control_during_gap='on', runtime_status_at_end='active',
        runtime_status_before='active', runtime_status_after='active'))
    capture = dict(
        schema=tm.CALIBRATION_SCHEMA, kernel='test-kernel', device='apple,t8103',
        driver_build_id=tm.T6_BUILD_ID, profile_submit='enabled', poll_sleep_us=1,
        library=tm.CAL_LIBRARY, library_sha256=tm.CAL_LIBRARY_SHA256,
        workload=dict(shape=list(tm.WORKLOAD), output_sha256='a' * 64),
        plan=plan_for('capped', 768, 768),
        warmups=warm, rounds=rounds, suspend=suspend, wrap=wrap,
        stats_before=stats_before, stats_after=wrap['stats_after'],
    )
    return tm.make_archive(tm.CALIBRATION_ARCHIVE_SCHEMA, capture,
                           {'before': empty_ring(), 'events': ring_text(ring.records)})


def attribution_archive(shapes=tm.SHAPES, repeats=tm.ATTRIBUTION_REPEATS,
                        warmups=tm.ATTRIBUTION_WARMUPS):
    ring = Ring()
    cases = []
    total_jobs = 0
    for n, k in shapes:
        plans = {label: plan_for(label, n, k) for label in tm.ATTRIBUTION_RUNTIMES}
        for iteration in range(repeats):
            order = (tm.ATTRIBUTION_RUNTIMES if iteration % 2 == 0
                     else tuple(reversed(tm.ATTRIBUTION_RUNTIMES)))
            for label in order:
                plan = plans[label]
                count = plan['tile_count']
                ring.ns += count * 100_000
                total_jobs += count
                call_start = ring.ns
                call_end = call_start + count * 100_000
                for slot in range(count):
                    ring.add_job(call_start + slot * 100_000)
                total_jobs += count
                call = dict(
                    run_ns=count * 2000, submissions=count,
                    profile=[profile_record() for _ in range(count)],
                    host_start_ns=call_start, host_end_ns=call_end,
                )
                ring.ns = call_end + 100_000
                cases.append(dict(
                    runtime=label, n=n, k=k, iteration=iteration,
                    storage_MiB=2 * n * k / 2**20, plan=deepcopy(plan), call=call,
                    warmup_submissions=count, output_verified=True,
                    output_sha256='b' * 64,
                ))
    capture = dict(
        schema=tm.ATTRIBUTION_SCHEMA, kernel='test-kernel', device='apple,t8103',
        driver_build_id=tm.T6_BUILD_ID, profile_submit='enabled', poll_sleep_us=1,
        libraries={label: dict(library_sha256=digest)
                   for label, (_, digest) in tm.RUNTIME_LIBRARIES.items()},
        shapes=[list(shape) for shape in shapes],
        repeats=repeats, warmups=warmups,
        cases=cases, stats_before=stats_text(0, 0),
        stats_after=stats_text(total_jobs, total_jobs * 12_345),
    )
    return tm.make_archive(tm.ATTRIBUTION_ARCHIVE_SCHEMA, capture,
                           {'before': empty_ring(), 'events': ring_text(ring.records)})


def observed_event_lines(count):
    return {
        '0': {'0x03400000 0x01400003 0x05400003': count},
        '1': {'0x03400000 0x01400003 0x03400003 0x05400000 0x05400003': count},
    }


def test_calibration_archive_round_trip():
    archive = calibration_archive()
    loaded = json.loads(json.dumps(archive))
    capture, before, events = tm.verify_archive(
        loaded, tm.CALIBRATION_ARCHIVE_SCHEMA, tm.CALIBRATION_SCHEMA)
    result = tm.analyze_calibration(capture, before, events)
    assert result['jobs'] == 19
    assert result['event_lines'] == observed_event_lines(19)
    assert result['stats']['jobs'] == 36
    assert result['stats']['phase_busy_ns'] == {'off': 185175, 'on': 185175}
    assert result['clock']['min_hz'] < TICK_HZ < result['clock']['max_hz']
    assert result['lines_agree'] == {'first': 19, 'terminal': 19}
    suspend, wrap = result['gaps']['suspend'], result['gaps']['wrap']
    assert suspend['continuous'] is True
    assert suspend['wraps'] == [0]
    assert wrap['continuous'] is True
    assert wrap['wraps'] == [1]
    assert wrap['host_min_ns'] >= tm.GAP_NS
    assert 'stats_before' not in wrap['capture_state']


def test_physical_capture_across_long_shape_setup():
    root = Path(tm.__file__).parent
    trial = tm.parse_records(json.loads(
        (root / 'm1_tm_trial.json').read_text())['files']['events'])
    assert tm.event_line_distribution(trial) == observed_event_lines(15)
    cal = tm.analyze_calibration(*tm.verify_archive(
        json.loads((root / 'm1_tm_calibration.json').read_text()),
        tm.CALIBRATION_ARCHIVE_SCHEMA, tm.CALIBRATION_SCHEMA))
    assert cal['event_lines'] == observed_event_lines(19)
    assert cal['gaps']['suspend']['wraps'] == [0]
    assert cal['gaps']['wrap']['wraps'] == [1]
    result = tm.analyze_attribution(*tm.verify_archive(
        json.loads((root / 'm1_tm_attribution.json').read_text()),
        tm.ATTRIBUTION_ARCHIVE_SCHEMA, tm.ATTRIBUTION_SCHEMA))
    assert result['event_lines'] == observed_event_lines(16)
    assert result['lines_agree'] == {'first': 16, 'terminal': 16}
    clock = result['clock']
    assert clock['initial_interval']['ranges'][0]['samples'] == 4
    assert all(r['samples'] == 16 for r in clock['ranges'])
    assert cal['clock']['min_hz'] <= clock['min_hz'] <= clock['max_hz'] <= cal['clock']['max_hz']


def test_phase_intervals_follow_drain_order():
    ring = Ring()
    ring.add_job(BASE_NS)
    jobs = tm.parse_records(ring_text(ring.records))
    phases = tm.phase_spans(jobs[0])
    assert [(row['from_info'], row['to_info'], row['tick_span'])
            for row in phases[0]] == [
        (0x03400000, 0x01400003, 240), (0x01400003, 0x05400003, 720)]
    assert [(row['from_info'], row['to_info'], row['tick_span'])
            for row in phases[1]] == [
        (0x03400000, 0x01400003, 240), (0x01400003, 0x03400003, 240),
        (0x03400003, 0x05400000, 240), (0x05400000, 0x05400003, 240)]
    assert tm.phase_distribution(jobs) == [
        dict(line=0, from_info='0x01400003', to_info='0x05400003', count=1,
             tick_min=720, tick_median=720, tick_max=720),
        dict(line=0, from_info='0x03400000', to_info='0x01400003', count=1,
             tick_min=240, tick_median=240, tick_max=240),
        dict(line=1, from_info='0x01400003', to_info='0x03400003', count=1,
             tick_min=240, tick_median=240, tick_max=240),
        dict(line=1, from_info='0x03400000', to_info='0x01400003', count=1,
             tick_min=240, tick_median=240, tick_max=240),
        dict(line=1, from_info='0x03400003', to_info='0x05400000', count=1,
             tick_min=240, tick_median=240, tick_max=240),
        dict(line=1, from_info='0x05400000', to_info='0x05400003', count=1,
             tick_min=240, tick_median=240, tick_max=240)]


def test_attribution_archive_round_trip():
    archive = attribution_archive()
    loaded = json.loads(json.dumps(archive))
    capture, before, events = tm.verify_archive(
        loaded, tm.ATTRIBUTION_ARCHIVE_SCHEMA, tm.ATTRIBUTION_SCHEMA)
    result = tm.analyze_attribution(capture, before, events)
    assert result['jobs'] == 16
    assert result['event_lines'] == observed_event_lines(16)
    assert len(result['cases']) == 12
    assert len(result['tiles']) == 16
    assert result['stats']['jobs'] == 32
    assert result['clock']['min_hz'] < TICK_HZ < result['clock']['max_hz']
    assert result['lines_agree'] == {'first': 16, 'terminal': 16}
    assert all(row['ring']['spans'][0]['tick_span'] > 0 for row in result['tiles'])
    assert all(phase['count'] == 16 for phase in result['phases'])
    assert all(row['final_tick_span'] > 0 for row in result['tiles'])


def test_physical_final_phase_cost_per_mib_cliffs_at_64():
    root = Path(tm.__file__).parent
    result = tm.analyze_attribution(*tm.verify_archive(
        json.loads((root / 'm1_tm_attribution.json').read_text()),
        tm.ATTRIBUTION_ARCHIVE_SCHEMA, tm.ATTRIBUTION_SCHEMA))
    # The final drained interval carries the whole cost, and its cost per
    # MiB stays flat to 64 MiB then rises above it.
    for row in result['tiles']:
        mib = row['padded_weight_bytes'] / 2**20
        per_mib = row['final_tick_span'] / mib
        if mib <= 8:
            assert per_mib < 650
        elif mib == 64:
            assert 560 < per_mib < 600
        else:
            assert per_mib > 900


def test_sweep_analysis_uses_recorded_shapes():
    archive = attribution_archive(shapes=tm.SWEEP_SHAPES)
    capture, before, events = tm.verify_archive(
        json.loads(json.dumps(archive)), tm.ATTRIBUTION_ARCHIVE_SCHEMA,
        tm.ATTRIBUTION_SCHEMA)
    result = tm.analyze_sweep(capture, before, events)
    assert result['schema'] == 'freeane-m1-tm-sweep-analysis-v1'
    assert len(result['cases']) == len(tm.SWEEP_SHAPES) * tm.ATTRIBUTION_REPEATS * 2
    assert len(result['tiles']) == 34
    assert result['lines_agree'] == {'first': 34, 'terminal': 34}
    # The strict attribution entry point still pins the original matrix.
    with pytest.raises(ValueError, match='capture identity'):
        tm.analyze_attribution(capture, before, events)


@pytest.mark.parametrize('shapes, repeats, match', [
    (((8192, 4096), (8704, 4096)), 2, 'sweep shapes'),
    (((8192, 4096), (8192, 4096), (8704, 4096)), 2, 'sweep shapes'),
    (((8192, 4096), (8704, 4096), (8191, 4096)), 2, 'sweep shapes'),
    (((8192, 4096), (8704, 4096), (32768, 4096)), 2, 'sweep shapes'),
    (tm.SWEEP_SHAPES, 5, 'sweep repeats'),
])
def test_sweep_analysis_rejects_out_of_bounds(shapes, repeats, match):
    archive = attribution_archive(shapes=shapes, repeats=repeats)
    capture, before, events = tm.verify_archive(
        archive, tm.ATTRIBUTION_ARCHIVE_SCHEMA, tm.ATTRIBUTION_SCHEMA)
    with pytest.raises(ValueError, match=match):
        tm.analyze_sweep(capture, before, events)


def test_parse_records_accepts_pre_push_stale_event():
    ring = Ring()
    ring.ns = BASE_NS
    ring.add_job(BASE_NS)
    records = list(ring.records)
    # Move the stale event before P, as the kernel's pre-launch drain emits it.
    seq = records[:1] + [(1, BASE_NS + 3_000, 0x40, 4, 'S', 0, 0x03400000,
                          tick_at(BASE_NS + 3_000), 0)] + records[1:]
    jobs = tm.parse_records(ring_text(seq))
    assert len(jobs) == 1 and jobs[0]['stale'] == [
        dict(line=0, info=0x03400000, tick=tick_at(BASE_NS + 3_000), ns=BASE_NS + 3_000)]
    assert len(jobs[0]['first']) == 2 and len(jobs[0]['terminal']) == 2


def test_clock_discontinuity_is_reported_not_repaired():
    clock = dict(min_hz=23_990_000.0, max_hz=24_010_000.0)

    def job(start, tick):
        return dict(first={line: (start, start + 100, tick) for line in (0, 1)},
                    terminal={line: (start, start + 200, tick + 10) for line in (0, 1)})

    pre = job(1_000_000, 1000)
    post = job(1_001_000_000, 1000)  # reset tick one second later
    result = tm.analyze_gap(pre, post, clock)
    assert result['continuous'] is False
    assert result['wraps'] == []


@pytest.mark.parametrize('mutate,match', [
    (lambda a: a['files'].update(events=a['files']['events'] + '\n'), 'archive file digest'),
    (lambda a: a['capture']['suspend'].update(runtime_status_at_suspend='active'),
     'gap power state'),
    (lambda a: a['capture']['wrap'].update(idle_ns=tm.GAP_NS - 1), 'gap power state'),
    (lambda a: a['capture']['rounds'][0].update(order=['on', 'on']), 'round order'),
])
def test_calibration_validation_rejects_tampering(mutate, match):
    archive = calibration_archive()
    mutate(archive)
    if archive['schema'] == tm.CALIBRATION_ARCHIVE_SCHEMA:
        try:
            capture, before, events = tm.verify_archive(
                archive, tm.CALIBRATION_ARCHIVE_SCHEMA, tm.CALIBRATION_SCHEMA)
        except ValueError:
            assert match == 'archive file digest'
            return
    else:
        capture, before, events = (archive['capture'], archive['files']['before'],
                                   archive['files']['events'])
    with pytest.raises(ValueError, match=match):
        tm.analyze_calibration(capture, before, events)


@pytest.mark.parametrize('mutate,match', [
    (lambda a: a['capture']['cases'].pop(), 'incomplete attribution matrix'),
    (lambda a: (a['files'].update(events=empty_ring()),
                a['sha256'].update(events=sha256(empty_ring().encode()).hexdigest())),
     'attribution ring job count'),
    (lambda a: a['capture']['libraries'].pop('capped'), 'runtime set'),
])
def test_attribution_validation_rejects_tampering(mutate, match):
    archive = attribution_archive()
    mutate(archive)
    with pytest.raises(ValueError, match=match):
        capture, before, events = tm.verify_archive(
            archive, tm.ATTRIBUTION_ARCHIVE_SCHEMA, tm.ATTRIBUTION_SCHEMA)
        tm.analyze_attribution(capture, before, events)


def test_parse_helpers_reject_bad_input():
    with pytest.raises(ValueError, match='bad ane_stats'):
        tm.parse_stats('busy_ns 1\njobs 2\nin_flight 0\njunk 4\n')
    ring = Ring()
    ring.add_job(BASE_NS)
    with pytest.raises(ValueError, match='incomplete job'):
        tm.parse_records(ring_text(ring.records[:-1]))
