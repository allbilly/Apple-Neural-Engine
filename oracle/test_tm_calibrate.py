from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import pytest
import numpy as np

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

    def add_job(self, base, extra_ns=0):
        self.id += 1
        nid, tasks = 0x40, 4
        first = tick_at(base + 10_000)
        terminal = tick_at(base + 50_000 + extra_ns)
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


def tile(col, n, k, inner=0):
    return dict(col=col, inner=inner, n=n, k=k, pitch_n=n, pitch_k=k, split=0,
                padded_weight_bytes=n * k * 2, weight_buffer_bytes=n * k * 2)


def plan_for(label, n, k):
    width = tm.cap_width(k)
    widths = [n] if label != 'capped' or n <= width else [width, n - width]
    tiles, col = [], 0
    for tile_width in widths:
        tiles.append(tile(col, tile_width, k))
        col += tile_width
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
                        warmups=tm.ATTRIBUTION_WARMUPS,
                        runtimes=tm.ATTRIBUTION_RUNTIMES,
                        input_modes=('default',), schedule=None):
    ring = Ring()
    cases = []
    total_jobs = 0
    shapes = tuple(tuple(shape) for shape in shapes)
    slots = tm.capture_slots(shapes, repeats,
                             None if schedule is None else tuple(schedule))
    for n, k, iteration in slots:
        plans = {label: plan_for(label, n, k) for label in runtimes}
        order = (runtimes if iteration % 2 == 0
                 else tuple(reversed(runtimes)))
        for label in order:
            plan = plans[label]
            count = plan['tile_count']
            for mode in input_modes:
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
                    input=mode, storage_MiB=2 * n * k / 2**20,
                    plan=deepcopy(plan), call=call,
                    warmup_submissions=count, output_verified=True,
                    output_sha256=sha256(mode.encode()).hexdigest(),
                ))
    assert len(ring.records) <= tm.TM_SLOTS, 'test archive exceeds the physical ring'
    capture = dict(
        schema=tm.ATTRIBUTION_SCHEMA, kernel='test-kernel', device='apple,t8103',
        driver_build_id=tm.T6_BUILD_ID, profile_submit='enabled', poll_sleep_us=1,
        libraries={label: dict(library_sha256=tm.RUNTIME_LIBRARIES[label][1])
                   for label in runtimes},
        shapes=[list(shape) for shape in shapes],
        repeats=repeats, warmups=warmups, input_modes=list(input_modes),
        cases=cases, stats_before=stats_text(0, 0),
        stats_after=stats_text(total_jobs, total_jobs * 12_345),
    )
    if schedule is not None:
        capture['schedule'] = [list(shape) for shape in schedule]
    return tm.make_archive(tm.ATTRIBUTION_ARCHIVE_SCHEMA, capture,
                           {'before': empty_ring(), 'events': ring_text(ring.records)})


def reuse_archive():
    ring = Ring()
    cases = []
    plan = plan_for('matched-uncapped', *tm.REUSE_SHAPE)
    for iteration in range(tm.REUSE_REPEATS):
        order = (('single', 'alternating') if iteration % 2 == 0
                 else ('alternating', 'single'))
        for mode in order:
            ring.ns += 100_000
            start = ring.ns
            ring.add_job(start, extra_ns=0 if mode == 'single' else 6_000)
            end = start + 100_000
            ring.ns = end + 100_000
            cases.append(dict(
                mode=mode, iteration=iteration, warmup_submissions=1,
                output_sha256='d' * 64,
                call=dict(run_ns=2000, submissions=1, profile=[profile_record()],
                          host_start_ns=start, host_end_ns=end)))
    jobs = len(cases) * 2
    capture = dict(
        schema=tm.REUSE_SCHEMA, kernel='test-kernel', device='apple,t8103',
        driver_build_id=tm.T6_BUILD_ID, profile_submit='enabled', poll_sleep_us=1,
        shape=list(tm.REUSE_SHAPE), repeats=tm.REUSE_REPEATS,
        warmups=tm.REUSE_WARMUPS, modes=['single', 'alternating'],
        library_sha256=tm.RUNTIME_LIBRARIES['matched-uncapped'][1],
        plan=plan, cases=cases, stats_before=stats_text(0, 0),
        stats_after=stats_text(jobs, jobs * 12_345))
    return tm.make_archive(tm.REUSE_ARCHIVE_SCHEMA, capture,
                           {'before': empty_ring(), 'events': ring_text(ring.records)})


def composition_extras():
    return {'whole': (20_000,), '64+8': (8_000, 1_000),
            '36+36': (6_000, 6_000), '4x18': (2_000,) * 4}


def composition_archive():
    ring = Ring()
    cases = []
    extras = composition_extras()
    for iteration in range(tm.COMPOSITION_REPEATS):
        rotation = iteration % len(tm.COMPOSITION_CONFIGS)
        order = tm.COMPOSITION_CONFIGS[rotation:] + tm.COMPOSITION_CONFIGS[:rotation]
        for name, widths in order:
            for part, width in enumerate(widths):
                ring.ns += 100_000
                start = ring.ns
                ring.add_job(start, extra_ns=extras[name][part])
                end = start + 100_000
                ring.ns = end + 100_000
                cases.append(dict(
                    config=name, iteration=iteration, part=part, width=width,
                    plan=plan_for('matched-uncapped', width, tm.COMPOSITION_SHAPE[1]),
                    warmup_submissions=1, output_sha256='e' * 64,
                    call=dict(run_ns=2000, submissions=1,
                              profile=[profile_record()],
                              host_start_ns=start, host_end_ns=end)))
    jobs = len(cases) * 2
    capture = dict(
        schema=tm.COMPOSITION_SCHEMA, kernel='test-kernel', device='apple,t8103',
        driver_build_id=tm.T6_BUILD_ID, profile_submit='enabled', poll_sleep_us=1,
        shape=list(tm.COMPOSITION_SHAPE), repeats=tm.COMPOSITION_REPEATS,
        warmups=tm.COMPOSITION_WARMUPS,
        configs=[[name, list(widths)] for name, widths in tm.COMPOSITION_CONFIGS],
        library_sha256=tm.RUNTIME_LIBRARIES['matched-uncapped'][1],
        cases=cases, stats_before=stats_text(0, 0),
        stats_after=stats_text(jobs, jobs * 12_345))
    return tm.make_archive(tm.COMPOSITION_ARCHIVE_SCHEMA, capture,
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


def test_telemetry_join():
    result = tm.analyze_attribution(*tm.verify_archive(
        attribution_archive(), tm.ATTRIBUTION_ARCHIVE_SCHEMA, tm.ATTRIBUTION_SCHEMA))
    samples = [dict(id=t['ring']['id'], ns=t['finish_ns'], raw={'test': i},
                    overflow=False, reset=False)
               for i, t in enumerate(result['tiles'])]
    stream = dict(events_sha256=result['events_sha256'], lost=0, samples=samples[::-1])
    joined = tm.join_telemetry(result, stream)
    assert [t['telemetry'] for t in joined] == samples
    assert any(t['col'] > 0 for t in joined)
    assert all(t['final_tick_span'] > 0 for t in joined)
    for change in [dict(lost=1), dict(events_sha256='bad'), dict(samples=samples[1:])]:
        with pytest.raises(ValueError):
            tm.join_telemetry(result, stream | change)
    for change in [dict(id=2), dict(id=100), dict(ns=0), dict(reset=True),
                   dict(overflow=True), dict(read_error=True),
                   dict(raw={'other': 1}), dict(raw={'test': -1}),
                   dict(raw={'test': 1 << 64})]:
        with pytest.raises(ValueError):
            tm.join_telemetry(result, stream | dict(samples=[samples[0] | change, *samples[1:]]))
    result['tiles'][0]['ring']['lines_agree_terminal'] = False
    with pytest.raises(ValueError, match='IRQ disagreement'):
        tm.join_telemetry(result, stream)


PERF_NAMES = tm.PERF_NAMES


def chex(value):
    return f'{value:#x}' if value else '0'


def perf_dump(samples, capacity, head, lost):
    lines = [f'# captured={head} lost={lost} capacity={capacity} head={head}']
    for sample in samples:
        paired = sample.get('paired', True)
        lines.append(f"sample {sample['seq']} id {sample['id']} ns {sample['ns']} "
                     f"mask {chex(sample['mask'])} status {chex(sample['status'])} "
                     f"paired {int(paired)}")
        for index, name in enumerate(PERF_NAMES):
            if sample['mask'] >> index & 1:
                lines.append(f"s{index} {name} "
                             f"{sample.get('start', {}).get(name, 0):x}")
                if paired:
                    lines.append(f"d{index} {name} {sample['values'][name]:x}")
    return '\n'.join(lines) + '\n'


def tile_dump(result):
    samples = [dict(seq=i, id=tile['ring']['id'], ns=tile['finish_ns'], mask=0x3ff,
                    status=0, values={name: d + 1
                                      for d, name in enumerate(PERF_NAMES)})
               for i, tile in enumerate(result['tiles'])]
    return perf_dump(samples, 64, len(samples), 0)


def test_perf_dump_round_trip():
    result = tm.analyze_attribution(*tm.verify_archive(
        attribution_archive(), tm.ATTRIBUTION_ARCHIVE_SCHEMA, tm.ATTRIBUTION_SCHEMA))
    parsed = tm.parse_perf_dump(tile_dump(result), events_sha256=result['events_sha256'])
    assert parsed['head'] == parsed['captured'] == len(result['tiles'])
    assert parsed['lost'] == 0 and len(parsed['samples']) == len(result['tiles'])
    assert parsed['events_sha256'] == result['events_sha256']
    sample = parsed['samples'][3]
    assert sample['raw'] == {name: d + 1 for d, name in enumerate(PERF_NAMES)}
    assert sample['start'] == {name: 0 for name in PERF_NAMES}
    assert sample['delta'] == sample['raw']
    assert sample['paired'] and not sample['unverified'] and not sample['read_error']
    joined = tm.join_telemetry(result, parsed)
    assert [row['telemetry']['raw'] for row in joined] == \
        [sample['raw'] for sample in parsed['samples']]


def test_perf_dump_delta_and_unverified():
    result = tm.analyze_attribution(*tm.verify_archive(
        attribution_archive(), tm.ATTRIBUTION_ARCHIVE_SCHEMA, tm.ATTRIBUTION_SCHEMA))
    dump = tile_dump(result).replace('status 0 paired', 'status 0x8 paired', 1)
    sample = tm.parse_perf_dump(dump)['samples'][0]
    assert sample['unverified'] and sample['delta'] == sample['raw']
    # A read error suppresses the delta even when values increased.
    dump = tile_dump(result).replace('status 0 paired', 'status 0x4 paired', 1)
    sample = tm.parse_perf_dump(dump)['samples'][0]
    assert sample['read_error'] and sample['delta'] is None
    # A decreasing value is an ambiguous wrap, not a negative delta.
    dump = tile_dump(result).replace('s0 ANE_NE_NOMINAL_CYCLES 0',
                                     's0 ANE_NE_NOMINAL_CYCLES 2', 1)
    assert tm.parse_perf_dump(dump)['samples'][0]['delta'] is None
    # An unpaired sample has no end values and cannot be joined.
    unpaired = [dict(seq=i, id=tile['ring']['id'], ns=tile['finish_ns'],
                     mask=0x3ff, status=0, paired=False, values={})
                for i, tile in enumerate(result['tiles'])]
    parsed = tm.parse_perf_dump(perf_dump(unpaired, len(unpaired), len(unpaired), 0))
    assert all(sample['paired'] is False for sample in parsed['samples'])
    with pytest.raises(ValueError):
        tm.join_telemetry(result, parsed | {'events_sha256': result['events_sha256']})
    with pytest.raises(ValueError):
        tm.parse_perf_dump(tile_dump(result), events_sha256='g' * 64)


def pair_dump(pairs, mask=None, status=0, config=None):
    mask = mask if mask is not None else sum(1 << index for index in pairs)
    lines = [f'# mask={mask:#x} status={status:#x}']
    if config is not None:
        lines.append(f'cfg ANE_PERF_CONFIG {config:x}')
    for index, (first, second) in pairs.items():
        name = PERF_NAMES[index]
        lines += [f'a{index} {name} {first:x}', f'b{index} {name} {second:x}']
    return '\n'.join(lines) + '\n'


@pytest.mark.parametrize('config', [0, 0xfff, 0x00000fff00000fff])
def test_perf_config_only(config):
    # Kernel %#x prints a bare zero. Parsing config never authorizes a read.
    text = f'# mask=0 status=0x8\ncfg ANE_PERF_CONFIG {config:x}\n'
    parsed = tm.parse_perf_pair(text)
    assert parsed['config'] == config and parsed['unverified']
    assert parsed['mask'] == 0 and parsed['counters'] == {}
    with pytest.raises(ValueError, match='pair identity'):
        tm.parse_perf_pair(text + 'a0 ANE_NE_NOMINAL_CYCLES 1\n')


@pytest.mark.parametrize('extra_mib', [0, 16])
def test_perf_weight_controls(extra_mib):
    """Synthetic cumulative counts only. Check tile accounting, not Linux units."""
    shapes = ((8192, 4096), (1024, 4096), (9216, 4096))
    result = tm.analyze_attribution(*tm.verify_archive(
        attribution_archive(shapes=shapes), tm.ATTRIBUTION_ARCHIVE_SCHEMA,
        tm.ATTRIBUTION_SCHEMA), shapes=shapes)
    assert result['jobs'] == 14 <= tm.MAX_RECORDED_JOBS
    name = PERF_NAMES[8]
    assert name == 'ANE_DMA_READ_BYTES'
    samples = []
    counter = 1 << 33
    for i, row in enumerate(result['tiles']):
        whole = row['runtime'] == 'matched-uncapped' and row['n'] == 9216
        amount = row['padded_weight_bytes'] + (extra_mib << 20 if whole else 0)
        end = counter + amount // 64
        samples.append(dict(seq=i, id=row['ring']['id'], ns=row['finish_ns'],
                            mask=0x100, status=8, start={name: counter},
                            values={name: end}))
        counter = end + 17  # Between-job increments must stay out of each tile.
    dump = perf_dump(samples, 64, len(samples), 0)
    joined = tm.join_telemetry(result, tm.parse_perf_dump(dump, result['events_sha256']))
    assert all(t['telemetry']['unverified'] for t in joined)
    for iteration in range(2):
        def counts(runtime, n):
            return [(t['col'], t['telemetry']['delta'][name] * 64)
                    for t in joined if (t['iteration'], t['runtime'], t['n']) ==
                    (iteration, runtime, n)]

        base, = counts('matched-uncapped', 8192)
        tail, = counts('matched-uncapped', 1024)
        whole, = counts('matched-uncapped', 9216)
        split = counts('capped', 9216)
        assert split == [base, (8192, tail[1])] == [(0, 64 << 20), (8192, 8 << 20)]
        assert whole[1] - sum(value for _, value in split) == extra_mib << 20


def test_perf_pair_verdicts():
    parsed = tm.parse_perf_pair(pair_dump({0: (5, 5), 1: (7, 0)},
                                         config=0x00000fff00000fff))
    assert parsed['counters'][PERF_NAMES[0]]['verdict'] == 'persistent'
    assert parsed['counters'][PERF_NAMES[1]]['verdict'] == 'clears'
    assert parsed['config'] == 0x00000fff00000fff
    assert not parsed['unverified'] and not parsed['read_error']
    parsed = tm.parse_perf_pair(pair_dump({0: (0, 0)}))
    assert parsed['counters'][PERF_NAMES[0]]['verdict'] == 'inconclusive'
    assert parsed['config'] is None
    parsed = tm.parse_perf_pair(pair_dump({0: (9, 3)}, status=0x8))
    assert parsed['counters'][PERF_NAMES[0]]['verdict'] == 'changed'
    assert parsed['unverified']


def test_perf_pair_rejects():
    good = pair_dump({0: (5, 5)}, config=0xfff)
    bad = [good.replace('a0 ANE_NE_NOMINAL_CYCLES', 'a0 ANE_DMA_READ_BYTES', 1),
           good.replace('b0 ANE_NE_NOMINAL_CYCLES', 'a0 ANE_NE_NOMINAL_CYCLES', 1),
           good.replace('b0 ANE_NE_NOMINAL_CYCLES 5\n', ''),
           good.replace('a0 ANE_NE_NOMINAL_CYCLES 5',
                        'a0 ANE_NE_NOMINAL_CYCLES 10000000000000000', 1),
           good.replace('mask=0x1', 'mask=0x400'),
           good.replace('status=0x0', 'status=0x10'),
           good.replace('cfg ANE_PERF_CONFIG fff', 'cfg ANE_PERF_CONFIG'),
           good.replace('cfg ANE_PERF_CONFIG fff', 'cfg ANE_PERF_CTRL fff'),
           good.replace('cfg ANE_PERF_CONFIG fff',
                        'cfg ANE_PERF_CONFIG fff\ncfg ANE_PERF_CONFIG fff'),
           good.replace('cfg ANE_PERF_CONFIG fff',
                        'cfg ANE_PERF_CONFIG 10000000000000000'),
           good + 'b0 ANE_NE_NOMINAL_CYCLES 5\n']
    for dump in bad:
        with pytest.raises(ValueError):
            tm.parse_perf_pair(dump)


def test_perf_dump_later_ring_window():
    values = {name: 7 for name in PERF_NAMES[:2]}
    samples = [dict(seq=1, id=5, ns=10, mask=0x3, status=3, values=values),
               dict(seq=2, id=6, ns=20, mask=0x3, status=0, values=values)]
    parsed = tm.parse_perf_dump(perf_dump(samples, 2, 3, 1))
    assert parsed['lost'] == 3 - 2 and [s['id'] for s in parsed['samples']] == [5, 6]
    assert parsed['samples'][0]['reset'] and parsed['samples'][0]['overflow']


def test_perf_dump_rejects():
    result = tm.analyze_attribution(*tm.verify_archive(
        attribution_archive(), tm.ATTRIBUTION_ARCHIVE_SCHEMA, tm.ATTRIBUTION_SCHEMA))
    good = tile_dump(result)
    bad = [good.splitlines()[0] + '\n',  # no samples
           good.replace('head=16', 'head=17'),
           good.replace('lost=0', 'lost=1'),
           good.replace('mask 0x3ff', 'mask 0x400', 1),
           good.replace('status 0 paired', 'status 0x10 paired', 1),
           good.replace('d0 ANE_NE_NOMINAL_CYCLES', 'd10 ANE_NE_NOMINAL_CYCLES', 1),
           good.replace('d0 ANE_NE_NOMINAL_CYCLES', 'd0 ANE_DMA_READ_BYTES', 1),
           good.replace('d0 ANE_NE_NOMINAL_CYCLES 1', 'd0 ANE_NE_NOMINAL_CYCLES 1 2', 1),
           good.replace('d0 ANE_NE_NOMINAL_CYCLES 1', 'd0 ANE_NE_NOMINAL_CYCLES 10000000000000000', 1),
           good.replace('d0 ANE_NE_NOMINAL_CYCLES 1', 'd0 ANE_NE_NOMINAL_CYCLES 1\nd0 ANE_NE_NOMINAL_CYCLES 2', 1),
           good.replace('s0 ANE_NE_NOMINAL_CYCLES 0\n', '', 1),
           good.replace('paired 1', 'paired 0', 1),
           good.replace('sample 1 id', 'sample 0 id', 1),
           good.replace('sample 0 id 1', 'sample 0 id 0', 1),
           good.replace('id 2 ns', 'id 1 ns', 1)]
    for dump in bad:
        with pytest.raises(ValueError):
            tm.parse_perf_dump(dump)


@pytest.mark.parametrize('family', ['discovery', 'holdout'])
def test_batch_e_offline_join(family):
    from silicon import t6_batch_e as batch

    plans = {key: plan_for(c['runtime'], c['n'], c['k'])
             for key, c in batch.controls.plan()['cases'].items()}
    specs = batch.calls(family, plans)
    assert len(specs) == 18
    capture = dict(schema=batch.CAPTURE, family=family, kernel='synthetic', device='apple,t8103',
                   stats=True, perf_snapshot=True, perf_mask=0x100, driver_build_id='a'*40,
                   profile_submit='enabled', poll_sleep_us=1, warmups=1,
                   libraries={r: dict(library_sha256=tm.RUNTIME_LIBRARIES[r][1])
                              for r in tm.ATTRIBUTION_RUNTIMES},
                   cases=[dict(spec=s) for s in specs])
    module = 'b'*64
    reviewed = batch.manifest(capture, module)
    files = dict(before=empty_ring(), perf_before=perf_dump([], 64, 0, 0))
    assert batch.preflight(capture, reviewed, module, **files) == 22
    ring, samples = Ring(), []
    for entry in capture['cases']:
        spec = entry['spec']
        count = len(spec['submissions'])
        start = ring.ns
        for _ in range(count):
            ring.add_job(ring.ns)
            samples.append(dict(seq=len(samples), id=ring.id, ns=ring.ns + 80_000,
                                mask=0x100, status=8, values={PERF_NAMES[8]: ring.id*10}))
            ring.ns += 100_000
        entry.update(warmup_submissions=count, output_verified=True,
                     output_sha256=spec['fixture']['output'],
                     call=dict(host_start_ns=start, host_end_ns=ring.ns, submissions=count,
                               run_ns=ring.ns-start, profile=[profile_record() for _ in range(count)]))
        ring.ns += 200_000
    capture.update(stats_before=stats_text(0, 0), stats_after=stats_text(44, 44000))
    files.update(events=ring_text(ring.records), perf_after=perf_dump(samples, 64, 22, 0))
    archive = tm.make_archive(batch.ARCHIVE, capture, files)
    receipt = tm._digest(archive)
    result = batch.analyze(archive, reviewed, module, receipt)
    assert not result['calibrated'] and result['jobs'] == 22
    for t in result['tiles']:
        assert t['telemetry']['raw'][PERF_NAMES[8]] == t['job_id']*10
        assert t['telemetry']['unverified']
    split, rows = [[t['identity'] for t in result['tiles'] if t['identity']['case'] == key]
                   for key in ('S', 'C')]
    assert [(s['runtime'], s['col'], s['width']) for s in split] == [
        ('capped', 0, 8192), ('capped', 8192, 1024)]*2
    assert [(s['runtime'], s['row'], s['rows'], s['tile']) for s in rows] == [
        ('matched-uncapped', 0, 32, 0), ('matched-uncapped', 32, 4, 0)]*2
    for index in (4, 6):
        wrong = deepcopy(archive)
        wrong['capture']['cases'][index]['spec']['submissions'].reverse()
        with pytest.raises(ValueError, match='schedule'):
            batch.analyze(wrong, reviewed, module, tm._digest(wrong))
    with pytest.raises(ValueError, match='manifest'):
        batch.analyze(archive, reviewed, 'c'*64, receipt)
    samples[5]['id'], samples[7]['id'] = samples[7]['id'], samples[5]['id']
    files['perf_after'] = perf_dump(samples, 64, 22, 0)
    mixed = tm.make_archive(batch.ARCHIVE, capture, files)
    with pytest.raises(ValueError, match='receipt'):
        batch.analyze(mixed, reviewed, module, receipt)
    with pytest.raises(ValueError, match='outside submission|sample id'):
        batch.analyze(mixed, reviewed, module, tm._digest(mixed))


@pytest.mark.parametrize('a,b,verdict', [
    (0, 131072, 'increase'), (12, 15, 'increase'), (0, 0, 'both-zero'),
    (5, 5, 'equal-nonzero'), (5, 0, 'decrease'), (10, 3, 'decrease')])
def test_dma_probe(a, b, verdict):
    from silicon import t6_probe as probe

    ring = Ring()
    ring.add_job(BASE_NS)
    events = ring_text(ring.records)
    sample = dict(seq=0, id=1, ns=BASE_NS + 80_000, mask=0x100, status=8,
                  start={probe.DMA: a}, values={probe.DMA: b})

    def score(record, start=BASE_NS + 2000, output=probe.OUTPUT):
        return probe.score(events, perf_dump([record], 64, 1, 0), start, output)

    assert score(sample) == dict(start=a, end=b, verdict=verdict, prediction_met=b > a, stop=True)
    for change in [dict(status=0), dict(status=9), dict(status=10), dict(status=12),
                   dict(ns=BASE_NS + 40_000), dict(id=2), dict(paired=False),
                   dict(values={probe.DMA: 2**64-1}), dict(mask=1, values={PERF_NAMES[0]: 5})]:
        with pytest.raises(ValueError):
            score(dict(sample, **change))
    with pytest.raises(ValueError, match='timing'):
        score(sample, start=BASE_NS + 6000)
    with pytest.raises(ValueError, match='output'):
        score(sample, output='0'*64)


def test_perf_archive_join():
    archive = attribution_archive()
    capture, before, events = tm.verify_archive(
        archive, tm.ATTRIBUTION_ARCHIVE_SCHEMA, tm.ATTRIBUTION_SCHEMA)
    result = tm.analyze_attribution(capture, before, events)
    archive['files'].update(perf_before='# captured=0 lost=0 capacity=64 head=0\n',
                            perf_after=tile_dump(result))
    archive['sha256'] = {name: sha256(text.encode()).hexdigest()
                         for name, text in archive['files'].items()}
    receipt = tm._digest(archive)
    joined = tm.join_perf_archive(result, archive, receipt)
    assert len(joined) == len(result['tiles'])
    assert all(t['telemetry']['paired'] for t in joined)
    for name, value, error in [
            ('events', 'unrelated TM text\n', 'wrong TM trace'),
            ('perf_after', tile_dump(result).replace('status 0 paired',
                                                     'status 0x8 paired', 1),
             'capture receipt')]:
        mixed = deepcopy(archive)
        mixed['files'][name] = value
        mixed['sha256'][name] = sha256(value.encode()).hexdigest()
        with pytest.raises(ValueError, match=error):
            tm.join_perf_archive(result, mixed, receipt)
    stale = json.loads(json.dumps(archive))
    stale['files']['perf_before'] = tile_dump(result)
    stale['sha256']['perf_before'] = sha256(
        stale['files']['perf_before'].encode()).hexdigest()
    with pytest.raises(ValueError, match='unmatched pre-run'):
        tm.join_perf_archive(result, stale, tm._digest(stale))
    tampered = json.loads(json.dumps(archive))
    tampered['files']['perf_after'] = tile_dump(result).replace(
        'status 0 paired', 'status 0x8 paired', 1)
    with pytest.raises(ValueError, match='archive file digest'):
        tm.join_perf_archive(result, tampered, receipt)


def test_trial_manifest():
    capture, _, _ = tm.verify_archive(
        attribution_archive(), tm.ATTRIBUTION_ARCHIVE_SCHEMA, tm.ATTRIBUTION_SCHEMA)
    capture.update(stats=True, perf_mask=1023, perf_snapshot=True)
    module = 'a' * 64
    manifest = tm.trial_manifest(capture, module)
    assert manifest['schema'] == tm.TRIAL_MANIFEST_SCHEMA
    assert tm.verify_trial_manifest(json.loads(json.dumps(manifest)),
                                    capture, module) == manifest
    for key, value in [('driver_build_id', '0' * 40), ('module_sha256', 'b' * 64),
                       ('kernel', 'other'), ('profile_submit', 'disabled'),
                       ('poll_sleep_us', 0), ('libraries', {}),
                       ('shapes', [[1, 1]]), ('repeats', 3), ('warmups', 0),
                       ('input_modes', []), ('plan_sha256', 'c' * 64),
                       ('stats', 1), ('perf_mask', 256), ('perf_snapshot', False),
                       ('schedule', capture['shapes'])]:
        with pytest.raises(ValueError):
            tm.verify_trial_manifest(manifest | {key: value}, capture, module)
    with pytest.raises(ValueError):
        tm.verify_trial_manifest(manifest | {'extra': 1}, capture, module)
    with pytest.raises(ValueError, match='trial module hash'):
        tm.verify_trial_manifest(manifest, capture, 'b' * 63)
    with pytest.raises(ValueError, match='trial module hash'):
        tm.trial_manifest(capture, None)


def test_trial_analysis_entry_point():
    archive = attribution_archive()
    capture, before, events = tm.verify_archive(
        archive, tm.ATTRIBUTION_ARCHIVE_SCHEMA, tm.ATTRIBUTION_SCHEMA)
    capture.update(stats=True, perf_mask=1023, perf_snapshot=True)
    module = 'a' * 64
    manifest = tm.trial_manifest(capture, module)
    result = tm.analyze_trial(capture, before, events, manifest, module)
    assert result['schema'] == tm.TRIAL_ANALYSIS_SCHEMA
    assert result['trial_manifest_sha256'] == sha256(json.dumps(
        manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    joined = tm.join_telemetry(result, tm.parse_perf_dump(
        tile_dump(result), result['events_sha256']))
    assert len(joined) == len(result['tiles'])
    with pytest.raises(ValueError, match='trial manifest module_sha256'):
        tm.analyze_trial(capture, before, events, manifest, 'b' * 64)
    with pytest.raises(ValueError, match='trial manifest kernel'):
        tm.analyze_trial(capture, before, events,
                         manifest | {'kernel': 'other'}, module)
    # Another build ID is accepted only through an exact manifest; the
    # historical entry point keeps its pin.
    other = dict(capture, driver_build_id='f' * 40)
    with pytest.raises(ValueError, match='capture identity'):
        tm.analyze_attribution(other, before, events)
    with pytest.raises(ValueError, match='capture identity'):
        tm.analyze_sweep(other, before, events)
    with pytest.raises(TypeError):
        tm.analyze_attribution(other, before, events, expected_build_id='f' * 40)
    tm.analyze_trial(other, before, events, tm.trial_manifest(other, module), module)


def test_trial_smoke_prefix():
    original = attribution_archive()
    capture, _, events = tm.verify_archive(
        original, tm.ATTRIBUTION_ARCHIVE_SCHEMA, tm.ATTRIBUTION_SCHEMA)
    capture.update(stats=True, perf_mask=1023, perf_snapshot=True)
    module = 'a' * 64
    manifest = tm.trial_manifest(capture, module)
    smoke = Ring()
    smoke.add_job(BASE_NS - 200_000)
    before = ring_text(smoke.records)
    for line in events.splitlines()[2:]:
        _, job, ns, nid, tasks, kind, *fields = line.split()
        smoke.records.append((int(job)+1, int(ns), int(nid), int(tasks), kind,
                              *map(int, fields)))
    events = ring_text(smoke.records)
    tiles = [dict(ring=dict(id=j['id']), finish_ns=j['f_ns'])
             for j in tm.parse_records(events)]
    files = dict(before=before, events=events, perf_before=tile_dump(dict(tiles=tiles[:1])),
                 perf_after=tile_dump(dict(tiles=tiles)))
    archive = tm.make_archive(tm.ATTRIBUTION_ARCHIVE_SCHEMA, capture, files)
    result = tm.analyze_trial_archive(archive, manifest, module, tm._digest(archive))
    assert result['tiles'][0]['ring']['id'] == 2
    assert len(result['tiles']) == len(tiles) - 1
    assert result['predictions'] and not any(p['within_range'] for p in result['predictions'])
    with pytest.raises(ValueError, match='remaining TM capacity'):
        tm._check_prefix(before, files['perf_before'], tm.MAX_RECORDED_JOBS)
    for key, changed, error in [
            ('before', before.replace('999801000', '999801001'), 'TM prefix changed'),
            ('perf_after', files['perf_after'].replace('status 0 ', 'status 8 ', 1),
             'counter prefix changed')]:
        bad = tm.make_archive(tm.ATTRIBUTION_ARCHIVE_SCHEMA, capture, files | {key: changed})
        with pytest.raises(ValueError, match=error):
            tm.analyze_trial_archive(bad, manifest, module, tm._digest(bad))


@pytest.mark.parametrize('fault', ['plan', 'order', 'mask', 'stats', 'snapshot',
                                   'artifact', 'build', 'busy', 'kernel', 'historical', None])
def test_capture_preflight(monkeypatch, tmp_path, fault):
    original = attribution_archive()
    capture, before, events = tm.verify_archive(
        original, tm.ATTRIBUTION_ARCHIVE_SCHEMA, tm.ATTRIBUTION_SCHEMA)
    result = tm.analyze_attribution(capture, before, events)
    capture.update(stats=True, perf_snapshot=True, perf_mask=1023)
    module = tmp_path / 'ane.ko'
    module.write_bytes(b'trial')
    digest = tm.file_sha256(module)
    manifest = tm.trial_manifest(capture, digest)
    receipt = tmp_path / 'receipt'
    calls = []

    class Runtime:
        def __init__(self, label, *args):
            self.label = label

        def describe(self):
            return capture['libraries'][self.label]

        def open(self):
            pass

        def close(self):
            pass

        def prepare(self, n, k, weights):
            return plan_for(self.label, n, k)

        def plan_info(self, plan, n, k):
            return plan

        def free_plan(self, plan):
            pass

    def run(*args):
        case = capture['cases'][len(calls) // 2]
        calls.append(case)
        return case['call']

    class Reads:
        def __init__(self, *values):
            self.values = iter(values)

        def read_text(self):
            return next(self.values)

    monkeypatch.setattr(tm, 'Runtime', Runtime)
    monkeypatch.setattr(tm, 'PARAMS', tmp_path)
    monkeypatch.setattr(tm, 'RING', Reads(before, events))
    monkeypatch.setattr(tm, 'PERF_RING', Reads(*([] if fault == 'historical' else
                                              [perf_dump([], 64, 0, 0), tile_dump(result)])))
    stats = capture['stats_before'].replace('in_flight 0', 'in_flight 1') if fault == 'busy' else capture['stats_before']
    monkeypatch.setattr(tm, 'STATS', Reads(stats, capture['stats_after']))
    monkeypatch.setattr(tm, 'host_state', lambda _: dict(
        module_build_id=tm.T6_BUILD_ID, profile_submit='enabled', poll_sleep_us=1,
        profile_events_parameter=True, ane_stats_attribute=True))
    monkeypatch.setattr(tm.platform, 'release', lambda: 'test-kernel')
    monkeypatch.setattr(tm, 'call_runtime', run)
    monkeypatch.setattr(tm, 'vectors', lambda n, k: (None, None, np.zeros(1)))
    hashes = {tm.REPO / path: h for path, h in tm.RUNTIME_LIBRARIES.values()}
    hashes[module] = digest
    monkeypatch.setattr(tm, 'file_sha256', hashes.__getitem__)
    monkeypatch.setattr(tm.subprocess, 'check_output', lambda *args, **kw:
                        'Build ID: ' + ('f'*40 if fault == 'build' else tm.T6_BUILD_ID))
    for key, value in dict(profile_events=1, stats=int(fault != 'stats'),
                           perf_snapshot=int(fault != 'snapshot'),
                           perf_mask=256 if fault == 'mask' else 1023).items():
        (tmp_path / key).write_text(str(value))
    if fault == 'historical':
        assert set(tm.capture_attribution()['files']) == {'before', 'events'}
        return
    if fault == 'artifact':
        hashes[module] = 'b' * 64
    if fault == 'plan':
        manifest['plan_sha256'] = 'a' * 64
    if fault == 'order':
        capture['cases'].reverse()
        manifest = tm.trial_manifest(capture, digest)
    if fault == 'kernel':
        manifest['kernel'] = 'wrong'
    options = dict(trial_manifest=manifest, module_path=module,
                   module_sha256=digest, receipt_path=receipt)
    if fault:
        with pytest.raises(ValueError):
            tm.capture_attribution(**options)
        assert not calls and not receipt.exists()
    else:
        archive = tm.capture_attribution(**options)
        assert len(calls) == 2 * len(capture['cases'])
        assert tm.analyze_trial_archive(archive, manifest, digest,
                                        receipt.read_text().strip())['jobs'] == 16
    assert tm.bool_parameter(tmp_path / 'profile_events') == 1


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
    archive = attribution_archive(shapes=tm.SWEEP_SHAPES, runtimes=tm.SWEEP_RUNTIMES)
    capture, before, events = tm.verify_archive(
        json.loads(json.dumps(archive)), tm.ATTRIBUTION_ARCHIVE_SCHEMA,
        tm.ATTRIBUTION_SCHEMA)
    result = tm.analyze_sweep(capture, before, events)
    assert result['schema'] == 'freeane-m1-tm-sweep-analysis-v1'
    assert len(result['cases']) == len(tm.SWEEP_SHAPES) * tm.ATTRIBUTION_REPEATS
    assert len(result['tiles']) == len(tm.SWEEP_SHAPES) * tm.ATTRIBUTION_REPEATS
    assert result['lines_agree'] == {
        'first': len(tm.SWEEP_SHAPES) * tm.ATTRIBUTION_REPEATS,
        'terminal': len(tm.SWEEP_SHAPES) * tm.ATTRIBUTION_REPEATS}
    # Uncapped calls are one tile, so every shape has a summary row.
    assert len(result['shape_summary']) == len(tm.SWEEP_SHAPES)
    assert all(row['tiles'] == 1 for row in result['shape_summary'])
    # The validated sweep analysis joins like an attribution analysis.
    joined = tm.join_telemetry(result, tm.parse_perf_dump(
        tile_dump(result), result['events_sha256']))
    assert len(joined) == len(result['tiles'])
    # Frozen ranges are checked only on the exact archived shapes.
    assert [(row['n'], row['k'], row['within_range'])
            for row in result['predictions']] == [
        (8192, 4096, False), (8704, 4096, False)]
    # The strict attribution entry point still pins the original matrix.
    with pytest.raises(ValueError, match='capture identity'):
        tm.analyze_attribution(capture, before, events)


@pytest.mark.parametrize('n, k, tiles', [
    (4096, 8192, [(0, 0, 4096, 4096), (0, 4096, 4096, 4096)]),
    (18432, 2048, [(0, 0, 16384, 2048), (16384, 0, 2048, 2048)]),
])
def test_validate_plan_accepts_runtime_splits(n, k, tiles):
    plan = dict(n=n, k=k, tile_count=len(tiles),
                chunks=len({inner for _, inner, _, _ in tiles}),
                tiles=[tile(col, width, depth, inner)
                       for col, inner, width, depth in tiles])
    assert tm.validate_plan('matched-uncapped', plan, n, k) is plan


def test_validate_plan_rejects_a_tile_gap():
    plan = dict(n=4096, k=8192, tile_count=2, chunks=2,
                tiles=[tile(0, 4096, 4096, 0), tile(0, 4096, 4096, 2048)])
    with pytest.raises(ValueError, match='inner coverage'):
        tm.validate_plan('matched-uncapped', plan, 4096, 8192)
    overlap = dict(n=4096, k=4096, tile_count=2, chunks=1,
                   tiles=[tile(0, 2048, 4096), tile(1024, 2048, 4096)])
    with pytest.raises(ValueError, match='column coverage'):
        tm.validate_plan('matched-uncapped', overlap, 4096, 4096)


def test_planned_submissions_follow_runtime_limits():
    assert tm.planned_submissions('matched-uncapped', 4096, 8192) == 2
    assert tm.planned_submissions('matched-uncapped', 18432, 2048) == 2
    assert tm.planned_submissions('capped', 11264, 3072) == 2
    assert tm.planned_submissions('capped', 8704, 4096) == 2


def test_shape_argument_parses_sweep_lists():
    assert tm.shape_argument('10240x3072, 12288x3072') == (
        (10240, 3072), (12288, 3072))
    for bad in ('', '8192', '8192x0', 'x4096', '8192x4096,'):
        with pytest.raises(tm.argparse.ArgumentTypeError):
            tm.shape_argument(bad)


def test_sweep_budget_fits_the_ring():
    submissions = tm.ATTRIBUTION_REPEATS * sum(
        tm.planned_submissions(label, n, k)
        for n, k in tm.SWEEP_SHAPES for label in tm.SWEEP_RUNTIMES)
    assert tm.MAX_RECORDED_JOBS == tm.TM_SLOTS // tm.RECORDS_PER_JOB == 23
    assert submissions == 14 <= tm.MAX_RECORDED_JOBS


def test_capture_rejects_a_sweep_that_overflows_the_ring():
    # The budget check runs before any hardware access.
    with pytest.raises(ValueError, match='ring capacity'):
        tm.capture_attribution(shapes=tm.SWEEP_SHAPES,
                               runtimes=tm.ATTRIBUTION_RUNTIMES)


def test_ring_snapshot_rejects_overwritten_records():
    ring = Ring()
    for index in range(tm.MAX_RECORDED_JOBS + 1):
        ring.add_job(BASE_NS + index * 100_000)
    text = ring_text(ring.records).replace('# overwritten=0', '# overwritten=8')
    with pytest.raises(ValueError, match='ring overwrite'):
        tm.parse_records(text)


@pytest.mark.parametrize('n, k', [(11264, 3072), (16384, 2048), (4096, 8192)])
def test_capped_plan_validation_uses_the_k_dependent_cap(n, k):
    width = tm.cap_width(k)
    assert width == (64 * 2**20 // (2 * k)) // 32 * 32
    plan = plan_for('capped', n, k)
    tm.validate_plan('capped', plan, n, k)
    assert plan['tiles'][0]['n'] == min(n, width)
    if n > width:
        bad = dict(n=n, k=k, tile_count=2, chunks=1,
                   tiles=[tile(0, 8192, k), tile(8192, n - 8192, k)])
        if width != 8192:
            with pytest.raises(ValueError, match='capped tile plan'):
                tm.validate_plan('capped', bad, n, k)


def test_input_vectors_dense_and_single_row():
    weights = np.array([[1, -1, 1], [-1, -1, 1]], dtype='<f2')
    x = np.zeros((32, 3), '<f4')
    x[:, 0] = 1
    expected = np.zeros((32, 2), '<f4')
    dense_x, dense_expected = tm.input_vectors(weights, x, expected, 'dense')
    assert (dense_x == 1).all()
    assert (dense_expected[:, 0] == 1).all() and (dense_expected[:, 1] == -1).all()
    row_x, row_expected = tm.input_vectors(weights, x, expected, 'single-row')
    assert row_x[0].tolist() == [1, 1, 1] and not row_x[1:].any()
    assert row_expected[0].tolist() == [1, -1] and not row_expected[1:].any()
    same_x, same_expected = tm.input_vectors(weights, x, expected, 'default')
    assert same_x is x and same_expected is expected


def test_density_analysis_uses_input_modes():
    archive = attribution_archive(shapes=tm.E3_SHAPES, repeats=tm.E3_REPEATS,
                                  runtimes=tm.E3_RUNTIMES,
                                  input_modes=tm.E3_INPUT_MODES)
    capture, before, events = tm.verify_archive(
        json.loads(json.dumps(archive)), tm.ATTRIBUTION_ARCHIVE_SCHEMA,
        tm.ATTRIBUTION_SCHEMA)
    result = tm.analyze_density(capture, before, events)
    assert result['schema'] == 'freeane-m1-tm-density-analysis-v1'
    assert len(result['tiles']) == tm.E3_REPEATS * len(tm.E3_INPUT_MODES)
    assert result['density']['median_final_ticks'] == {
        'dense': 240, 'single-row': 240}
    assert result['density']['dense_over_single_row'] == 1
    assert result['density']['within_bandwidth_band'] is True
    with pytest.raises(ValueError, match='capture identity'):
        tm.analyze_attribution(capture, before, events)


def test_density_analysis_requires_both_modes():
    archive = attribution_archive(shapes=tm.E3_SHAPES, repeats=tm.E3_REPEATS,
                                  runtimes=tm.E3_RUNTIMES,
                                  input_modes=('dense',))
    capture, before, events = tm.verify_archive(
        archive, tm.ATTRIBUTION_ARCHIVE_SCHEMA, tm.ATTRIBUTION_SCHEMA)
    with pytest.raises(ValueError, match='capture identity'):
        tm.analyze_density(capture, before, events)


def test_sweep_analysis_rejects_duplicate_shapes():
    # Capture now rejects duplicates, so this is the analyzer's defense in depth
    # against a hand-made or older archive.
    archive = attribution_archive(shapes=((8192, 4096), (8704, 4096)), repeats=1)
    archive['capture']['shapes'] = [[8192, 4096], [8192, 4096], [8704, 4096]]
    capture, before, events = tm.verify_archive(
        archive, tm.ATTRIBUTION_ARCHIVE_SCHEMA, tm.ATTRIBUTION_SCHEMA)
    with pytest.raises(ValueError, match='sweep shapes'):
        tm.analyze_sweep(capture, before, events)


@pytest.mark.parametrize('shapes, repeats, runtimes, match', [
    (((8192, 4096), (8704, 4096)), 2, tm.ATTRIBUTION_RUNTIMES, 'sweep shapes'),
    (((8192, 4096), (8704, 4096), (8191, 4096)), 2, tm.ATTRIBUTION_RUNTIMES,
     'sweep shapes'),
    (((8192, 4096), (8704, 4096), (32768, 4096)), 2, tm.ATTRIBUTION_RUNTIMES,
     'sweep shapes'),
    (tm.SWEEP_SHAPES[:3], 5, tm.SWEEP_RUNTIMES, 'sweep repeats'),
])
def test_sweep_analysis_rejects_out_of_bounds(shapes, repeats, runtimes, match):
    archive = attribution_archive(shapes=shapes, repeats=repeats, runtimes=runtimes)
    capture, before, events = tm.verify_archive(
        archive, tm.ATTRIBUTION_ARCHIVE_SCHEMA, tm.ATTRIBUTION_SCHEMA)
    with pytest.raises(ValueError, match=match):
        tm.analyze_sweep(capture, before, events)


def test_physical_tm_sweep_knee():
    root = Path(tm.__file__).parent
    result = tm.analyze_sweep(*tm.verify_archive(
        json.loads((root / 'm1_tm_sweep.json').read_text()),
        tm.ATTRIBUTION_ARCHIVE_SCHEMA, tm.ATTRIBUTION_SCHEMA))
    assert result['jobs'] == 14 and result['stale_records'] == 0
    assert result['lines_agree'] == {'first': 14, 'terminal': 14}
    rows = {row['n']: row for row in result['shape_summary']}
    # Flat through 64 MiB, then rising.
    assert max(rows[n]['ticks_per_MiB']
               for n in (7680, 7936, 8064, 8192)) < 590
    assert rows[8320]['ticks_per_MiB'] > 650
    assert (rows[8320]['ticks_per_MiB'] < rows[8448]['ticks_per_MiB'] <
            rows[8704]['ticks_per_MiB'])
    # The 64 MiB frozen range holds; the 68 MiB one does not, and is reported
    # as outside rather than widened after the capture.
    predictions = {row['n']: row for row in result['predictions']}
    assert predictions[8192]['within_range'] is True
    assert predictions[8704]['within_range'] is False


def test_physical_tm_interleaved_sweep():
    root = Path(tm.__file__).parent
    result = tm.analyze_sweep(*tm.verify_archive(
        json.loads((root / 'm1_tm_sweep_interleaved.json').read_text()),
        tm.ATTRIBUTION_ARCHIVE_SCHEMA, tm.ATTRIBUTION_SCHEMA))
    assert result['jobs'] == 12 and result['stale_records'] == 0
    assert result['lines_agree'] == {'first': 12, 'terminal': 12}
    rows = {row['n']: row for row in result['shape_summary']}
    # Flat through 64 MiB, then rising.
    assert max(rows[n]['ticks_per_MiB']
               for n in (7680, 7936, 8064, 8192)) < 590
    assert rows[8320]['ticks_per_MiB'] > 650
    assert rows[8448]['ticks_per_MiB'] > 750
    assert rows[8704]['ticks_per_MiB'] > 900
    # The 64 MiB frozen range holds; the 68 MiB one is still outside it.
    predictions = {row['n']: row for row in result['predictions']}
    assert predictions[8192]['within_range'] is True
    assert predictions[8704]['within_range'] is False
    # Execution order alternates the 64 MiB reference with every other shape.
    assert [(row['n'], row['iteration']) for row in result['tiles']][:6] == [
        (8192, 0), (7680, 0), (8192, 1), (7936, 0), (8192, 2), (8064, 0)]


def test_physical_tm_k3072_sweep_keeps_the_knee():
    root = Path(tm.__file__).parent
    result = tm.analyze_sweep(*tm.verify_archive(
        json.loads((root / 'm1_tm_sweep_3072.json').read_text()),
        tm.ATTRIBUTION_ARCHIVE_SCHEMA, tm.ATTRIBUTION_SCHEMA))
    assert result['jobs'] == 10 and result['stale_records'] == 0
    rows = {row['n']: row for row in result['shape_summary']}
    assert max(rows[n]['ticks_per_MiB'] for n in (10240, 10592, 10912)) < 590
    assert rows[11264]['ticks_per_MiB'] > 650
    assert rows[12288]['ticks_per_MiB'] > 1100


def test_physical_tm_factorization_separates_executed_geometry():
    root = Path(tm.__file__).parent
    result = tm.analyze_sweep(*tm.verify_archive(
        json.loads((root / 'm1_tm_factorization.json').read_text()),
        tm.ATTRIBUTION_ARCHIVE_SCHEMA, tm.ATTRIBUTION_SCHEMA))
    assert result['jobs'] == 14 and result['stale_records'] == 0
    rows = {(row['n'], row['k']): row for row in result['shape_summary']}
    at64 = [rows[shape]['ticks_per_MiB'] for shape in
            ((8192, 4096), (16384, 2048), (4096, 8192))]
    assert max(at64) / min(at64) < 1.1
    # Same 72 MiB of weights: the runtime splits 18432x2048 into 64+8 MiB.
    assert rows[(18432, 2048)]['tiles'] == 2
    assert (rows[(9216, 4096)]['ticks_per_MiB'] >
            2 * rows[(18432, 2048)]['ticks_per_MiB'])
    assert all(row['within_range'] for row in result['predictions'])


def test_physical_tm_density_matches_host_timing():
    root = Path(tm.__file__).parent
    result = tm.analyze_density(*tm.verify_archive(
        json.loads((root / 'm1_tm_density.json').read_text()),
        tm.ATTRIBUTION_ARCHIVE_SCHEMA, tm.ATTRIBUTION_SCHEMA))
    assert result['jobs'] == 16 and result['stale_records'] == 0
    assert result['density']['within_bandwidth_band'] is True
    assert 0.97 <= result['density']['dense_over_single_row'] <= 1.03


def test_reuse_archive_round_trip():
    capture, before, events = tm.verify_archive(
        json.loads(json.dumps(reuse_archive())), tm.REUSE_ARCHIVE_SCHEMA,
        tm.REUSE_SCHEMA)
    result = tm.analyze_reuse(capture, before, events)
    assert result['jobs'] == 22
    assert result['medians_ticks'] == {'single': 240, 'alternating': 384}
    assert result['ratio_median'] == 384 / 240
    assert all(row['ratio'] > 1 for row in result['paired'])
    assert len(result['paired']) == tm.REUSE_REPEATS


def test_composition_archive_round_trip():
    capture, before, events = tm.verify_archive(
        json.loads(json.dumps(composition_archive())),
        tm.COMPOSITION_ARCHIVE_SCHEMA, tm.COMPOSITION_SCHEMA)
    result = tm.analyze_composition(capture, before, events)
    assert result['jobs'] == 18
    summary = {row['config']: row for row in result['summary']}
    assert summary['whole']['median_total_ticks'] == 720
    assert summary['64+8']['median_total_ticks'] == 696
    assert summary['36+36']['median_total_ticks'] == 768
    assert summary['4x18']['median_total_ticks'] == 1152
    assert summary['whole']['whole_ratio'] == 1
    assert summary['64+8']['whole_ratio'] < 1 < summary['4x18']['whole_ratio']
    assert summary['4x18']['per_part_median_ticks'] == [288] * 4


def test_physical_tm_reuse_has_no_device_residency_penalty():
    root = Path(tm.__file__).parent
    result = tm.analyze_reuse(*tm.verify_archive(
        json.loads((root / 'm1_tm_reuse.json').read_text()),
        tm.REUSE_ARCHIVE_SCHEMA, tm.REUSE_SCHEMA))
    assert result['jobs'] == 22 and result['stale_records'] == 0
    assert 0.95 <= result['ratio_median'] <= 1.05
    assert all(0.9 <= row['ratio'] <= 1.1 for row in result['paired'])


def test_physical_tm_composition_is_additive_per_tile():
    root = Path(tm.__file__).parent
    result = tm.analyze_composition(*tm.verify_archive(
        json.loads((root / 'm1_tm_composition.json').read_text()),
        tm.COMPOSITION_ARCHIVE_SCHEMA, tm.COMPOSITION_SCHEMA))
    assert result['jobs'] == 18 and result['stale_records'] == 0
    summary = {row['config']: row for row in result['summary']}
    assert summary['whole']['whole_ratio'] == 1
    # 72 MiB as one tile costs the same per MiB as the earlier 72 MiB sweep.
    assert 1300 < summary['whole']['ticks_per_MiB'] < 1400
    for name in ('64+8', '36+36', '4x18'):
        assert 0.35 <= summary[name]['whole_ratio'] <= 0.55
    # Every split composition lands within a few percent of the others.
    totals = [summary[name]['median_total_ticks']
              for name in ('64+8', '36+36', '4x18')]
    assert max(totals) / min(totals) < 1.05
    # The 64+8 total is the sum of its two independently timed parts.
    parts = summary['64+8']['per_part_median_ticks']
    assert abs(sum(parts) - summary['64+8']['median_total_ticks']) < 100


def test_capture_slots_interleave_the_reference():
    schedule = tm.interleaved_schedule(tm.SWEEP_SHAPES, tm.SWEEP_REFERENCE)
    assert len(schedule) == 2 * len(tm.SWEEP_SHAPES) - 2
    assert schedule[0] == tm.SWEEP_REFERENCE
    assert set(schedule) == set(tm.SWEEP_SHAPES)
    slots = tm.capture_slots(tm.SWEEP_SHAPES, 2, schedule)
    assert len(slots) == 2 * len(schedule)
    for start in (0, len(schedule)):
        repeat = slots[start:start + len(schedule)]
        assert repeat[0][:2] == tm.SWEEP_REFERENCE
        assert sorted({n for n, _, _ in repeat}) == sorted(
            n for n, _ in tm.SWEEP_SHAPES)
        assert sum(1 for n, _, _ in repeat if n == 8192) == len(tm.SWEEP_SHAPES) - 1
    # The reference's iteration counts its occurrences across both repeats.
    assert [iteration for n, k, iteration in slots
            if (n, k) == tm.SWEEP_REFERENCE] == list(range(12))
    # The default order still runs every repeat of one shape consecutively.
    assert tm.capture_slots(tm.SWEEP_SHAPES, 2)[:2] == [
        (8192, 4096, 0), (8192, 4096, 1)]
    with pytest.raises(ValueError, match='capture schedule'):
        tm.capture_slots(tm.SWEEP_SHAPES, 1, schedule[:-1])


def test_capture_slots_rejects_bad_input():
    for shapes, repeats, schedule, match in (
        ((), 1, None, 'capture shapes'),
        (((8192, 4096), (8192, 4096)), 1, None, 'capture shapes'),
        (tm.SWEEP_SHAPES, 0, None, 'capture repeats'),
        (tm.SWEEP_SHAPES, 1, (), 'capture schedule'),
        (tm.SWEEP_SHAPES, 1, ((8192,),), 'capture schedule'),
    ):
        with pytest.raises(ValueError, match=match):
            tm.capture_slots(shapes, repeats, schedule)


def test_interleaved_sweep_archive_round_trip():
    schedule = tm.interleaved_schedule(tm.SWEEP_SHAPES, tm.SWEEP_REFERENCE)
    archive = attribution_archive(shapes=tm.SWEEP_SHAPES, repeats=1,
                                  runtimes=tm.SWEEP_RUNTIMES, schedule=schedule)
    capture, before, events = tm.verify_archive(
        json.loads(json.dumps(archive)), tm.ATTRIBUTION_ARCHIVE_SCHEMA,
        tm.ATTRIBUTION_SCHEMA)
    result = tm.analyze_sweep(capture, before, events)
    assert result['jobs'] == len(schedule) == 12
    order = [(row['n'], row['iteration']) for row in result['tiles']]
    assert order[:3] == [(8192, 0), (7680, 0), (8192, 1)]
    assert order[-1] == (8704, 0)


def test_interleaved_sweep_two_repeats_exceed_the_ring():
    schedule = tm.interleaved_schedule(tm.SWEEP_SHAPES, tm.SWEEP_REFERENCE)
    with pytest.raises(ValueError, match='ring capacity'):
        tm.capture_attribution(shapes=tm.SWEEP_SHAPES, repeats=2,
                               runtimes=tm.SWEEP_RUNTIMES, schedule=schedule)


def test_reuse_and_composition_budgets_fit_the_ring():
    assert 2 * tm.REUSE_REPEATS <= tm.MAX_RECORDED_JOBS
    assert (tm.COMPOSITION_REPEATS *
            sum(len(widths) for _, widths in tm.COMPOSITION_CONFIGS)
            <= tm.MAX_RECORDED_JOBS)


def test_reuse_analysis_rejects_inconsistent_outputs():
    archive = reuse_archive()
    archive['capture']['cases'][0]['output_sha256'] = 'f' * 64
    capture, before, events = tm.verify_archive(
        archive, tm.REUSE_ARCHIVE_SCHEMA, tm.REUSE_SCHEMA)
    with pytest.raises(ValueError, match='inconsistent reuse outputs'):
        tm.analyze_reuse(capture, before, events)


def test_composition_analysis_rejects_a_tampered_part_plan():
    archive = composition_archive()
    archive['capture']['cases'][0]['plan'] = plan_for(
        'matched-uncapped', tm.COMPOSITION_CONFIGS[0][1][0] + 32,
        tm.COMPOSITION_SHAPE[1])
    capture, before, events = tm.verify_archive(
        archive, tm.COMPOSITION_ARCHIVE_SCHEMA, tm.COMPOSITION_SCHEMA)
    with pytest.raises(ValueError, match='unexpected plan'):
        tm.analyze_composition(capture, before, events)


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
