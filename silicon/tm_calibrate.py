"""Capture and validate calibrated T6 telemetry and matched cliff evidence.

The capture side runs only after the caller has loaded the reviewed telemetry
module and arranged sudo authorization.  The offline side validates complete
256-record snapshots, computes recording deltas from interleaved rounds and
brackets long idle gaps against the short-job clock interval.  A transition is
called continuous only when the observed 32-bit tick delta admits one wrap
count whose rate interval overlaps the clock interval estimated from short
jobs.  A stop, reset or jump is reported as such, never repaired.

Recorded per-line TM info codes are reported as a literal distribution.
They are observations of drained records, not semantic labels for DMA,
compute or stall activity.
"""
import argparse
import json
import math
from pathlib import Path
import platform
import re
import subprocess
import time
from hashlib import sha256
from statistics import median

import numpy as np

from silicon.cliff_compare import Runtime, host_state
from silicon.tm_timeline import bounds as timeline_bounds
from silicon.weight_split import vectors

CALIBRATION_SCHEMA = 'freeane-m1-tm-calibration-capture-v1'
ATTRIBUTION_SCHEMA = 'freeane-m1-tm-attribution-capture-v1'
CALIBRATION_ARCHIVE_SCHEMA = 'freeane-m1-tm-calibration-archive-v1'
ATTRIBUTION_ARCHIVE_SCHEMA = 'freeane-m1-tm-attribution-archive-v1'
BATCH_E_ANALYSIS_SCHEMA = 'freeane-m1-tm-batch-e-analysis-v1'
# Analyses whose tiles carry the ring identity and B..F bounds join_telemetry
# needs. The sweep schema is a validated attribution result plus summaries.
JOINABLE_ANALYSIS_SCHEMAS = ('freeane-m1-tm-attribution-analysis-v1',
                             'freeane-m1-tm-sweep-analysis-v1',
                             'freeane-m1-tm-trial-analysis-v1', BATCH_E_ANALYSIS_SCHEMA)
TRIAL_MANIFEST_SCHEMA = 'freeane-m1-t6-trial-manifest-v2'
TRIAL_ANALYSIS_SCHEMA = 'freeane-m1-tm-trial-analysis-v1'
RING = Path('/sys/kernel/debug/ane_tm_26bc04000.ane')
PERF_RING = Path('/sys/kernel/debug/ane_perf_26bc04000.ane')
STATS = Path('/sys/class/accel/accel0/device/ane_stats')
PARAMS = Path('/sys/module/ane/parameters')
POWER = Path('/sys/bus/platform/devices/26bc04000.ane/power')
T6_BUILD_ID = 'c1af35e14698d7f79bef892b0c431e7f93b038d1'
CAL_LIBRARY = 'build/cliff-capped.so'
CAL_LIBRARY_SHA256 = '183bb2b01c599014b535e3e12625ebc28ebe8374695065ce3c1179f3adcb2ef9'
RUNTIME_LIBRARIES = {
    'capped': ('build/cliff-capped.so',
               '183bb2b01c599014b535e3e12625ebc28ebe8374695065ce3c1179f3adcb2ef9'),
    'matched-uncapped': ('build/cliff-matched-uncapped.so',
                         '8dd6ffa2666070217093626a9135b8e4e4342d12334879880f101d9dab54321e'),
}
ATTRIBUTION_RUNTIMES = ('capped', 'matched-uncapped')
ATTRIBUTION_REPEATS = 2
ATTRIBUTION_WARMUPS = 1
SHAPES = ((8192, 4096), (8704, 4096), (9216, 4096))
# E1 in docs/freeane-driver-scope.md: a fine sweep around the 64 MiB knee on
# the uncapped runtime.  Seven shapes times two repeats is 14 measured
# submissions, within the 256-record ring; running both runtimes is not.
SWEEP_SHAPES = ((8192, 4096), (7680, 4096), (7936, 4096), (8064, 4096),
                (8320, 4096), (8448, 4096), (8704, 4096))
SWEEP_RUNTIMES = ('matched-uncapped',)
SWEEP_REFERENCE = (8192, 4096)
SWEEP_MIN_SHAPES = 3
SWEEP_MAX_WEIGHT_BYTES = 128 * 2**20
# E3: input density at fixed weights, 72 MiB uncapped.
INPUT_MODES = ('default', 'dense', 'single-row')
E3_SHAPES = ((9216, 4096),)
E3_REPEATS = 8
E3_RUNTIMES = ('matched-uncapped',)
E3_INPUT_MODES = ('dense', 'single-row')
# E4/E5 TM schedules that fit the 256-record ring: 22 and 18 measured jobs.
REUSE_SHAPE = (4096, 4096)
REUSE_REPEATS = 11
REUSE_WARMUPS = 1
COMPOSITION_SHAPE = (9216, 4096)
COMPOSITION_CONFIGS = (('whole', (9216,)), ('64+8', (8192, 1024)),
                       ('36+36', (4608, 4608)), ('4x18', (2304, 2304, 2304, 2304)))
COMPOSITION_REPEATS = 2
COMPOSITION_WARMUPS = 1
REUSE_SCHEMA = 'freeane-m1-tm-reuse-capture-v1'
REUSE_ARCHIVE_SCHEMA = 'freeane-m1-tm-reuse-archive-v1'
COMPOSITION_SCHEMA = 'freeane-m1-tm-composition-capture-v1'
COMPOSITION_ARCHIVE_SCHEMA = 'freeane-m1-tm-composition-archive-v1'
WORKLOAD = (32, 768, 768)
ROUNDS = 5
JOBS_PER_PHASE = 3
WARMUPS = 2
GAP_NS = 182_000_000_000
SUSPEND_IDLE_NS = 5_000_000_000
HEADER = '# seq id ns nid tasks kind line info tick rc'
REPO = Path(__file__).resolve().parent.parent
STAGE_KEYS = ('blocking_ns', 'enqueue_ns', 'push_ns', 'wait_ns', 'irq_ns',
              'release_ns', 'submission_ns', 'cleanup_ns', 'unaccounted_ns', 'run_ns')
# Literal per-line info-code order observed across all archived physical T8103
# jobs (NID 0x40, four tasks). These are recorded bytes and drain order only;
# no code is assigned DMA, compute, stall or other hardware semantics.
OBSERVED_EVENT_LINE_SHAPE = {
    0: (0x03400000, 0x01400003, 0x05400003),
    1: (0x03400000, 0x01400003, 0x03400003, 0x05400000, 0x05400003),
}
FIRST_INFO = OBSERVED_EVENT_LINE_SHAPE[0][0]
TERMINAL_INFO = OBSERVED_EVENT_LINE_SHAPE[0][-1]
FINAL_PHASE_INFO = OBSERVED_EVENT_LINE_SHAPE[1][-2]
# The telemetry ring holds 256 records and is not cleared by reading it.
# One measured submission records three markers plus the literal event lines.
TM_SLOTS = 256
RECORDS_PER_JOB = sum(len(line) for line in OBSERVED_EVENT_LINE_SHAPE.values()) + 3
MAX_RECORDED_JOBS = TM_SLOTS // RECORDS_PER_JOB
# ANE_PERF_SLOTS in the driver: one counter sample per measured submission.
MAX_PERF_SAMPLES = 64


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_sha256(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def parse_header(text):
    lines = text.splitlines()
    require(len(lines) >= 2 and lines[1] == HEADER, 'ring header')
    m = re.fullmatch(r'# overwritten=(\d+) head=(\d+)', lines[0])
    require(m, 'ring header counts')
    overwritten, head = map(int, m.groups())
    require(overwritten == 0 and head == len(lines) - 2, 'ring overwrite or truncation')
    return lines


def parse_records(text):
    """Parse a complete successful trace, preserving every marker and event."""
    lines = parse_header(text)
    jobs, active = [], None
    previous_ns, previous_id = -1, 0
    for seq, row in enumerate(lines[2:]):
        fields = row.split()
        require(len(fields) == 10, 'record field count')
        try:
            index, job, ns, nid, tasks, line, info, tick, rc = map(int, fields[:5] + fields[6:])
        except ValueError:
            raise ValueError('non-numeric record') from None
        kind = fields[5]
        require(index == seq and ns >= previous_ns and rc == 0 and
                0 <= tick < 2**32 and 0 <= nid < 256 and 0 < tasks <= 65536 and
                0 <= info < 2**32 and line in (-1, 0, 1),
                'invalid record values')
        previous_ns = ns
        if kind == 'B':
            require(active is None and job == previous_id + 1, 'job order')
            active = dict(id=job, nid=nid, tasks=tasks, rc=rc, b_ns=ns, p_ns=None,
                          f_ns=None, events=[], stale=[])
        require(active is not None and active['id'] == job and active['nid'] == nid and
                active['tasks'] == tasks and active['b_ns'] <= ns, 'job identity')
        if kind in ('B', 'P', 'F'):
            require(line == -1 and info == 0 and tick == 0, 'marker fields')
        if kind == 'B':
            pass
        elif kind == 'P':
            require(active['p_ns'] is None and active['f_ns'] is None, 'duplicate push')
            active['p_ns'] = ns
        elif kind == 'S':
            require(active['f_ns'] is None and line in (0, 1), 'stale event order')
            active['stale'].append(dict(line=line, info=info, tick=tick, ns=ns))
        elif kind == 'E':
            require(active['p_ns'] is not None and active['f_ns'] is None and line in (0, 1),
                    'event order')
            active['events'].append(dict(line=line, info=info, tick=tick, ns=ns))
        elif kind == 'X':
            raise ValueError('event count overflow')
        elif kind == 'F':
            require(active['p_ns'] is not None and active['f_ns'] is None, 'finish order')
            active['f_ns'] = ns
            finish_job(active)
            jobs.append(active)
            active = None
            previous_id = job
        else:
            raise ValueError('unknown record kind')
    require(active is None, 'incomplete job')
    return jobs


def finish_job(job):
    require(job['rc'] == 0, 'failed profiled execution')
    nid, tasks = job['nid'], job['tasks']
    first_info = 0x03000000 | (nid << 16)
    terminal_info = 0x05000000 | (nid << 16) | (tasks - 1)
    job['first'], job['terminal'] = {}, {}
    for line in (0, 1):
        first = [e for e in job['events'] if e['line'] == line and e['info'] == first_info]
        terminal = [e for e in job['events'] if e['line'] == line and e['info'] == terminal_info]
        require(len(first) == 1 and len(terminal) == 1, 'missing first or terminal event')
        job['first'][line] = (job['p_ns'], first[0]['ns'], first[0]['tick'])
        job['terminal'][line] = (job['p_ns'], terminal[0]['ns'], terminal[0]['tick'])


def event_line_shape(job):
    """Return the literal per-line info-code order; do not infer semantics."""
    return {line: tuple(event['info'] for event in job['events']
                        if event['line'] == line)
            for line in (0, 1)}


def event_line_distribution(jobs):
    """Count literal per-line info sequences for evidence, not attribution."""
    distribution = {str(line): {} for line in (0, 1)}
    for job in jobs:
        shape = event_line_shape(job)
        for line in (0, 1):
            key = ' '.join(f'0x{code:08x}' for code in shape[line])
            counts = distribution[str(line)]
            counts[key] = counts.get(key, 0) + 1
    return distribution


def phase_spans(job):
    """Consecutive drained event intervals per line, in drain order.

    These are recorded tick and host-time deltas only. No interval is
    assigned DMA, compute, stall or other hardware semantics.
    """
    rows = {}
    for line in (0, 1):
        events = [event for event in job['events'] if event['line'] == line]
        terminal = 0x05000000 | (job['nid'] << 16) | (job['tasks'] - 1)
        require(events and events[0]['info'] == FIRST_INFO and
                events[-1]['info'] == terminal, 'phase endpoint')
        spans = []
        for before, after in zip(events, events[1:]):
            host_ns = after['ns'] - before['ns']
            require(host_ns >= 0, 'negative phase span')
            spans.append(dict(from_info=before['info'], to_info=after['info'],
                              tick_span=(after['tick'] - before['tick']) & 0xffffffff,
                              host_ns=host_ns))
        rows[line] = spans
    return rows


def phase_distribution(jobs):
    grouped = {}
    for job in jobs:
        for line, spans in phase_spans(job).items():
            for span in spans:
                key = (line, span['from_info'], span['to_info'])
                grouped.setdefault(key, []).append(span['tick_span'])
    return [
        dict(line=line, from_info=f'{before:#010x}', to_info=f'{after:#010x}',
             count=len(values), tick_min=min(values),
             tick_median=median(values), tick_max=max(values))
        for (line, before, after), values in sorted(grouped.items())]


def parse_stats(text):
    fields = {}
    for line in text.splitlines():
        parts = line.split()
        require(len(parts) == 2 and parts[0] in ('busy_ns', 'jobs', 'in_flight') and
                parts[0] not in fields and parts[1].isdigit(), 'bad ane_stats')
        fields[parts[0]] = int(parts[1])
    require(set(fields) == {'busy_ns', 'jobs', 'in_flight'} and fields['in_flight'] in (0, 1),
            'incomplete ane_stats')
    return fields


def clock_interval(jobs, indices, max_hz=10_000_000_000):
    require(len(indices) >= 3, 'clock calibration needs three jobs')
    ranges = []
    for kind in ('first', 'terminal'):
        events = [jobs[i][kind] for i in indices]
        for line in (0, 1):
            ranges.append(timeline_bounds(events, line, max_hz))
    lo = max(r['min_hz'] for r in ranges)
    hi = min(r['max_hz'] for r in ranges)
    require(0 < lo <= hi, 'inconsistent calibrated clock interval')
    return dict(min_hz=lo, max_hz=hi, ranges=ranges)


def transition(pre, post, kind, line, lo, hi):
    p = pre[kind][line]
    q = post[kind][line]
    min_ns = q[0] - p[1]
    max_ns = q[1] - p[0]
    require(min_ns > 0 and max_ns >= min_ns, 'invalid transition bracket')
    raw = (q[2] - p[2]) & 0xffffffff
    candidates = []
    limit = int(math.floor(hi * max_ns / 1e9 / 2**32)) + 1
    for wraps in range(limit + 1):
        ticks = raw + wraps * 2**32
        low_hz = ticks * 1e9 / max_ns
        high_hz = ticks * 1e9 / min_ns
        if high_hz >= lo and low_hz <= hi:
            candidates.append(dict(wraps=wraps, ticks=ticks,
                                   min_hz=low_hz, max_hz=high_hz))
    return dict(kind=kind, line=line, raw_ticks=raw, host_min_ns=min_ns,
                host_max_ns=max_ns, candidates=candidates,
                continuous=len(candidates) == 1,
                wraps=candidates[0]['wraps'] if len(candidates) == 1 else None)


def analyze_gap(pre, post, clock):
    lo, hi = clock['min_hz'], clock['max_hz']
    checks = [transition(pre, post, kind, line, lo, hi)
              for kind in ('first', 'terminal') for line in (0, 1)]
    wraps = sorted({c['wraps'] for c in checks if c['continuous']})
    return dict(checks=checks,
                continuous=all(c['continuous'] for c in checks) and len(wraps) == 1,
                wraps=wraps,
                raw_ticks=sorted({c['raw_ticks'] for c in checks}),
                host_min_ns=min(c['host_min_ns'] for c in checks),
                host_max_ns=max(c['host_max_ns'] for c in checks))


def summarize_mode(samples, round_ids):
    rows = []
    for sample in samples:
        p = sample['profile'][0]
        row = {key: p[key] for key in p if key.endswith('_ns')}
        row['run_ns'] = sample['run_ns']
        row['round'] = sample['round']
        rows.append(row)
    summary = dict(samples=len(rows))
    for key in STAGE_KEYS:
        summary[key] = median(r[key] for r in rows)
    per_round = {}
    for rid in round_ids:
        selected = [r for r in rows if r['round'] == rid]
        per_round[str(rid)] = {key: median(r[key] for r in selected) for key in STAGE_KEYS}
    summary['round_medians'] = per_round
    return summary


def calibration_samples(capture):
    by_mode = {'off': [], 'on': []}
    for entry in capture['rounds']:
        rid = entry['round']
        require(entry['order'] in (['off', 'on'], ['on', 'off']), 'round order')
        for mode in ('off', 'on'):
            phase = entry['phases'][mode]
            require(phase['profile_events'] == (1 if mode == 'on' else 0) and
                    len(phase['samples']) == JOBS_PER_PHASE, 'phase samples')
            for index, sample in enumerate(phase['samples']):
                require(sample['submissions'] == 1 and len(sample['profile']) == 1,
                        'calibration submission count')
                item = dict(sample, mode=mode, round=rid, index=index)
                by_mode[mode].append(item)
    return by_mode


def check_phase_stats(phase, expected_jobs):
    before, after = parse_stats(phase['stats_before']), parse_stats(phase['stats_after'])
    require(before['in_flight'] == after['in_flight'] == 0 and
            after['jobs'] - before['jobs'] == expected_jobs and
            after['busy_ns'] >= before['busy_ns'], 'phase stats delta')
    return after['busy_ns'] - before['busy_ns']


def check_profile(profile):
    require(profile['tasks'] == 4 and profile['result'] == 0 and
            profile['irq0'] + profile['irq1'] > 0 and profile['blocking_ns'] > 0 and
            all(profile[key] >= 0 for key in (
                'blocking_ns', 'enqueue_ns', 'push_ns', 'wait_ns', 'irq_ns',
                'release_ns', 'submission_ns', 'cleanup_ns', 'unaccounted_ns')),
            'invalid profile snapshot')
    stages = sum(profile[key] for key in
                 ('enqueue_ns', 'push_ns', 'wait_ns', 'irq_ns', 'release_ns'))
    require(profile['submission_ns'] == profile['enqueue_ns'] + profile['push_ns'] and
            profile['cleanup_ns'] == profile['irq_ns'] + profile['release_ns'] and
            profile['unaccounted_ns'] == profile['blocking_ns'] - stages,
            'inconsistent profile stages')


def job_spans(tag, job):
    rows = {}
    for line in (0, 1):
        first, terminal = job['first'][line], job['terminal'][line]
        host_ns = terminal[1] - first[1]
        require(host_ns > 0, 'negative event span')
        rows[line] = dict(first_tick=first[2], terminal_tick=terminal[2],
                          tick_span=(terminal[2] - first[2]) & 0xffffffff,
                          host_span_ns=host_ns, first_ns=first[1], terminal_ns=terminal[1])
    return dict(tag=tag, id=job['id'], spans=rows,
                lines_agree_first=rows[0]['first_tick'] == rows[1]['first_tick'],
                lines_agree_terminal=rows[0]['terminal_tick'] == rows[1]['terminal_tick'])


def check_sample(sample):
    require(sample['submissions'] == 1 and len(sample['profile']) == 1 and
            sample['host_start_ns'] <= sample['host_end_ns'] and
            sample['run_ns'] >= sample['profile'][0]['blocking_ns'] and
            sample['run_ns'] <= sample['host_end_ns'] - sample['host_start_ns'],
            'calibration submission sample')
    check_profile(sample['profile'][0])


def cap_width(k):
    """Largest 32-column tile width the 64 MiB padded FP16 cap allows."""
    return (64 * 2**20 // (2 * k)) // 32 * 32


def validate_plan(label, plan, n, k):
    tiles = plan['tiles']
    require((plan['n'], plan['k']) == (n, k) and
            plan['tile_count'] == len(tiles) and plan['chunks'] >= 1 and
            0 < len(tiles), f'{label}: unexpected plan')
    require(all(t['split'] == 0 and 0 <= t['col'] <= n - t['n'] and
                0 <= t['inner'] <= k - t['k'] and
                t['n'] > 0 and t['k'] > 0 and t['pitch_n'] >= t['n'] and
                t['pitch_k'] >= t['k'] and
                t['pitch_n'] % 32 == t['pitch_k'] % 32 == 0 and
                t['padded_weight_bytes'] == t['pitch_n'] * t['pitch_k'] * 2 and
                t['weight_buffer_bytes'] == t['padded_weight_bytes']
                for t in tiles), f'{label}: invalid tile metadata')
    # Tiles partition the N x K rectangle whether the runtime split on N or K:
    # each inner chunk's columns tile [0, N), and the chunks tile [0, K).
    require(sum(t['n'] * t['k'] for t in tiles) == n * k,
            f'{label}: tile coverage')
    covered = 0
    for inner in sorted({t['inner'] for t in tiles}):
        require(inner == covered, f'{label}: inner coverage')
        group = sorted((t for t in tiles if t['inner'] == inner),
                       key=lambda t: t['col'])
        widths = {t['k'] for t in group}
        require(len(widths) == 1 and group[0]['col'] == 0 and
                all(b['col'] == a['col'] + a['n'] for a, b in zip(group, group[1:])) and
                group[-1]['col'] + group[-1]['n'] == n,
                f'{label}: column coverage')
        covered += widths.pop()
    require(covered == k, f'{label}: inner coverage')
    if label == 'capped':
        require(max(t['padded_weight_bytes'] for t in tiles) <= 64 * 2**20,
                'capped tile exceeds limit')
        if k <= 4096:
            width = min(n, cap_width(k))
            expected = [(n, k)] if n <= width else [(width, k), (n - width, k)]
            require([(t['n'], t['k']) for t in tiles] == expected,
                    'capped tile plan')
    return plan


def analyze_calibration(capture, before_text, events_text):
    require(capture['schema'] == CALIBRATION_SCHEMA and
            capture['driver_build_id'] == T6_BUILD_ID and
            capture['profile_submit'] == 'enabled' and
            capture['poll_sleep_us'] == 1 and
            capture['library'] == CAL_LIBRARY and
            capture['library_sha256'] == CAL_LIBRARY_SHA256 and
            capture['device'] == 'apple,t8103' and
            isinstance(capture['kernel'], str) and capture['kernel'] and
            capture['workload']['shape'] == list(WORKLOAD) and
            len(capture['workload']['output_sha256']) == 64,
            'capture identity')
    validate_plan('capped', capture['plan'], WORKLOAD[1], WORKLOAD[2])
    require(parse_records(before_text) == [], 'ring not empty at start')
    jobs = parse_records(events_text)
    require(len(capture['rounds']) == ROUNDS, 'round count')
    warm = capture['warmups']
    require(warm['profile_events'] == 0, 'warmup recording state')
    check_phase_stats(warm, WARMUPS)
    require(len(warm['samples']) == WARMUPS, 'warmup count')
    for sample in warm['samples']:
        check_sample(sample)
    by_mode = calibration_samples(capture)
    round_ids = [entry['round'] for entry in capture['rounds']]
    require(round_ids == list(range(ROUNDS)), 'round ids')
    require([entry['order'] for entry in capture['rounds']] ==
            [['off', 'on'] if rid % 2 == 0 else ['on', 'off']
             for rid in range(ROUNDS)], 'round order')
    busy = {'off': 0, 'on': 0}
    for entry in capture['rounds']:
        for mode in ('off', 'on'):
            phase = entry['phases'][mode]
            delta = check_phase_stats(phase, JOBS_PER_PHASE)
            for sample in phase['samples']:
                check_sample(sample)
            busy[mode] += delta
    suspend, wrap = capture['suspend'], capture['wrap']
    require(suspend['runtime_status_before'] == 'active' and
            suspend['runtime_status_at_suspend'] == 'suspended' and
            suspend['runtime_status_after'] == 'active' and
            suspend['control'] == 'auto' and
            suspend['idle_ns'] >= SUSPEND_IDLE_NS and
            wrap['runtime_status_before'] == 'active' and
            wrap['control_during_gap'] == 'on' and
            wrap['runtime_status_at_end'] == 'active' and
            wrap['runtime_status_after'] == 'active' and
            wrap['idle_ns'] >= GAP_NS, 'gap power state')
    gap_samples = []
    for gap_name in ('suspend', 'wrap'):
        gap = capture[gap_name]
        check_phase_stats(gap, 2)
        for position in ('before', 'after'):
            sample = gap['work_' + position]
            check_sample(sample)
            gap_samples.append((gap_name + '.' + position, sample))
    entries = [(f"round{sample['round']}.on.{sample['index']}", sample)
               for sample in by_mode['on']]
    entries += gap_samples
    entries.sort(key=lambda item: item[1]['host_start_ns'])
    require(len(entries) == len(jobs), 'recorded ring job count')
    require(all(a[1]['host_start_ns'] <= b[1]['host_start_ns']
                for a, b in zip(entries, entries[1:])), 'host sample order')
    span_rows, tag_to_job = [], {}
    for (tag, sample), job in zip(entries, jobs):
        require(sample['host_start_ns'] <= job['b_ns'] <= job['f_ns'] <= sample['host_end_ns'],
                'ring job outside host call')
        row = job_spans(tag, job)
        span_rows.append(row)
        tag_to_job[tag] = job
    rounds_indices = [i for i, (tag, _) in enumerate(entries) if tag.startswith('round')]
    clock = clock_interval(jobs, rounds_indices)
    gaps = {}
    for gap_name in ('suspend', 'wrap'):
        gaps[gap_name] = analyze_gap(tag_to_job[gap_name + '.before'],
                                     tag_to_job[gap_name + '.after'], clock)
        gaps[gap_name]['capture_state'] = {
            key: value for key, value in capture[gap_name].items()
            if key not in ('work_before', 'work_after', 'stats_before', 'stats_after')}
    off = summarize_mode(by_mode['off'], round_ids)
    on = summarize_mode(by_mode['on'], round_ids)
    paired = {}
    for key in STAGE_KEYS:
        differences = [on['round_medians'][str(rid)][key] -
                       off['round_medians'][str(rid)][key] for rid in round_ids]
        paired[key] = dict(median_diff_ns=median(differences),
                           round_diffs_ns=differences,
                           pooled_diff_ns=on[key] - off[key])
    spans = [r['spans'][0]['tick_span'] for r in span_rows]
    all_stats_before, all_stats_after = (parse_stats(capture['stats_before']),
                                         parse_stats(capture['stats_after']))
    require(all_stats_before['in_flight'] == all_stats_after['in_flight'] == 0 and
            all_stats_after['jobs'] - all_stats_before['jobs'] ==
            WARMUPS + ROUNDS * 2 * JOBS_PER_PHASE + 4, 'total stats delta')
    return dict(schema='freeane-m1-tm-calibration-analysis-v1',
                jobs=len(jobs), stale_records=sum(len(j['stale']) for j in jobs),
                kernel=capture['kernel'], library_sha256=capture['library_sha256'],
                workload=capture['workload'],
                stats=dict(jobs=all_stats_after['jobs'] - all_stats_before['jobs'],
                           busy_ns=all_stats_after['busy_ns'] - all_stats_before['busy_ns'],
                           phase_busy_ns=busy),
                overhead=dict(off=off, on=on, paired=paired),
                clock=clock, job_spans=span_rows,
                event_lines=event_line_distribution(jobs),
                span_tick_median=median(spans), span_tick_max=max(spans),
                lines_agree=dict(first=sum(r['lines_agree_first'] for r in span_rows),
                                 terminal=sum(r['lines_agree_terminal'] for r in span_rows)),
                gaps=gaps)


def capture_slots(shapes, repeats, schedule=None):
    """(N, K, iteration) execution order.

    Without a schedule each shape runs all its repeats consecutively, as in the
    original matrix.  A schedule is one repeat's shape order; it is replayed
    ``repeats`` times and each shape's iteration counts its occurrences.
    """
    shapes = tuple(shapes)
    require(shapes and len(set(shapes)) == len(shapes), 'capture shapes')
    require(isinstance(repeats, int) and repeats >= 1, 'capture repeats')
    if schedule is None:
        return [(n, k, iteration) for n, k in shapes
                for iteration in range(repeats)]
    try:
        schedule = tuple(tuple(shape) for shape in schedule)
    except TypeError:
        raise ValueError('capture schedule') from None
    require(schedule and all(len(shape) == 2 for shape in schedule) and
            len(schedule) >= len(shapes) and set(schedule) == set(shapes),
            'capture schedule')
    occurrences = {shape: 0 for shape in shapes}
    slots = []
    for _ in range(repeats):
        for shape in schedule:
            slots.append((shape[0], shape[1], occurrences[shape]))
            occurrences[shape] += 1
    return slots


def interleaved_schedule(shapes, reference):
    """One repeat alternating the reference with every other shape."""
    shapes = tuple(shapes)
    require(reference in shapes and len(shapes) >= 2, 'interleaved schedule')
    return tuple(item for shape in shapes if shape != reference
                 for item in (reference, shape))


def analyze_attribution(capture, before_text, events_text, shapes=SHAPES,
                        repeats=ATTRIBUTION_REPEATS, warmups=ATTRIBUTION_WARMUPS,
                        runtimes=ATTRIBUTION_RUNTIMES,
                        input_modes=('default',)):
    """Historical attribution always requires the original telemetry build."""
    return _analyze_attribution(capture, before_text, events_text, shapes, repeats,
                                warmups, runtimes, input_modes, T6_BUILD_ID, False)


def _analyze_attribution(capture, before_text, events_text, shapes, repeats,
                         warmups, runtimes, input_modes, expected_build_id, trial):
    shapes = tuple(tuple(shape) for shape in shapes)
    runtimes = tuple(runtimes)
    input_modes = tuple(input_modes)
    require(runtimes and len(set(runtimes)) == len(runtimes) and
            set(runtimes) <= set(RUNTIME_LIBRARIES), 'runtime selection')
    require(input_modes and len(set(input_modes)) == len(input_modes) and
            set(input_modes) <= set(INPUT_MODES), 'input mode selection')
    require(capture['schema'] == ATTRIBUTION_SCHEMA and
            capture['driver_build_id'] == expected_build_id and
            capture['profile_submit'] == 'enabled' and
            capture['poll_sleep_us'] == 1 and
            capture['device'] == 'apple,t8103' and
            isinstance(capture['kernel'], str) and capture['kernel'] and
            capture['shapes'] == [list(shape) for shape in shapes] and
            capture['repeats'] == repeats and
            capture['warmups'] == warmups and
            tuple(capture.get('input_modes', ('default',))) == input_modes,
            'capture identity')
    require(set(capture['libraries']) == set(runtimes), 'runtime set')
    for label in runtimes:
        require(capture['libraries'][label]['library_sha256'] ==
                RUNTIME_LIBRARIES[label][1], 'runtime hash')
    jobs = _new_jobs(before_text, events_text, trial)
    cases = sorted(capture['cases'], key=lambda case: case['call']['host_start_ns'])
    if trial:
        require(cases == capture['cases'], 'trial execution order')
    slots = capture_slots(shapes, repeats, capture.get('schedule'))
    expected_order = [
        (n, k, label, iteration, mode)
        for n, k, iteration in slots
        for label in (runtimes if iteration % 2 == 0
                      else tuple(reversed(runtimes)))
        for mode in input_modes
    ]
    seen = {(case['n'], case['k'], case['runtime'], case['iteration'],
             case.get('input', 'default'))
            for case in cases}
    expected_cases = {(n, k, label, iteration, mode)
                      for n, k, iteration in slots
                      for label in runtimes for mode in input_modes}
    require(seen == expected_cases and len(cases) == len(expected_cases),
            'incomplete attribution matrix')
    require([(case['n'], case['k'], case['runtime'], case['iteration'],
              case.get('input', 'default'))
             for case in cases] == expected_order, 'attribution case order')
    by_shape = {}
    for case in cases:
        label, n, k = case['runtime'], case['n'], case['k']
        mode = case.get('input', 'default')
        require(case['storage_MiB'] == 2 * n * k / 2**20 and
                case['output_verified'] is True and
                len(case['output_sha256']) == 64, 'case identity')
        by_shape.setdefault((n, k, mode), set()).add(case['output_sha256'])
        plan = validate_plan(label, case['plan'], n, k)
        call = case['call']
        require(call['host_start_ns'] <= call['host_end_ns'] and
                call['run_ns'] >= sum(p['blocking_ns'] for p in call['profile']) and
                call['run_ns'] <= call['host_end_ns'] - call['host_start_ns'] and
                call['submissions'] == plan['tile_count'] == len(call['profile']) and
                case['warmup_submissions'] == plan['tile_count'], 'call plan mismatch')
        for profile in call['profile']:
            check_profile(profile)
    require(all(len(hashes) == 1 for hashes in by_shape.values()) and
            set(by_shape) == {(n, k, mode) for n, k in shapes
                              for mode in input_modes},
            'inconsistent attribution outputs')
    ordered = []
    for case in cases:
        for tile in range(case['call']['submissions']):
            ordered.append((case, tile))
    require(len(ordered) == len(jobs), 'attribution ring job count')
    rows, index = [], 0
    for case, tile in ordered:
        job = jobs[index]
        index += 1
        call = case['call']
        require(call['host_start_ns'] <= job['b_ns'] <= job['f_ns'] <= call['host_end_ns'],
                'ring job outside host call')
        span = job_spans(f"job{job['id']}", job)
        phases = phase_spans(job)
        final = [phase for phase in phases[1]
                 if phase['from_info'] == FINAL_PHASE_INFO and
                 phase['to_info'] == TERMINAL_INFO]
        require(len(final) == 1, 'final phase')
        profile = call['profile'][tile]
        plan_tile = case['plan']['tiles'][tile]
        rows.append(dict(runtime=case['runtime'], n=case['n'], k=case['k'],
                         iteration=case['iteration'],
                         input=case.get('input', 'default'), tile=tile,
                         tile_n=plan_tile['n'], tile_k=plan_tile['k'],
                         col=plan_tile['col'], inner=plan_tile['inner'],
                         pitch_n=plan_tile['pitch_n'], pitch_k=plan_tile['pitch_k'],
                         begin_ns=job['b_ns'], finish_ns=job['f_ns'],
                         padded_weight_bytes=plan_tile['padded_weight_bytes'],
                         wait_ns=profile['wait_ns'],
                         blocking_ns=profile['blocking_ns'],
                         final_tick_span=final[0]['tick_span'],
                         final_host_ns=final[0]['host_ns'],
                         ring=span))
    stats_before, stats_after = (parse_stats(capture['stats_before']),
                                 parse_stats(capture['stats_after']))
    expected_jobs = sum(case['call']['submissions'] + case['warmup_submissions']
                        for case in capture['cases'])
    require(stats_before['in_flight'] == stats_after['in_flight'] == 0 and
            stats_after['jobs'] - stats_before['jobs'] == expected_jobs,
            'attribution stats delta')
    # Shape setup can exceed a wrap at the conservative 10 GHz ceiling.
    # Bound the same clock on the first (single-tile) shape before
    # checking every transition, including the gaps between shapes.
    count = max(3, repeats * len(runtimes) * len(input_modes))
    require(count <= len(jobs), 'clock calibration needs three jobs')
    seed = clock_interval(jobs, list(range(count)))
    clock = clock_interval(jobs, list(range(len(jobs))), math.ceil(seed['max_hz']))
    clock['initial_interval'] = seed
    summaries = []
    for case in cases:
        summaries.append(dict(runtime=case['runtime'], n=case['n'], k=case['k'],
                              iteration=case['iteration'],
                              storage_MiB=case['storage_MiB'],
                              tiles=case['plan']['tile_count'],
                              tile_widths=[t['n'] for t in case['plan']['tiles']],
                              submissions=case['call']['submissions'],
                              run_ns=case['call']['run_ns'],
                              profiles=case['call']['profile'],
                              output_sha256=case['output_sha256']))
    return dict(schema='freeane-m1-tm-attribution-analysis-v1',
                jobs=len(jobs), stale_records=sum(len(j['stale']) for j in jobs),
                 kernel=capture['kernel'], clock=clock,
                events_sha256=sha256(events_text.encode()).hexdigest(),
                capture_sha256=_digest(capture),
                stats=dict(jobs=stats_after['jobs'] - stats_before['jobs'],
                           busy_ns=stats_after['busy_ns'] - stats_before['busy_ns']),
                event_lines=event_line_distribution(jobs),
                phases=phase_distribution(jobs),
                cases=summaries, tiles=rows,
                lines_agree=dict(
                    first=sum(row['ring']['lines_agree_first'] for row in rows),
                    terminal=sum(row['ring']['lines_agree_terminal'] for row in rows)))


def join_telemetry(analysis, stream):
    """Attach raw samples to validated TM tiles. No scale or wrap inference.

    IDs restart on each ring reset. Bind to the exact event dump and require
    timestamps from the same host clock inside the B..F markers.
    """
    require(analysis['schema'] in JOINABLE_ANALYSIS_SCHEMAS and
            stream['events_sha256'] == analysis['events_sha256'], 'wrong TM trace')
    require(type(stream['lost']) is int and stream['lost'] == 0, 'telemetry loss')
    samples = {}
    for sample in stream['samples']:
        key = sample['id']
        require(type(key) is int and key > 0 and key not in samples,
                'ambiguous submission')
        require(sample['overflow'] is False and sample['reset'] is False,
                'invalid counter state')
        require(not sample.get('read_error'), 'counter read error')
        raw = sample['raw']
        require(isinstance(raw, dict) and raw and
                all(isinstance(k, str) and k and type(v) is int and
                    0 <= v < 1 << 64 for k, v in raw.items()),
                'invalid raw sample')
        samples[key] = sample
    tiles = analysis['tiles']
    require(len(samples) == len(tiles) == analysis['jobs'] > 0, 'sample count')
    fields = next(iter(samples.values()))['raw'].keys()
    joined = []
    for tile in tiles:
        ring = tile['ring']
        require(ring['lines_agree_first'] and ring['lines_agree_terminal'],
                'IRQ disagreement')
        sample = samples.pop(ring['id'], None)
        require(sample is not None and sample['raw'].keys() == fields,
                'missing submission or counter')
        require(type(sample['ns']) is int and
                tile['begin_ns'] <= sample['ns'] <= tile['finish_ns'],
                'sample outside submission')
        joined.append(dict(tile, telemetry=sample))
    return joined


PERF_NAMES = ('ANE_NE_NOMINAL_CYCLES', 'ANE_NE_THROTTLE_CYCLES',
              'ANE_NE_COMPUTE_CYCLES', 'ANE_NE_INPUT_STALL_CYCLE',
              'ANE_NE_OUTPUT_STALL_CYCLES', 'ANE_NE_KERNEL_STALL_CYCLES',
              'ANE_L2_THROTTLE_CYCLES', 'ANE_DMA_READWRITE_BYTES',
              'ANE_DMA_READ_BYTES', 'ANE_DPE_ENERGY')
PERF_HEADER = re.compile(r'# captured=(\d+) lost=(\d+) capacity=(\d+) head=(\d+)')
PERF_SAMPLE = re.compile(r'sample (\d+) id (\d+) ns (\d+) mask (0x[0-9a-f]+|0) status (0x[0-9a-f]+|0) paired ([01])')
PERF_DESCRIPTOR = re.compile(r'([sd])(\d+) ([A-Z][A-Z0-9_]+) ([0-9a-f]+)')
PERF_PAIR_HEADER = re.compile(r'# mask=(0x[0-9a-f]+|0) status=(0x[0-9a-f]+|0)')
PERF_PAIR_CONFIG = re.compile(r'cfg ANE_PERF_CONFIG ([0-9a-f]{1,16})')
PERF_PAIR_VALUE = re.compile(r'([ab])(\d+) ([A-Z][A-Z0-9_]+) ([0-9a-f]+)')
U64_LIMIT = 1 << 64


def parse_perf_dump(text, events_sha256=None):
    """Parse the driver's ane_perf debugfs dump into the join stream.

    Raw values only: each descriptor keeps its pre- and post-submission
    64-bit read (Apple's static M1 path). `delta` is set only for paired
    samples whose values did not decrease; an unverified status bit means
    width and reset semantics are not established. Status bits are split
    into reset, overflow, read error and unverified. Pass the exact TM text
    hash to bind the dump to a trace; no scale, wrap or delta inference
    happens here.
    """
    lines = text.splitlines()
    require(lines, 'empty perf dump')
    match = PERF_HEADER.fullmatch(lines[0])
    require(match, 'perf header')
    captured, lost, capacity, head = map(int, match.groups())
    require(capacity > 0 and captured == head and
            lost == max(0, head - capacity), 'perf ring counts')
    samples = []
    for line in lines[1:]:
        match = PERF_SAMPLE.fullmatch(line)
        if match:
            seq, key, ns, mask, status, paired = match.groups()
            require(seq == str(len(samples) + max(0, head - capacity)), 'sample order')
            key, ns, mask, status = int(key), int(ns), int(mask, 16), int(status, 16)
            require(key > 0, 'sample identity')
            require(mask < 1 << len(PERF_NAMES), 'sample mask')
            require(status & ~0xf == 0, 'status bits')
            require(not samples or key > samples[-1]['id'], 'sample identity')
            samples.append(dict(seq=int(seq), id=key, ns=ns, mask=mask,
                                status=status, reset=bool(status & 1),
                                overflow=bool(status & 2),
                                read_error=bool(status & 4),
                                unverified=bool(status & 8),
                                paired=paired == '1', start={}, raw={}))
            continue
        match = PERF_DESCRIPTOR.fullmatch(line)
        require(match and samples, 'perf descriptor')
        direction, index, name, value = match.groups()
        index, value = int(index), int(value, 16)
        current = samples[-1]
        require(index < len(PERF_NAMES) and current['mask'] >> index & 1 and
                name == PERF_NAMES[index] and value < U64_LIMIT,
                'descriptor identity')
        values = current['start'] if direction == 's' else current['raw']
        require(name not in values, 'duplicate descriptor')
        if direction == 'd':
            require(current['paired'] and name in current['start'],
                    'unpaired end read')
        values[name] = value
    require(len(samples) == min(head, capacity), 'sample count')
    for sample in samples:
        require(len(sample['start']) <= sample['mask'].bit_count(), 'start count')
        if sample['paired']:
            require(sample['raw'].keys() == sample['start'].keys() and
                    len(sample['raw']) == sample['mask'].bit_count(),
                    'descriptor count')
        else:
            require(not sample['raw'], 'unpaired sample')
    parsed = dict(captured=captured, lost=lost, capacity=capacity, head=head,
                  samples=[dict(id=s['id'], ns=s['ns'], reset=s['reset'],
                                overflow=s['overflow'],
                                read_error=s['read_error'],
                                unverified=s['unverified'], paired=s['paired'],
                                start=s['start'], raw=s['raw'],
                                delta=None if not s['paired'] or s['read_error'] or
                                any(s['raw'][n] < s['start'][n]
                                    for n in s['raw']) else
                                {n: s['raw'][n] - s['start'][n]
                                 for n in s['raw']})
                           for s in samples])
    if events_sha256 is not None:
        require(isinstance(events_sha256, str) and len(events_sha256) == 64 and
                all(c in '0123456789abcdef' for c in events_sha256),
                'events hash')
        parsed['events_sha256'] = events_sha256
    return parsed


def parse_perf_pair(text):
    """Parse the driver's idle two-read calibration dump.

    Each selected descriptor is read twice with no intervening work. The
    verdict is ``persistent`` for equal nonzero values, ``clears`` when the
    second read is zero, ``inconclusive`` for two zeros and ``changed`` for
    any other pair. Descriptor identity and 64-bit range are enforced. An
    optional ``cfg`` line carries the read-only config register, which
    separates disabled counters from enabled counters that read zero.
    """
    lines = text.splitlines()
    require(lines, 'empty pair dump')
    match = PERF_PAIR_HEADER.fullmatch(lines[0])
    require(match, 'pair header')
    mask, status = int(match.group(1), 16), int(match.group(2), 16)
    require(mask < 1 << len(PERF_NAMES) and status & ~0xf == 0, 'pair header')
    reads, config = {}, None
    for line in lines[1:]:
        match = PERF_PAIR_CONFIG.fullmatch(line)
        if match:
            require(config is None, 'duplicate config')
            config = int(match.group(1), 16)
            continue
        match = PERF_PAIR_VALUE.fullmatch(line)
        require(match, 'pair value')
        side, index, name, value = match.groups()
        index, value = int(index), int(value, 16)
        require(index < len(PERF_NAMES) and mask >> index & 1 and
                name == PERF_NAMES[index] and value < U64_LIMIT, 'pair identity')
        require(side not in reads.setdefault(index, {}), 'duplicate pair read')
        reads[index][side] = value
    require(set(reads) == {index for index in range(len(PERF_NAMES))
                           if mask >> index & 1}, 'pair count')
    counters = {}
    for index, pair in reads.items():
        require(set(pair) == {'a', 'b'}, 'incomplete pair')
        first, second = pair['a'], pair['b']
        verdict = ('inconclusive' if first == second == 0 else
                   'persistent' if first == second else
                   'clears' if first and not second else 'changed')
        counters[PERF_NAMES[index]] = dict(first=first, second=second,
                                          verdict=verdict)
    return dict(mask=mask, status=status, unverified=bool(status & 8),
                read_error=bool(status & 4), config=config, counters=counters)


def analyze_sweep(capture, before_text, events_text):
    """Validate a recorded sweep and analyze every shape it contains."""
    shapes = tuple(tuple(shape) for shape in capture.get('shapes', ()))
    require(len(shapes) >= SWEEP_MIN_SHAPES and len(set(shapes)) == len(shapes) and
            all(len(shape) == 2 and 0 < shape[0] and 0 < shape[1] and
                shape[0] % 32 == shape[1] % 32 == 0 and
                shape[0] * shape[1] * 2 <= SWEEP_MAX_WEIGHT_BYTES
                for shape in shapes), 'sweep shapes')
    require(isinstance(capture.get('repeats'), int) and 1 <= capture['repeats'] <= 4 and
            capture.get('warmups') == 1, 'sweep repeats')
    libraries = capture.get('libraries')
    require(isinstance(libraries, dict) and libraries, 'sweep runtimes')
    runtimes = tuple(label for label in ATTRIBUTION_RUNTIMES if label in libraries)
    require(set(runtimes) == set(libraries), 'sweep runtimes')
    input_modes = tuple(capture.get('input_modes', ('default',)))
    require(input_modes and set(input_modes) <= set(INPUT_MODES), 'sweep input modes')
    result = analyze_attribution(capture, before_text, events_text, shapes=shapes,
                                 repeats=capture['repeats'],
                                 warmups=capture['warmups'], runtimes=runtimes,
                                 input_modes=input_modes)
    result['shape_summary'] = shape_summary(result['tiles'])
    result['predictions'] = check_predictions(result['shape_summary'])
    result['schema'] = 'freeane-m1-tm-sweep-analysis-v1'
    return result


def analyze_trial(capture, before_text, events_text, manifest, module_sha256,
                  shapes=SHAPES, repeats=ATTRIBUTION_REPEATS,
                  warmups=ATTRIBUTION_WARMUPS, runtimes=ATTRIBUTION_RUNTIMES,
                  input_modes=('default',)):
    """Analyze a trial capture authorized by an exact, reviewed manifest.

    The historical entry point keeps its T6_BUILD_ID pin. This one accepts
    the manifest's driver build ID only after verify_trial_manifest() matches
    every bound field, and tags the result with the manifest digest.
    """
    verify_trial_manifest(manifest, capture, module_sha256)
    result = _analyze_attribution(
        capture, before_text, events_text, shapes=shapes, repeats=repeats,
        warmups=warmups, runtimes=runtimes, input_modes=input_modes,
        expected_build_id=manifest['driver_build_id'], trial=True)
    result['trial_manifest_sha256'] = sha256(
        json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()
    ).hexdigest()
    result['schema'] = TRIAL_ANALYSIS_SCHEMA
    return result


def shape_summary(tiles):
    """Median final-interval ticks and cost per MiB for each shape and runtime."""
    calls = {}
    for row in tiles:
        key = (row['runtime'], row['n'], row['k'], row['iteration'], row['input'])
        call = calls.setdefault(key, dict(ticks=0, bytes=0, tiles=0))
        call['ticks'] += row['final_tick_span']
        call['bytes'] += row['padded_weight_bytes']
        call['tiles'] += 1
    grouped = {}
    for (label, n, k, _, mode), call in calls.items():
        grouped.setdefault((label, n, k, mode), []).append(call)
    summary = []
    for (label, n, k, mode), entries in sorted(
            grouped.items(), key=lambda item: (item[0][0], item[0][1] * item[0][2],
                                               item[0][3])):
        require(len({(e['bytes'], e['tiles']) for e in entries}) == 1,
                'inconsistent sweep call')
        ticks = median(e['ticks'] for e in entries)
        mib = entries[0]['bytes'] / 2**20
        summary.append(dict(runtime=label, n=n, k=k, input=mode, storage_MiB=mib,
                            tiles=entries[0]['tiles'], median_final_ticks=ticks,
                            ticks_per_MiB=ticks / mib))
    return summary


# Frozen final-interval ranges from the archived 64-72 MiB matmul jobs, keyed by
# the exact shape they were recorded on.  They are checked, never widened.
FROZEN_PREDICTIONS = {
    (8192, 4096): (36_672, 37_777),
    (8704, 4096): (64_656, 64_980),
    (9216, 4096): (97_814, 98_546),
}


def check_predictions(summary):
    """Compare uncapped single-tile measurements with the frozen ranges."""
    rows = []
    for entry in summary:
        key = (entry['n'], entry['k'])
        predicted = FROZEN_PREDICTIONS.get(key)
        if (predicted is None or entry['runtime'] != 'matched-uncapped' or
                entry['tiles'] != 1 or entry['input'] != 'default'):
            continue
        lo, hi = predicted
        rows.append(dict(n=entry['n'], k=entry['k'],
                         storage_MiB=entry['storage_MiB'],
                         measured_ticks=entry['median_final_ticks'],
                         predicted_ticks=[lo, hi],
                         within_range=lo <= entry['median_final_ticks'] <= hi))
    return rows


def density_summary(summary):
    """Dense versus single-active-row medians at fixed weights (E3)."""
    by_mode = {entry['input']: entry['median_final_ticks']
               for entry in summary if entry['runtime'] == E3_RUNTIMES[0]}
    require(set(by_mode) == set(E3_INPUT_MODES) and
            all(ticks > 0 for ticks in by_mode.values()), 'density modes')
    ratio = by_mode['dense'] / by_mode['single-row']
    return dict(median_final_ticks=by_mode, dense_over_single_row=ratio,
                within_bandwidth_band=0.97 <= ratio <= 1.03)


def analyze_density(capture, before_text, events_text):
    """Validate E3 and report the input-density ratio."""
    result = analyze_attribution(capture, before_text, events_text,
                                 shapes=E3_SHAPES, repeats=E3_REPEATS,
                                 runtimes=E3_RUNTIMES,
                                 input_modes=E3_INPUT_MODES)
    result['density'] = density_summary(shape_summary(result['tiles']))
    result['schema'] = 'freeane-m1-tm-density-analysis-v1'
    return result


def final_tick_span(job):
    """Ticks in the last line-1 interval, from the final phase to the terminal."""
    final = [phase for phase in phase_spans(job)[1]
             if phase['from_info'] == FINAL_PHASE_INFO and
             phase['to_info'] == TERMINAL_INFO]
    require(len(final) == 1, 'final phase')
    return final[0]['tick_span']


def capture_identity(capture, schema, shape, repeats, warmups):
    require(capture['schema'] == schema and
            capture['driver_build_id'] == T6_BUILD_ID and
            capture['profile_submit'] == 'enabled' and
            capture['poll_sleep_us'] == 1 and capture['device'] == 'apple,t8103' and
            isinstance(capture['kernel'], str) and capture['kernel'] and
            capture['shape'] == list(shape) and
            capture['repeats'] == repeats and capture['warmups'] == warmups and
            capture['library_sha256'] == RUNTIME_LIBRARIES['matched-uncapped'][1],
            'capture identity')


def stats_delta(capture):
    stats_before, stats_after = (parse_stats(capture['stats_before']),
                                 parse_stats(capture['stats_after']))
    expected = sum(case['call']['submissions'] + case['warmup_submissions']
                   for case in capture['cases'])
    require(stats_before['in_flight'] == stats_after['in_flight'] == 0 and
            stats_after['jobs'] - stats_before['jobs'] == expected,
            'capture stats delta')


def analyze_reuse(capture, before_text, events_text):
    """Validate an E4 reuse capture and pair the two buffer schedules."""
    capture_identity(capture, REUSE_SCHEMA, REUSE_SHAPE, REUSE_REPEATS, REUSE_WARMUPS)
    require(capture['modes'] == ['single', 'alternating'], 'capture identity')
    validate_plan('matched-uncapped', capture['plan'], *REUSE_SHAPE)
    require(parse_records(before_text) == [], 'ring not empty at start')
    jobs = parse_records(events_text)
    cases = sorted(capture['cases'], key=lambda case: case['call']['host_start_ns'])
    expected = [(iteration, mode) for iteration in range(REUSE_REPEATS)
                for mode in (('single', 'alternating') if iteration % 2 == 0
                             else ('alternating', 'single'))]
    require([(case['iteration'], case['mode']) for case in cases] == expected,
            'reuse case order')
    require(len(jobs) == len(cases), 'reuse ring job count')
    rows = []
    for case, job in zip(cases, jobs):
        call = case['call']
        require(call['host_start_ns'] <= job['b_ns'] <= job['f_ns'] <=
                call['host_end_ns'], 'ring job outside host call')
        require(call['submissions'] == 1 == len(call['profile']) and
                case['warmup_submissions'] == REUSE_WARMUPS and
                len(case['output_sha256']) == 64,
                'reuse call plan mismatch')
        check_profile(call['profile'][0])
        rows.append(dict(mode=case['mode'], iteration=case['iteration'],
                         final_tick_span=final_tick_span(job),
                         wait_ns=call['profile'][0]['wait_ns'],
                         blocking_ns=call['profile'][0]['blocking_ns']))
    stats_delta(capture)
    seed = clock_interval(jobs, list(range(min(len(jobs), 6))))
    clock = clock_interval(jobs, list(range(len(jobs))), math.ceil(seed['max_hz']))
    clock['initial_interval'] = seed
    require(len({case['output_sha256'] for case in cases}) == 1,
            'inconsistent reuse outputs')
    by_mode = {mode: [row['final_tick_span'] for row in rows if row['mode'] == mode]
               for mode in ('single', 'alternating')}
    paired = []
    for iteration in range(REUSE_REPEATS):
        single = next(row['final_tick_span'] for row in rows
                      if row['iteration'] == iteration and row['mode'] == 'single')
        alternating = next(row['final_tick_span'] for row in rows
                           if row['iteration'] == iteration and row['mode'] == 'alternating')
        paired.append(dict(iteration=iteration, single=single,
                           alternating=alternating, ratio=alternating/single))
    return dict(schema='freeane-m1-tm-reuse-analysis-v1', jobs=len(jobs),
                stale_records=sum(len(job['stale']) for job in jobs),
                kernel=capture['kernel'], clock=clock,
                event_lines=event_line_distribution(jobs),
                medians_ticks={mode: median(values)
                               for mode, values in by_mode.items()},
                ratio_median=median(row['ratio'] for row in paired),
                paired=paired, rows=rows)


def analyze_composition(capture, before_text, events_text):
    """Validate an E5 split-composition capture and compare its totals."""
    capture_identity(capture, COMPOSITION_SCHEMA, COMPOSITION_SHAPE,
                     COMPOSITION_REPEATS, COMPOSITION_WARMUPS)
    configs = tuple((name, tuple(widths)) for name, widths in capture['configs'])
    require(configs == COMPOSITION_CONFIGS, 'composition configs')
    require(all(sum(widths) * COMPOSITION_SHAPE[1] * 2 == 72 * 2**20
                for _, widths in configs), 'composition weight bytes')
    require(parse_records(before_text) == [], 'ring not empty at start')
    jobs = parse_records(events_text)
    cases = sorted(capture['cases'], key=lambda case: case['call']['host_start_ns'])
    expected = []
    for iteration in range(COMPOSITION_REPEATS):
        rotation = iteration % len(configs)
        for name, widths in configs[rotation:] + configs[:rotation]:
            for part in range(len(widths)):
                expected.append((iteration, name, part))
    require([(case['iteration'], case['config'], case['part'])
             for case in cases] == expected, 'composition case order')
    require(len(jobs) == len(cases), 'composition ring job count')
    rows = []
    widths_by_config = dict(configs)
    for case, job in zip(cases, jobs):
        widths = widths_by_config[case['config']]
        require(0 <= case['part'] < len(widths) and
                case['width'] == widths[case['part']], 'composition part identity')
        plan = validate_plan('matched-uncapped', case['plan'],
                             case['width'], COMPOSITION_SHAPE[1])
        call = case['call']
        require(call['host_start_ns'] <= job['b_ns'] <= job['f_ns'] <=
                call['host_end_ns'], 'ring job outside host call')
        require(call['submissions'] == plan['tile_count'] == len(call['profile']) and
                case['warmup_submissions'] == COMPOSITION_WARMUPS * plan['tile_count'] and
                len(case['output_sha256']) == 64,
                'composition call plan mismatch')
        check_profile(call['profile'][0])
        rows.append(dict(config=case['config'], iteration=case['iteration'],
                         part=case['part'], width=case['width'],
                         final_tick_span=final_tick_span(job),
                         wait_ns=call['profile'][0]['wait_ns'],
                         blocking_ns=call['profile'][0]['blocking_ns']))
    stats_delta(capture)
    seed = clock_interval(jobs, list(range(min(len(jobs), 6))))
    clock = clock_interval(jobs, list(range(len(jobs))), math.ceil(seed['max_hz']))
    clock['initial_interval'] = seed
    hashes = {}
    for case in cases:
        hashes.setdefault((case['config'], case['part']), set()).add(
            case['output_sha256'])
    require(all(len(values) == 1 for values in hashes.values()),
            'inconsistent composition outputs')
    summary = []
    for name, widths in configs:
        totals = [sum(row['final_tick_span'] for row in rows
                      if row['config'] == name and row['iteration'] == iteration)
                  for iteration in range(COMPOSITION_REPEATS)]
        per_part = [median(row['final_tick_span'] for row in rows
                           if row['config'] == name and row['part'] == part)
                    for part in range(len(widths))]
        mib = sum(widths) * COMPOSITION_SHAPE[1] * 2 / 2**20
        summary.append(dict(
            config=name, widths=list(widths), tiles=len(widths),
            storage_MiB=mib, median_total_ticks=median(totals),
            ticks_per_MiB=median(totals) / mib, per_part_median_ticks=per_part))
    whole = next(row['median_total_ticks'] for row in summary
                 if row['config'] == 'whole')
    for row in summary:
        row['whole_ratio'] = row['median_total_ticks'] / whole
    return dict(schema='freeane-m1-tm-composition-analysis-v1', jobs=len(jobs),
                stale_records=sum(len(job['stale']) for job in jobs),
                kernel=capture['kernel'], clock=clock,
                event_lines=event_line_distribution(jobs),
                summary=summary, rows=rows)


def capture_reuse():
    require(REUSE_REPEATS * 2 * planned_submissions(
        'matched-uncapped', *REUSE_SHAPE) <= MAX_RECORDED_JOBS, 'ring capacity')
    state = host_state(PARAMS)
    require(state['module_build_id'] == T6_BUILD_ID and
            state['profile_events_parameter'] and state['ane_stats_attribute'],
            'telemetry module is not loaded with stats')
    library, digest = RUNTIME_LIBRARIES['matched-uncapped']
    path = REPO / library
    require(file_sha256(path) == digest, 'reuse library hash')
    original_events = bool_parameter(PARAMS / 'profile_events')
    runtime = Runtime('reuse', path, PARAMS)
    runtime.open()
    plans = []
    n, k = REUSE_SHAPE
    report = dict(
        schema=REUSE_SCHEMA, kernel=platform.release(), device='apple,t8103',
        driver_build_id=state['module_build_id'], profile_submit=state['profile_submit'],
        poll_sleep_us=state['poll_sleep_us'], shape=[n, k],
        repeats=REUSE_REPEATS, warmups=REUSE_WARMUPS,
        modes=['single', 'alternating'], library_sha256=digest, cases=[])
    try:
        set_profile_events(0)
        before_text = RING.read_text()
        require(parse_records(before_text) == [], 'ring not empty before capture')
        report['stats_before'] = STATS.read_text()
        weights, x, expected = vectors(n, k)
        infos = []
        for _ in range(2):
            plan = runtime.prepare(n, k, weights)
            plans.append(plan)
            infos.append(validate_plan(
                'matched-uncapped', runtime.plan_info(plan, n, k), n, k))
        del weights
        require(infos[0] == infos[1], 'inconsistent reuse plans')
        report['plan'] = dict(infos[0])
        y = np.empty_like(expected)
        for iteration in range(REUSE_REPEATS):
            order = ('single', 'alternating') if iteration % 2 == 0 else (
                'alternating', 'single')
            for mode in order:
                plan = plans[0] if mode == 'single' else plans[iteration % 2]
                warmup_submissions = 0
                set_profile_events(0)
                for _ in range(REUSE_WARMUPS):
                    warm = call_runtime(runtime, plan, x, y, expected)
                    require(warm['submissions'] == infos[0]['tile_count'],
                            'reuse warmup count')
                    for profile in warm['profile']:
                        check_profile(profile)
                    warmup_submissions += warm['submissions']
                set_profile_events(1)
                call = call_runtime(runtime, plan, x, y, expected)
                require(call['submissions'] == infos[0]['tile_count'],
                        'reuse submission count')
                for profile in call['profile']:
                    check_profile(profile)
                report['cases'].append(dict(
                    mode=mode, iteration=iteration, call=call,
                    warmup_submissions=warmup_submissions,
                    output_sha256=sha256(expected.tobytes()).hexdigest()))
        set_profile_events(0)
        report['stats_after'] = STATS.read_text()
        events_text = RING.read_text()
        recorded = sum(case['call']['submissions'] for case in report['cases'])
        require(recorded <= MAX_RECORDED_JOBS, 'ring capacity exceeded')
        require(len(parse_records(events_text)) == recorded,
                'unexpected reuse job count')
        require(host_state(PARAMS) == state, 'driver state changed during capture')
    finally:
        try:
            for plan in plans:
                runtime.free_plan(plan)
        finally:
            runtime.close()
            set_profile_events(original_events)
    return make_archive(REUSE_ARCHIVE_SCHEMA, report,
                        {'before': before_text, 'events': events_text})


def capture_composition():
    require(COMPOSITION_REPEATS * sum(
        planned_submissions('matched-uncapped', width, COMPOSITION_SHAPE[1])
        for _, widths in COMPOSITION_CONFIGS for width in widths)
        <= MAX_RECORDED_JOBS, 'ring capacity')
    state = host_state(PARAMS)
    require(state['module_build_id'] == T6_BUILD_ID and
            state['profile_events_parameter'] and state['ane_stats_attribute'],
            'telemetry module is not loaded with stats')
    library, digest = RUNTIME_LIBRARIES['matched-uncapped']
    path = REPO / library
    require(file_sha256(path) == digest, 'composition library hash')
    original_events = bool_parameter(PARAMS / 'profile_events')
    runtime = Runtime('composition', path, PARAMS)
    runtime.open()
    n, k = COMPOSITION_SHAPE
    report = dict(
        schema=COMPOSITION_SCHEMA, kernel=platform.release(), device='apple,t8103',
        driver_build_id=state['module_build_id'], profile_submit=state['profile_submit'],
        poll_sleep_us=state['poll_sleep_us'], shape=[n, k],
        repeats=COMPOSITION_REPEATS, warmups=COMPOSITION_WARMUPS,
        configs=[[name, list(widths)] for name, widths in COMPOSITION_CONFIGS],
        library_sha256=digest, cases=[])
    try:
        set_profile_events(0)
        before_text = RING.read_text()
        require(parse_records(before_text) == [], 'ring not empty before capture')
        report['stats_before'] = STATS.read_text()
        weights, x, expected = vectors(n, k)
        for iteration in range(COMPOSITION_REPEATS):
            rotation = iteration % len(COMPOSITION_CONFIGS)
            order = COMPOSITION_CONFIGS[rotation:] + COMPOSITION_CONFIGS[:rotation]
            for name, widths in order:
                plans, outputs, parts, infos, col = [], [], [], [], 0
                try:
                    for width in widths:
                        plan = runtime.prepare(
                            width, k, np.ascontiguousarray(weights[col:col+width]))
                        plans.append(plan)
                        outputs.append(np.empty((x.shape[0], width), '<f4'))
                        parts.append(expected[:, col:col+width])
                        infos.append(validate_plan(
                            'matched-uncapped', runtime.plan_info(plan, width, k),
                            width, k))
                        col += width
                    require(col == n, 'composition tile coverage')
                    set_profile_events(0)
                    warmups = [0] * len(plans)
                    for _ in range(COMPOSITION_WARMUPS):
                        for part_index, (plan, y, part, info) in enumerate(
                                zip(plans, outputs, parts, infos)):
                            warm = call_runtime(runtime, plan, x, y, part)
                            require(warm['submissions'] == info['tile_count'],
                                    'composition warmup count')
                            for profile in warm['profile']:
                                check_profile(profile)
                            warmups[part_index] += warm['submissions']
                    set_profile_events(1)
                    for part_index, (plan, y, part, info) in enumerate(
                            zip(plans, outputs, parts, infos)):
                        call = call_runtime(runtime, plan, x, y, part)
                        require(call['submissions'] == info['tile_count'],
                                'composition submission count')
                        for profile in call['profile']:
                            check_profile(profile)
                        report['cases'].append(dict(
                            config=name, iteration=iteration, part=part_index,
                            width=info['n'], plan=dict(info), call=call,
                            warmup_submissions=warmups[part_index],
                            output_sha256=sha256(part.tobytes()).hexdigest()))
                finally:
                    for plan in plans:
                        runtime.free_plan(plan)
        set_profile_events(0)
        report['stats_after'] = STATS.read_text()
        events_text = RING.read_text()
        recorded = sum(case['call']['submissions'] for case in report['cases'])
        require(recorded <= MAX_RECORDED_JOBS, 'ring capacity exceeded')
        require(len(parse_records(events_text)) == recorded,
                'unexpected composition job count')
        require(host_state(PARAMS) == state, 'driver state changed during capture')
    finally:
        runtime.close()
        set_profile_events(original_events)
    return make_archive(COMPOSITION_ARCHIVE_SCHEMA, report,
                        {'before': before_text, 'events': events_text})


def make_archive(schema, capture, files):
    return dict(schema=schema, capture=capture, files=dict(files),
                sha256={name: sha256(text.encode()).hexdigest()
                        for name, text in files.items()})


def verify_archive(archive, schema, capture_schema):
    """Validate an archive; the counter ring is optional for old captures."""
    require(archive.get('schema') == schema, 'archive schema')
    files = archive.get('files')
    layouts = ({'before', 'events'},
               {'before', 'events', 'perf_before', 'perf_after'})
    require(isinstance(files, dict) and set(files) in layouts and
            all(isinstance(text, str) for text in files.values()), 'archive files')
    require(archive.get('sha256') ==
            {name: sha256(text.encode()).hexdigest() for name, text in files.items()},
            'archive file digest')
    capture = archive.get('capture')
    require(isinstance(capture, dict) and capture.get('schema') == capture_schema,
            'archive capture schema')
    return capture, files['before'], files['events']


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                             allow_nan=False).encode()).hexdigest()


def _new_jobs(before, after, trial):
    prior = parse_records(before)
    require(trial or not prior, 'ring not empty at start')
    jobs = parse_records(after)
    prefix = parse_header(before)[2:]
    require(parse_header(after)[2:2 + len(prefix)] == prefix, 'TM prefix changed')
    return jobs[len(prior):]


def _check_prefix(before, perf_before, expected):
    """Budget already recorded smoke jobs without resetting either ring."""
    jobs = parse_records(before)
    ring = parse_perf_dump(perf_before)
    require(len(parse_header(before)) - 2 + expected * RECORDS_PER_JOB <= TM_SLOTS,
            'remaining TM capacity')
    require(ring['capacity'] == MAX_PERF_SAMPLES and not ring['lost'] and
            ring['head'] + expected <= ring['capacity'], 'remaining perf capacity')
    require(len(jobs) == len(ring['samples']), 'unmatched pre-run counters')
    for job, sample in zip(jobs, ring['samples']):
        span = job_spans('prior', job)
        require(span['lines_agree_first'] and span['lines_agree_terminal'],
                'pre-run IRQ disagreement')
        require(job['id'] == sample['id'] and job['b_ns'] <= sample['ns'] <= job['f_ns']
                and sample['paired'] and sample['raw'] and not sample['reset']
                and not sample['overflow'] and not sample['read_error'],
                'invalid pre-run sample')
    return len(jobs)


def join_perf_archive(analysis, archive, receipt_sha256):
    """Use the independently retained capture receipt, never a rehashed input."""
    capture, before, events = verify_archive(
        archive, ATTRIBUTION_ARCHIVE_SCHEMA, ATTRIBUTION_SCHEMA)
    files = archive['files']
    require('perf_before' in files, 'no counter dumps')
    require(archive['sha256']['events'] == analysis['events_sha256'], 'wrong TM trace')
    require(_digest(capture) == analysis['capture_sha256'], 'wrong capture')
    require(_digest(archive) == receipt_sha256, 'capture receipt')
    trial = analysis['schema'] == TRIAL_ANALYSIS_SCHEMA
    return _join_raw_rings(analysis, archive, trial)


def _join_raw_rings(analysis, archive, trial):
    """Shared suffix and mask checks after archive and receipt verification."""
    files = archive['files']
    before, events = files['before'], files['events']
    jobs = _new_jobs(before, events, trial)
    require(len(jobs) == analysis['jobs'], 'TM job count')
    prior = _check_prefix(before, files['perf_before'], len(jobs))
    prefix = files['perf_before'].splitlines()[1:]
    require(files['perf_after'].splitlines()[1:1 + len(prefix)] == prefix,
            'counter prefix changed')
    stream = parse_perf_dump(files['perf_after'], archive['sha256']['events'])
    require(stream['capacity'] == MAX_PERF_SAMPLES, 'counter capacity')
    stream['samples'] = stream['samples'][prior:]
    if trial:
        mask = archive['capture']['perf_mask']
        names = {name for i, name in enumerate(PERF_NAMES) if mask >> i & 1}
        require(all(s['raw'].keys() == names for s in stream['samples']),
                'trial counter mask')
    return join_telemetry(analysis, stream)


def _manifest_settings(capture, module_sha256):
    require(isinstance(module_sha256, str) and len(module_sha256) == 64 and
            all(c in '0123456789abcdef' for c in module_sha256),
            'trial module hash')
    require(capture.get('stats') is True and capture.get('perf_snapshot') is True and
            type(capture.get('perf_mask')) is int and
            0 < capture['perf_mask'] < 1 << len(PERF_NAMES) and
            capture['warmups'] == 1 and capture['poll_sleep_us'] == 1 and
            capture['profile_submit'] == 'enabled' and
            re.fullmatch('[0-9a-f]{40}', capture['driver_build_id'] or ''),
            'trial settings')
    return dict(
        driver_build_id=capture['driver_build_id'],
        module_sha256=module_sha256,
        kernel=capture['kernel'],
        stats=capture['stats'], perf_snapshot=capture['perf_snapshot'],
        perf_mask=capture['perf_mask'],
        profile_submit=capture['profile_submit'],
        poll_sleep_us=capture['poll_sleep_us'],
        libraries={label: info['library_sha256']
                   for label, info in capture['libraries'].items()},
        warmups=capture['warmups'],
    )


def trial_manifest(capture, module_sha256):
    """Build the exact identity a reviewed T6 trial capture must match."""
    plans = [dict(n=case['n'], k=case['k'], runtime=case['runtime'],
                  iteration=case['iteration'],
                  input=case.get('input', 'default'), plan=case['plan'])
             for case in capture['cases']]
    return dict(
        _manifest_settings(capture, module_sha256),
        schema=TRIAL_MANIFEST_SCHEMA,
        schedule=([list(shape) for shape in capture['schedule']]
                  if 'schedule' in capture else None),
        shapes=[list(shape) for shape in capture['shapes']], repeats=capture['repeats'],
        input_modes=list(capture.get('input_modes', ['default'])),
        plan_sha256=_digest(plans),
    )


def _check_manifest(manifest, capture, module_sha256, *, include_plan):
    require(isinstance(manifest, dict) and
            manifest.get('schema') == TRIAL_MANIFEST_SCHEMA, 'trial manifest schema')
    expected = trial_manifest(capture, module_sha256)
    require(set(manifest) == set(expected), 'trial manifest fields')
    for key, value in expected.items():
        if not include_plan and key == 'plan_sha256':
            continue
        require(_digest(manifest[key]) == _digest(value), f'trial manifest {key}')
    return manifest


def verify_trial_manifest(manifest, capture, module_sha256):
    """Require an exact reviewed trial identity including ordered tile plans."""
    return _check_manifest(manifest, capture, module_sha256, include_plan=True)


def power_value(name):
    return (POWER / name).read_text().strip()


def bool_parameter(path):
    value = path.read_text().strip()
    if value in ('Y', '1'):
        return 1
    if value in ('N', '0'):
        return 0
    raise ValueError(f'unexpected boolean parameter {value!r}')


def set_profile_events(value):
    param = PARAMS / 'profile_events'
    param.write_text(f'{value}\n')
    require(bool_parameter(param) == value, 'profile_events write failed')


def call_runtime(runtime, plan, x, y, expected):
    y.fill(np.nan)
    start_ns = time.perf_counter_ns()
    call = runtime.run(plan, len(x), x, y)
    end_ns = time.perf_counter_ns()
    require(call['run_ns'] >= 0 and end_ns >= start_ns and
            call['submissions'] > 0 and call['submissions'] == len(call['profile']),
            'host call timing')
    require(np.array_equal(y.view('I'), expected.view('I')),
            'projection output mismatch')
    call.update(host_start_ns=start_ns, host_end_ns=end_ns)
    return call


def single_sample(runtime, plan, x, y, expected):
    sample = call_runtime(runtime, plan, x, y, expected)
    require(sample['submissions'] == 1, 'calibration submission count')
    check_sample(sample)
    return sample


def capture_calibration():
    state = host_state(PARAMS)
    require(state['module_build_id'] == T6_BUILD_ID and
            state['profile_events_parameter'] and state['ane_stats_attribute'],
            'telemetry module is not loaded with stats')
    library = REPO / CAL_LIBRARY
    require(file_sha256(library) == CAL_LIBRARY_SHA256, 'calibration library hash')
    original_events = bool_parameter(PARAMS / 'profile_events')
    runtime = Runtime('calibration', library, PARAMS)
    runtime.open()
    plan = None
    report = dict(
        schema=CALIBRATION_SCHEMA, kernel=platform.release(), device='apple,t8103',
        driver_build_id=state['module_build_id'], profile_submit=state['profile_submit'],
        poll_sleep_us=state['poll_sleep_us'], library=CAL_LIBRARY,
        library_sha256=CAL_LIBRARY_SHA256,
    )
    try:
        set_profile_events(0)
        before_text = RING.read_text()
        require(parse_records(before_text) == [], 'ring not empty before capture')
        stats_before = STATS.read_text()
        n, k = WORKLOAD[1], WORKLOAD[2]
        weights, x, expected = vectors(n, k)
        report['workload'] = dict(
            shape=list(WORKLOAD), output_sha256=sha256(expected.tobytes()).hexdigest())
        plan = runtime.prepare(n, k, weights)
        report['plan'] = runtime.plan_info(plan, n, k)
        del weights
        y = np.empty_like(expected)

        stats = STATS.read_text()
        warm_samples = [single_sample(runtime, plan, x, y, expected)
                        for _ in range(WARMUPS)]
        report['warmups'] = dict(profile_events=0, stats_before=stats,
                                 stats_after=STATS.read_text(), samples=warm_samples)

        rounds = []
        for rid in range(ROUNDS):
            order = ['off', 'on'] if rid % 2 == 0 else ['on', 'off']
            phases = {}
            for mode in order:
                events = 1 if mode == 'on' else 0
                set_profile_events(events)
                phase_stats = STATS.read_text()
                samples = [single_sample(runtime, plan, x, y, expected)
                           for _ in range(JOBS_PER_PHASE)]
                phases[mode] = dict(profile_events=events, stats_before=phase_stats,
                                    stats_after=STATS.read_text(), samples=samples)
            rounds.append(dict(round=rid, order=order, phases=phases))
        report['rounds'] = rounds

        set_profile_events(1)
        suspend_stats = STATS.read_text()
        suspend_before = single_sample(runtime, plan, x, y, expected)
        status_before = power_value('runtime_status')
        suspended_time_before = int(power_value('runtime_suspended_time'))
        active_time_before = int(power_value('runtime_active_time'))
        started = time.perf_counter_ns()
        time.sleep(6.0)
        status_at = power_value('runtime_status')
        deadline = started + SUSPEND_IDLE_NS + 4_000_000_000
        while status_at != 'suspended' and time.perf_counter_ns() < deadline:
            time.sleep(0.05)
            status_at = power_value('runtime_status')
        if status_at == 'suspended':
            while time.perf_counter_ns() - started < SUSPEND_IDLE_NS:
                time.sleep(0.01)
        idle_ns = time.perf_counter_ns() - started
        require(status_at == 'suspended' and idle_ns >= SUSPEND_IDLE_NS,
                'device did not remain suspended across idle gap')
        suspended_time_at = int(power_value('runtime_suspended_time'))
        suspend_after = single_sample(runtime, plan, x, y, expected)
        status_after_suspend = power_value('runtime_status')
        report['suspend'] = dict(
            stats_before=suspend_stats, stats_after=STATS.read_text(),
            work_before=suspend_before, work_after=suspend_after,
            idle_ns=idle_ns, runtime_status_before=status_before,
            runtime_status_at_suspend=status_at,
            runtime_status_after=status_after_suspend,
            control=power_value('control'),
            autosuspend_delay_ms=int(power_value('autosuspend_delay_ms')),
            runtime_suspended_time_before_ms=suspended_time_before,
            runtime_suspended_time_at_suspend_ms=suspended_time_at,
            runtime_suspended_time_after_ms=int(power_value('runtime_suspended_time')),
            runtime_active_time_before_ms=active_time_before,
            runtime_active_time_after_ms=int(power_value('runtime_active_time')),
        )

        control_original = power_value('control')
        delay_original = int(power_value('autosuspend_delay_ms'))
        wrap_report = None
        try:
            (POWER / 'control').write_text('on\n')
            require(power_value('control') == 'on', 'failed to hold runtime PM on')
            wrap_stats = STATS.read_text()
            wrap_before = single_sample(runtime, plan, x, y, expected)
            wrap_status_before = power_value('runtime_status')
            started = time.perf_counter_ns()
            target = started + GAP_NS
            while True:
                remaining = (target - time.perf_counter_ns()) / 1e9
                if remaining <= 0:
                    break
                time.sleep(min(remaining, 30.0))
            idle_ns = time.perf_counter_ns() - started
            require(idle_ns >= GAP_NS, 'wrap gap too short')
            status_at_end = power_value('runtime_status')
            control_during = power_value('control')
            wrap_after = single_sample(runtime, plan, x, y, expected)
            wrap_report = dict(
                stats_before=wrap_stats, stats_after=STATS.read_text(),
                work_before=wrap_before, work_after=wrap_after,
                idle_ns=idle_ns, control_before=control_original,
                control_during_gap=control_during,
                runtime_status_before=wrap_status_before,
                runtime_status_at_end=status_at_end,
                runtime_status_after=power_value('runtime_status'),
                autosuspend_delay_ms=delay_original,
            )
        finally:
            (POWER / 'control').write_text(control_original + '\n')
            require(power_value('control') == control_original,
                    'failed to restore runtime PM control')
        require(wrap_report is not None and
                wrap_report['control_during_gap'] == 'on' and
                wrap_report['runtime_status_at_end'] == 'active',
                'device did not stay active across wrap gap')
        wrap_report['control_after'] = power_value('control')
        report['wrap'] = wrap_report
        report['stats_before'] = stats_before
        report['stats_after'] = wrap_report['stats_after']
        events_text = RING.read_text()
        require(len(parse_records(events_text)) ==
                ROUNDS * JOBS_PER_PHASE + 4, 'unexpected calibration job count')
        require(host_state(PARAMS) == state, 'driver state changed during capture')
    finally:
        if plan is not None:
            runtime.free_plan(plan)
        runtime.close()
        set_profile_events(original_events)
    return make_archive(CALIBRATION_ARCHIVE_SCHEMA, report,
                        {'before': before_text, 'events': events_text})


def input_vectors(weights, x, expected, mode):
    """Input matrix and expected output for one E3 input mode."""
    if mode == 'default':
        return x, expected
    if mode == 'dense':
        return np.ones_like(x), np.tile(weights.sum(axis=1, dtype='<f4'),
                                       (x.shape[0], 1))
    if mode == 'single-row':
        row = np.zeros_like(x)
        row[0] = 1
        wanted = np.zeros_like(expected)
        wanted[0] = weights.sum(axis=1, dtype='<f4')
        return row, wanted
    raise ValueError(f'unknown input mode {mode!r}')


def planned_submissions(label, n, k):
    """Upper bound on submissions for one prepared call of this runtime.

    The runtime splits K into 4096-wide chunks and N into tiles of at most
    16384 columns (uncapped) or the 64 MiB byte cap (capped).
    """
    total, inner = 0, 0
    while inner < k:
        width = min(4096, k - inner)
        step = cap_width(width) if label == 'capped' else 16384
        total += (n + step - 1) // step
        inner += width
    return total


def _trial_settings(module_path, module_sha256, build_id):
    require(file_sha256(module_path) == module_sha256, 'trial module artifact')
    notes = subprocess.check_output(['readelf', '-n', '--', str(module_path)],
                                    text=True, env={'LC_ALL': 'C'})
    require(re.findall(r'Build ID: ([0-9a-f]+)', notes) == [build_id],
            'trial module build ID')
    return dict(stats=bool(bool_parameter(PARAMS / 'stats')),
                perf_snapshot=bool(bool_parameter(PARAMS / 'perf_snapshot')),
                perf_mask=int((PARAMS / 'perf_mask').read_text().strip(), 0))


def _preflight_plans(instances, slots, runtimes, modes):
    """Inspect each distinct plan without submitting or retaining all weights."""
    plans, cases = {}, []
    for n, k, iteration in slots:
        if (n, k) not in plans:
            weights, _, _ = vectors(n, k)
            plans[n, k] = {}
            for label, runtime in instances.items():
                plan = runtime.prepare(n, k, weights)
                try:
                    info = validate_plan(label, runtime.plan_info(plan, n, k), n, k)
                    require(info['tile_count'] == planned_submissions(label, n, k),
                            'unexpected trial tile count')
                    plans[n, k][label] = info
                finally:
                    runtime.free_plan(plan)
            del weights
        for label in (runtimes if iteration % 2 == 0 else reversed(runtimes)):
            for mode in modes:
                cases.append(dict(n=n, k=k, iteration=iteration, runtime=label,
                                  input=mode, plan=plans[n, k][label]))
    return plans, cases


def analyze_trial_archive(archive, manifest, module_sha256, receipt_sha256, **matrix):
    capture, before, events = verify_archive(
        archive, ATTRIBUTION_ARCHIVE_SCHEMA, ATTRIBUTION_SCHEMA)
    result = analyze_trial(capture, before, events, manifest, module_sha256, **matrix)
    result['tiles'] = join_perf_archive(result, archive, receipt_sha256)
    result['predictions'] = check_predictions(shape_summary(result['tiles']))
    return result


def capture_attribution(shapes=SHAPES, repeats=ATTRIBUTION_REPEATS,
                        warmups=ATTRIBUTION_WARMUPS,
                        runtimes=ATTRIBUTION_RUNTIMES,
                        input_modes=('default',), schedule=None,
                        trial_manifest=None, module_sha256=None,
                        module_path=None, receipt_path=None):
    shapes = tuple(tuple(shape) for shape in shapes)
    runtimes = tuple(runtimes)
    input_modes = tuple(input_modes)
    schedule = None if schedule is None else tuple(tuple(shape) for shape in schedule)
    slots = capture_slots(shapes, repeats, schedule)
    require(runtimes and len(set(runtimes)) == len(runtimes) and
            set(runtimes) <= set(RUNTIME_LIBRARIES), 'runtime selection')
    require(input_modes and len(set(input_modes)) == len(input_modes) and
            set(input_modes) <= set(INPUT_MODES), 'input mode selection')
    expected_submissions = len(input_modes) * sum(
        planned_submissions(label, n, k) for n, k, _ in slots for label in runtimes)
    require(expected_submissions <= MAX_RECORDED_JOBS,
            f'ring capacity: {expected_submissions} measured submissions exceed '
            f'{MAX_RECORDED_JOBS}; split the experiment across module reloads')
    require(expected_submissions <= MAX_PERF_SAMPLES,
            f'counter ring: {expected_submissions} measured submissions exceed '
            f'{MAX_PERF_SAMPLES}; split the experiment across module reloads')
    state = host_state(PARAMS)
    trial = trial_manifest is not None
    if trial:
        require(isinstance(trial_manifest, dict) and
                trial_manifest.get('schema') == TRIAL_MANIFEST_SCHEMA and
                module_path and receipt_path and not Path(receipt_path).exists(),
                'trial requires reviewed manifest, module and new receipt path')
    else:
        require(module_path is module_sha256 is receipt_path is None,
                'missing trial manifest')
    approved = trial_manifest.get('driver_build_id') if trial else T6_BUILD_ID
    require(state['module_build_id'] == approved and
            state['profile_events_parameter'] and state['ane_stats_attribute'],
            'telemetry module is not loaded with stats')
    libraries = {}
    for label in runtimes:
        library, digest = RUNTIME_LIBRARIES[label]
        path = REPO / library
        require(file_sha256(path) == digest, f'{label} library hash')
        libraries[label] = path
    original_events = bool_parameter(PARAMS / 'profile_events')
    report = dict(
        schema=ATTRIBUTION_SCHEMA, kernel=platform.release(), device='apple,t8103',
        driver_build_id=state['module_build_id'], profile_submit=state['profile_submit'],
        poll_sleep_us=state['poll_sleep_us'],
        shapes=[list(shape) for shape in shapes],
        repeats=repeats, warmups=warmups,
        input_modes=list(input_modes),
        libraries={}, cases=[],
    )
    if schedule is not None:
        report['schedule'] = [list(shape) for shape in schedule]
    if trial:
        settings = _trial_settings(module_path, module_sha256, approved)
        report.update(settings)
        require(expected_submissions >= 3, 'clock calibration needs three jobs')
        report['libraries'] = {label: dict(library_sha256=RUNTIME_LIBRARIES[label][1])
                               for label in runtimes}
        # Check everything available before opening a device. Only the tile
        # digest requires runtime plan inspection, before the first warmup.
        _check_manifest(trial_manifest, report, module_sha256, include_plan=False)
    instances = {label: Runtime(label, libraries[label], PARAMS)
                 for label in runtimes}
    try:
        for label, runtime in instances.items():
            runtime.open()
            report['libraries'][label] = runtime.describe()
        set_profile_events(0)
        before_text = RING.read_text()
        if trial:
            perf_before_text = PERF_RING.read_text()
            _check_prefix(before_text, perf_before_text, expected_submissions)
            reviewed, cases = _preflight_plans(instances, slots, runtimes, input_modes)
            verify_trial_manifest(trial_manifest, dict(report, cases=cases), module_sha256)
            require(host_state(PARAMS) == state and
                    _trial_settings(module_path, module_sha256, approved) == settings,
                    'trial state changed before submission')
        else:
            require(parse_records(before_text) == [], 'ring not empty before capture')
        report['stats_before'] = STATS.read_text()
        require(parse_stats(report['stats_before'])['in_flight'] == 0, 'device busy')
        for n, k, iteration in slots:
            weights, x, expected = vectors(n, k)
            inputs = {mode: input_vectors(weights, x, expected, mode)
                      for mode in input_modes}
            plans, outputs, infos = {}, {}, {}
            try:
                for label in runtimes:
                    plans[label] = instances[label].prepare(n, k, weights)
                    outputs[label] = np.empty_like(expected)
                    infos[label] = validate_plan(
                        label, instances[label].plan_info(plans[label], n, k), n, k)
                    if trial:
                        require(infos[label] == reviewed[n, k][label], 'trial plan changed')
                del weights
                order = (runtimes if iteration % 2 == 0
                         else tuple(reversed(runtimes)))
                for label in order:
                    runtime = instances[label]
                    plan, y = plans[label], outputs[label]
                    for mode in input_modes:
                        x, expected = inputs[mode]
                        set_profile_events(0)
                        warm = call_runtime(runtime, plan, x, y, expected)
                        require(warm['submissions'] == infos[label]['tile_count'],
                                'warmup submission count')
                        for profile in warm['profile']:
                            check_profile(profile)
                        set_profile_events(1)
                        call = call_runtime(runtime, plan, x, y, expected)
                        require(call['submissions'] == infos[label]['tile_count'],
                                'measured submission count')
                        for profile in call['profile']:
                            check_profile(profile)
                        report['cases'].append(dict(
                            runtime=label, n=n, k=k, iteration=iteration,
                            input=mode, storage_MiB=2 * n * k / 2**20,
                            plan=dict(infos[label]),
                            call=call,
                            warmup_submissions=warm['submissions'],
                            output_verified=True,
                            output_sha256=sha256(expected.tobytes()).hexdigest(),
                        ))
            finally:
                for label, plan in plans.items():
                    instances[label].free_plan(plan)
        set_profile_events(0)
        report['stats_after'] = STATS.read_text()
        events_text = RING.read_text()
        if trial:
            perf_after_text = PERF_RING.read_text()
            require(_trial_settings(module_path, module_sha256, approved) == settings,
                    'trial settings changed')
        recorded = sum(case['call']['submissions'] for case in report['cases'])
        require(recorded <= MAX_RECORDED_JOBS, 'ring capacity exceeded')
        require(len(_new_jobs(before_text, events_text, trial)) == recorded,
                'unexpected attribution job count')
        require(host_state(PARAMS) == state, 'driver state changed during capture')
    finally:
        for runtime in instances.values():
            runtime.close()
        set_profile_events(original_events)
    files = dict(before=before_text, events=events_text)
    if trial:
        files.update(perf_before=perf_before_text, perf_after=perf_after_text)
    archive = make_archive(ATTRIBUTION_ARCHIVE_SCHEMA, report, files)
    if trial:
        receipt = _digest(archive)
        analyze_trial_archive(archive, trial_manifest, module_sha256, receipt,
                              shapes=shapes, repeats=repeats, warmups=warmups,
                              runtimes=runtimes, input_modes=input_modes)
        with Path(receipt_path).open('x') as out:
            out.write(receipt + '\n')
    return archive


def shape_argument(text):
    """Parse a comma-separated list of NxK shapes for the sweep CLI."""
    try:
        shapes = tuple(tuple(int(field) for field in item.lower().split('x'))
                       for item in text.split(','))
    except ValueError:
        raise argparse.ArgumentTypeError(f'invalid shape list {text!r}') from None
    if not shapes or any(len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0
                         for shape in shapes):
        raise argparse.ArgumentTypeError(f'invalid shape list {text!r}')
    return shapes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('capture-calibration', 'capture-attribution', 'capture-density',
                 'capture-reuse', 'capture-composition'):
        commands.add_parser(name)
    sweep = commands.add_parser('capture-sweep')
    sweep.add_argument('--shapes', type=shape_argument, default=SWEEP_SHAPES,
                       help='comma-separated NxK list')
    sweep.add_argument('--repeats', type=int, default=None,
                       help='captures per shape (default 2, or 1 when interleaved)')
    sweep.add_argument('--interleaved', action='store_true',
                       help='alternate the 64 MiB reference with every other shape')
    for name in ('analyze-calibration', 'analyze-attribution', 'analyze-sweep',
                 'analyze-density', 'analyze-reuse', 'analyze-composition'):
        sub = commands.add_parser(name)
        sub.add_argument('archive', type=Path)
    args = parser.parse_args()
    if args.command == 'capture-calibration':
        result = capture_calibration()
    elif args.command == 'capture-attribution':
        result = capture_attribution()
    elif args.command == 'capture-sweep':
        repeats = args.repeats
        if repeats is None:
            repeats = 1 if args.interleaved else ATTRIBUTION_REPEATS
        if not 1 <= repeats <= 4:
            sweep.error('--repeats must be between 1 and 4')
        if args.interleaved:
            if len(args.shapes) < 2 or SWEEP_REFERENCE not in args.shapes:
                sweep.error('--interleaved needs 8192x4096 in --shapes and at least two shapes')
            schedule = interleaved_schedule(args.shapes, SWEEP_REFERENCE)
        else:
            schedule = None
        result = capture_attribution(shapes=args.shapes, repeats=repeats,
                                     runtimes=SWEEP_RUNTIMES, schedule=schedule)
    elif args.command == 'capture-density':
        result = capture_attribution(shapes=E3_SHAPES, repeats=E3_REPEATS,
                                     runtimes=E3_RUNTIMES,
                                     input_modes=E3_INPUT_MODES)
    elif args.command == 'capture-reuse':
        result = capture_reuse()
    elif args.command == 'capture-composition':
        result = capture_composition()
    else:
        archive = json.loads(args.archive.read_text())
        if args.command == 'analyze-calibration':
            capture, before, events = verify_archive(
                archive, CALIBRATION_ARCHIVE_SCHEMA, CALIBRATION_SCHEMA)
            result = analyze_calibration(capture, before, events)
        elif args.command == 'analyze-sweep':
            capture, before, events = verify_archive(
                archive, ATTRIBUTION_ARCHIVE_SCHEMA, ATTRIBUTION_SCHEMA)
            result = analyze_sweep(capture, before, events)
        elif args.command == 'analyze-density':
            capture, before, events = verify_archive(
                archive, ATTRIBUTION_ARCHIVE_SCHEMA, ATTRIBUTION_SCHEMA)
            result = analyze_density(capture, before, events)
        elif args.command == 'analyze-reuse':
            capture, before, events = verify_archive(
                archive, REUSE_ARCHIVE_SCHEMA, REUSE_SCHEMA)
            result = analyze_reuse(capture, before, events)
        elif args.command == 'analyze-composition':
            capture, before, events = verify_archive(
                archive, COMPOSITION_ARCHIVE_SCHEMA, COMPOSITION_SCHEMA)
            result = analyze_composition(capture, before, events)
        else:
            capture, before, events = verify_archive(
                archive, ATTRIBUTION_ARCHIVE_SCHEMA, ATTRIBUTION_SCHEMA)
            result = analyze_attribution(capture, before, events)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
