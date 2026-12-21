"""Offline Batch E preflight and raw ring analysis. No runtime or device calls."""
import math

from silicon import t6_controls as controls, tm_calibrate as tm
from silicon.tm_calibrate import require

CAPTURE = 'freeane-m1-batch-e-capture-v1'
ARCHIVE = 'freeane-m1-batch-e-archive-v1'
MANIFEST = 'freeane-m1-batch-e-manifest-v1'
PLAN_SHA256 = 'c31ac5de1466b4bb24213e7146d49b6853d6e37fe0882725e8ff02209314d6e5'


def calls(family, plans):
    """Expand supplied plan_info snapshots into ordered call specifications."""
    spec = controls.plan()
    require(tm._digest(spec) == PLAN_SHA256 and family in controls.SEEDS,
            'Batch E plan or family')
    require(set(plans) == set(spec['cases']), 'Batch E plan set')
    result = []
    for item in controls.schedule(family):
        key = item['case']
        if item['batch'] == item['tile'] == 0:
            plan = tm.validate_plan(item['runtime'], plans[key], item['n'], item['k'])
            require(plan['chunks'] == 1 and
                    [t['n'] for t in plan['tiles']] == spec['cases'][key]['tile_widths']
                    and all(t['pitch_n'] == t['n'] and t['pitch_k'] == item['k']
                            for t in plan['tiles']), 'Batch E tile geometry')
            result.append(dict(case=key, iteration=item['iteration'], runtime=item['runtime'],
                               m=item['m'], n=item['n'], k=item['k'], plan=plan,
                               fixture=item['fixture'], submissions=[]))
        tile = plans[key]['tiles'][item['tile']]
        require((tile['col'], tile['n']) == (item['col'], item['width']),
                'Batch E tile order')
        result[-1]['submissions'].append(item)
    return result


def manifest(capture, module_sha256):
    """Build a candidate for independent review from offline metadata."""
    require(capture['schema'] == CAPTURE and capture['device'] == 'apple,t8103'
            and isinstance(capture['kernel'], str) and capture['kernel']
            and 'schedule' not in capture and set(capture['libraries']) == set(tm.ATTRIBUTION_RUNTIMES)
            and all(info['library_sha256'] == tm.RUNTIME_LIBRARIES[label][1]
                    for label, info in capture['libraries'].items()), 'Batch E settings')
    specs = [entry['spec'] for entry in capture['cases']]
    expected = calls(capture['family'], {s['case']: s['plan'] for s in specs})
    require(tm._digest(specs) == tm._digest(expected), 'Batch E execution schedule')
    return dict(tm._manifest_settings(capture, module_sha256), schema=MANIFEST,
                family=capture['family'], controls_sha256=PLAN_SHA256,
                plan_sha256=tm._digest(expected))


def preflight(capture, reviewed, module_sha256, before, perf_before):
    require(tm._digest(manifest(capture, module_sha256)) == tm._digest(reviewed),
            'Batch E reviewed manifest')
    count = sum(len(entry['spec']['submissions']) for entry in capture['cases'])
    require(count == controls.plan()['measured_jobs_per_family'], 'Batch E job budget')
    tm._check_prefix(before, perf_before, count)
    return count


def analyze(archive, reviewed, module_sha256, receipt_sha256):
    capture, before, events = tm.verify_archive(archive, ARCHIVE, CAPTURE)
    require(tm._digest(archive) == receipt_sha256, 'Batch E capture receipt')
    require('perf_before' in archive['files'], 'missing Batch E counters')
    count = preflight(capture, reviewed, module_sha256, before, archive['files']['perf_before'])
    jobs = tm._new_jobs(before, events, True)
    require(len(jobs) == count, 'Batch E TM job count')
    start, end = (tm.parse_stats(capture[k]) for k in ('stats_before', 'stats_after'))
    require(start['in_flight'] == end['in_flight'] == 0 and
            end['jobs'] - start['jobs'] == 2 * count, 'Batch E stats delta')
    tiles = []
    last_end = last_id = 0
    for entry in capture['cases']:
        spec, call = entry['spec'], entry['call']
        ids = spec['submissions']
        require(entry['output_verified'] is True and
                entry['output_sha256'] == spec['fixture']['output'], 'Batch E output')
        require(entry['warmup_submissions'] == call['submissions'] == len(call['profile']) == len(ids)
                and last_end <= call['host_start_ns'] and
                sum(p['blocking_ns'] for p in call['profile']) <= call['run_ns']
                <= call['host_end_ns'] - call['host_start_ns'], 'Batch E call')
        last_end = call['host_end_ns']
        for identity, profile in zip(ids, call['profile'], strict=True):
            tm.check_profile(profile)
            job = jobs[len(tiles)]
            require(job['id'] > last_id and
                    call['host_start_ns'] <= job['b_ns'] <= job['f_ns'] <= last_end,
                    'Batch E submission order or bounds')
            last_id = job['id']
            phases = tm.phase_spans(job)[1]
            final = [p for p in phases if p['from_info'] == tm.FINAL_PHASE_INFO
                     and p['to_info'] == tm.TERMINAL_INFO]
            require(len(final) == 1, 'Batch E final phase')
            tiles.append(dict(identity=identity, job_id=last_id, output_sha256=entry['output_sha256'],
                              begin_ns=job['b_ns'], finish_ns=job['f_ns'], profile=profile,
                              final_tick_span=final[0]['tick_span'], ring=tm.job_spans('Batch E', job)))
    seed = tm.clock_interval(jobs, list(range(3)))
    result = dict(schema=tm.BATCH_E_ANALYSIS_SCHEMA, family=capture['family'],
                  clock=tm.clock_interval(jobs, list(range(count)), math.ceil(seed['max_hz'])),
                  events_sha256=archive['sha256']['events'], capture_sha256=tm._digest(capture),
                  jobs=count, tiles=tiles, calibrated=False)
    result['tiles'] = tm._join_raw_rings(result, archive, True)
    require(all(t['telemetry']['paired'] for t in result['tiles']), 'unpaired Batch E sample')
    return result
