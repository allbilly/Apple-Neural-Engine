"""Score a proposed one-job DMA probe offline. Never open a device."""
from silicon import tm_calibrate as tm

OUTPUT = '68c15852376b694cd40ae08dae62e93623a27f28ea01d456a7fe705e59e73c59'
DMA = 'ANE_DMA_READ_BYTES'


def score(events, counters, start_ns, output_sha256):
    """Check raw dumps from initially empty rings; no scaling or wrap repair."""
    jobs = tm.parse_records(events)
    ring = tm.parse_perf_dump(counters)
    tm.require(len(jobs) == ring['head'] == len(ring['samples']) == 1
               and not ring['lost'] and not jobs[0]['stale'], 'probe job count or loss')
    job, sample = jobs[0], ring['samples'][0]
    tm.require((job['nid'], job['tasks']) == (0x40, 4), 'probe workload')
    span = tm.job_spans('probe', job)
    tm.require(output_sha256 == OUTPUT and span['lines_agree_first']
               and span['lines_agree_terminal'], 'probe output or IRQ')
    tm.require(sample['id'] == job['id'] and sample['paired'] and sample['unverified']
               and not (sample['reset'] or sample['overflow'] or sample['read_error'])
               and set(sample['start']) == set(sample['raw']) == {DMA}, 'probe sample')
    tm.require(type(start_ns) is int and job['b_ns'] <= start_ns <= job['p_ns']
               and max(e['ns'] for e in job['events']) <= sample['ns'] <= job['f_ns'],
               'probe timing')
    a, b = sample['start'][DMA], sample['raw'][DMA]
    tm.require(max(a, b) < (1 << 64) - 1, 'suspect all-ones')
    verdict = ('increase' if b > a else 'decrease' if b < a else
               'equal-nonzero' if a else 'both-zero')
    return dict(start=a, end=b, verdict=verdict, prediction_met=b > a, stop=True)
