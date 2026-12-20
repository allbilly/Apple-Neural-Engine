"""Replay the first physical T8103 raw TM trial, conditional on a free-running clock."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from silicon.tm_timeline import bounds, coreglass, parse, require


def audit():
    archive = json.loads(Path(__file__).with_name('m1_tm_trial.json').read_text())
    files = archive['files']
    require({k: sha256(v.encode()).hexdigest() for k, v in files.items()} == archive['sha256'],
            'trial file digest')
    text = files['events']
    require(coreglass(text) == files['ane_timeline'], 'host timeline')
    first, summary = [], []
    terminal = parse(text, first_events=first, summary=summary)
    require(len(terminal) == 15, 'job count')
    intervals = [bounds(events, line, 10_000_000_000)
                 for events in (first, terminal) for line in (0, 1)]
    lo = max(r['min_hz'] for r in intervals)
    hi = min(r['max_hz'] for r in intervals)
    require(lo <= 24_000_000 <= hi, '24 MHz excluded')
    spans = []
    for start, end in zip(first, terminal):
        for event in (start, end):
            require(event[0][2] == event[1][2], 'IRQ timestamp disagreement')
        spans.append((end[0][2]-start[0][2]) % 2**32)
    host = [finish-push for _, _, push, finish, _, _ in summary]
    result = dict(clock_hz=[lo, hi], host_ns=host, event_ticks=spans,
                  event_us_at_24mhz=[round(t/24, 3) for t in spans])
    for mode in ('off', 'on'):
        report = json.loads(files[mode+'.json'])
        require(report['module_build_id'] == 'c1af35e14698d7f79bef892b0c431e7f93b038d1',
                'unexpected driver')
        before, after = [dict(line.split() for line in files[f'ane_stats.{mode}.{s}'].splitlines())
                         for s in ('before', 'after')]
        require(int(after['jobs'])-int(before['jobs']) == 15 and
                before['in_flight'] == after['in_flight'] == '0', 'counter delta')
        samples = [s['blocking_ns'] for c in report['cases'] for s in c['samples']]
        require(len(samples) == 10, 'warm sample count')
        result[mode] = dict(warm_median_ns=median(samples),
                            busy_ns=int(after['busy_ns'])-int(before['busy_ns']))
    return result


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2))
