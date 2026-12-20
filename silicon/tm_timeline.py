"""Validate complete TM snapshots and bound a candidate free-running clock."""
import argparse
import json
from pathlib import Path
import re


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parse(text, since=0, *, summary=None, first_events=None):
    lines = text.splitlines()
    header = re.fullmatch(r'# overwritten=(\d+) head=(\d+)', lines[0] if lines else '')
    require(header and len(lines) >= 3 and
            lines[1] == '# seq id ns nid tasks kind line info tick rc', 'header')
    lost, head = map(int, header.groups())
    require(lost <= since < head and head-lost == len(lines)-2, 'lost records')
    jobs = []
    active = None
    previous = -1
    first_id = None
    for i, row in enumerate(lines[2+since-lost:], since):
        fields = row.split()
        require(len(fields) == 10, 'record')
        seq, job, ns, nid, tasks, line, info, tick, rc = map(int, fields[:5]+fields[6:])
        kind = fields[5]
        require(seq == i and ns >= previous and rc == 0 and 0 <= tick < 2**32
                and 0 <= nid < 256 and 0 < tasks <= 65536 and 0 <= info < 2**32,
                'invalid sequence, clock or submission')
        previous = ns
        if kind == 'B':
            if first_id is None:
                first_id = job
            require(active is None and job == len(jobs)+first_id and job > 0, 'submission order')
            active = (job, nid, tasks)
            begin = ns
            push, ends, first = None, {}, {}
        require(active == (job, nid, tasks), 'identity')
        if kind in ('B', 'P', 'F'):
            require(line == -1 and not info and not tick, 'marker')
        if kind == 'P':
            require(push is None, 'duplicate push')
            push = ns
        elif kind == 'E':
            require(push is not None and line in (0, 1), 'event order')
            if first_events is not None and info == (0x03000000 | nid << 16):
                require(line not in first and line not in ends, 'unexpected first event')
                first[line] = (push, ns, tick)
            if info == (0x05000000 | nid << 16 | (tasks-1)):
                require(line not in ends, 'duplicate terminal')
                ends[line] = (push, ns, tick)
        elif kind == 'F':
            require(len(ends) == 2, 'missing terminal')
            if first_events is not None:
                require(len(first) == 2, 'missing first event')
                first_events.append(first)
            if summary is not None:
                summary.append((job, begin, push, ns, tasks, rc))
            jobs.append(ends)
            active = None
        else:
            require(kind == 'B', 'stale event or count overflow')
    require(active is None and jobs, 'incomplete snapshot')
    return jobs


def coreglass(text, since=0):
    """Emit Coreglass's host timeline contract, without inventing a single TM tick."""
    rows = []
    parse(text, since, summary=rows)
    require(len(rows) >= 2, 'Coreglass requires two submissions')
    return ('# ane_timeline: seq submit_ns start_ns end_ns tasks rc\n'
            '# ane_driver: host B/P/F markers, includes polling and cleanup\n'
            + ''.join(' '.join(map(str, row))+'\n' for row in reversed(rows)))


def bounds(jobs, line, max_hz):
    """Assume the event happened between push and drain. Reject ambiguous wraps."""
    require(len(jobs) >= 3 and line in (0, 1) and max_hz > 0, 'calibration inputs')
    low, high, wraps = 0., float(max_hz), 0
    elapsed = [0]
    for a, b in zip(jobs, jobs[1:]):
        start, _, t0 = a[line]
        _, end, t1 = b[line]
        require((end-start)*max_hz < (1 << 32)*10**9, 'ambiguous wrap')
        delta = (t1-t0) % (1 << 32)
        require(delta > 0, 'stationary tick')
        elapsed.append(elapsed[-1]+delta)
        wraps += int(t1 < t0)
    for i, a in enumerate(jobs):
        for j in range(i+1, len(jobs)):
            b = jobs[j]
            longest = b[line][1]-a[line][0]
            shortest = b[line][0]-a[line][1]
            require(longest > 0 and shortest >= 0, 'host intervals')
            ticks = elapsed[j]-elapsed[i]
            low = max(low, (ticks-1)*1e9/longest)
            if shortest:
                high = min(high, (ticks+1)*1e9/shortest)
    require(0 < low <= high, 'inconsistent clock')
    return dict(line=line, samples=len(jobs), wraps=wraps, min_hz=low, max_hz=high)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('snapshot', type=Path)
    p.add_argument('--since', type=int, default=0, help='head from pre-run snapshot on same binding')
    p.add_argument('--max-hz', type=int, help='independently justified upper bound')
    p.add_argument('--coreglass', type=Path, help='write a newest-first host timeline')
    args = p.parse_args()
    if args.max_hz is None and args.coreglass is None:
        p.error('specify --coreglass or --max-hz')
    text = args.snapshot.read_text()
    if args.coreglass is not None:
        dump = coreglass(text, args.since)
        with args.coreglass.open('x') as f:
            f.write(dump)
    if args.max_hz is not None:
        jobs = parse(text, args.since)
        print(json.dumps([bounds(jobs, line, args.max_hz) for line in (0, 1)], indent=2))
