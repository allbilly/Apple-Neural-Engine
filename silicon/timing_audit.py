"""Read-only timing inventory and proposed experiments. Never submits work."""
from collections import Counter
import csv
import json
from pathlib import Path
import re

from silicon.driver_timing import FIELDS, parse_profile, status


def inventory(sysfs=Path('/sys')):
    module = sysfs/'module/ane'
    events = sysfs/'kernel/tracing/available_events'
    try:
        matches = [s for s in events.read_text().splitlines()
                   if re.search(r'(^|[:_])ane([:_]|$)', s, re.I)]
        trace = dict(state='readable', candidates=matches)
    except OSError as exc:
        trace = dict(state=type(exc).__name__, candidates=None)
    pmu = sysfs/'bus/event_source/devices'
    return dict(perf_sources=sorted(p.name for p in pmu.iterdir()),
                driver_profile=status(module/'parameters'), tracefs=trace)


def archived_counts(path):
    """Count observed drain signatures; task count comes from the request."""
    counts = Counter()
    with path.open() as f:
        for row in csv.DictReader(f):
            line = ' '.join(f'{key}={row[key]}' for key in sorted(FIELDS))
            r = parse_profile(line, host_ns=int(row['blocking_ns']))
            counts[r['tasks'], r['irq0'], r['irq1']] += 1
    return [dict(tasks=t, irq0=a, irq1=b, samples=n)
            for (t, a, b), n in sorted(counts.items())]


def shape(n, k):
    # 2fb6952: one full batch, no padding below 768, four requested tasks.
    if not (768 <= n <= 16384 and 768 <= k <= 4096 and n % 32 == k % 32 == 0):
        raise ValueError('unsupported unpadded geometry')
    return dict(m=32, n=n, k=k, macs=32*n*k, weight_bytes=2*n*k,
                input_bytes=64*k, output_bytes=64*n)


def experiments():
    return {
        'dma': dict(required=['synchronized DMA and compute busy intervals', 'transfer bytes'],
                    shapes=[shape(3072, 2048), shape(1536, 4096), shape(4096, 1536)]),
        'banking': dict(required=['verified SRAM pitch and bank mapping', 'bank conflict cycles'],
                        shapes=[shape(2048, 2048), shape(2016, 2080), shape(2080, 2016)]),
        'tiles': dict(required=['verified tile boundaries', 'tile ready/start/end timestamps',
                               'stall reason or dependency trace'],
                      shapes=[shape(n, 1536) for n in (4064, 4096, 4128)]),
    }


def busy_overlap(dma, compute):
    """Intersect half-open intervals in a shared clock, unioning each engine first."""
    def union(intervals):
        merged = []
        for start, end in sorted(intervals):
            if type(start) is not int or type(end) is not int or not 0 <= start < end:
                raise ValueError('invalid clock interval')
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(end, merged[-1][1])
            else:
                merged.append([start, end])
        if not merged:
            raise ValueError('missing engine intervals')
        return merged

    a, b = union(dma), union(compute)
    i = j = overlap = 0
    while i < len(a) and j < len(b):
        left, right = a[i], b[j]
        overlap += max(0, min(left[1], right[1])-max(left[0], right[0]))
        if left[1] <= right[1]:
            i += 1
        else:
            j += 1
    return dict(dma_ticks=sum(y-x for x, y in a), compute_ticks=sum(y-x for x, y in b),
                simultaneous_ticks=overlap)


if __name__ == '__main__':
    print(json.dumps(dict(host=inventory(), archived=archived_counts(
        Path(__file__).with_name('m1_driver_timing.csv')), proposed=experiments(),
        hardware_submissions=0), indent=2))
