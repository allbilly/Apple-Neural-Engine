"""Compare two archived H13 stats probes in macOS 15, 26 order."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from silicon.h13_stats_probe import DEBUG_SECTION, section_image


def payload(directory, mode, run):
    if run.get('error') or 'debug_info' not in run:
        raise ValueError(f'{directory}/{mode}: compile or parse failed')
    raw = section_image((directory / f'{mode}.hwx').read_bytes(), *DEBUG_SECTION)
    if raw is None:
        if run['debug_info']:
            raise ValueError(f'{directory}/{mode}: missing payload')
        return None, set()
    if sha256(raw).hexdigest() != run['debug_info_sha256']:
        raise ValueError(f'{directory}/{mode}: payload hash mismatch')
    root = run['command'][1].encode()
    normalized = raw.replace(root + b'/', b'<root>/')
    flags = {s.decode() for s in re.findall(rb'--[!-~]+', normalized)}
    return dict(size=len(raw), sha256=run['debug_info_sha256'],
                root_occurrences=raw.count(root + b'/'),
                normalized_sha256=sha256(normalized).hexdigest()), flags


def compare(left, right):
    dirs = left, right
    a, b = reports = [json.loads((d / 'stats_probe.json').read_bytes()) for d in dirs]
    for field in ('case', 'requested_target', 'mil_sha256', 'weights_bytes', 'modes'):
        if a[field] != b[field]:
            raise ValueError(f'mismatched {field}')
    rows = {}
    for mode in a['modes']:
        (x, xf), (y, yf) = [payload(d, mode, r['runs'][mode])
                            for d, r in zip(dirs, reports)]
        if x is None and y is None:
            continue
        rows[mode] = dict(macos15=x, macos26=y, removed=sorted(xf - yf),
                          added=sorted(yf - xf),
                          normalized_equal=bool(x and y and
                              x['normalized_sha256'] == y['normalized_sha256']))
    if 'debug' not in rows:
        raise ValueError('neither compiler emitted the debug payload')
    return dict(case=a['case'], mil_sha256=a['mil_sha256'], modes=rows,
                cache=[r.get('cache_probe', {}).get('status') for r in reports])


if __name__ == '__main__':
    print(json.dumps(compare(*map(Path, sys.argv[1:])), indent=2))
