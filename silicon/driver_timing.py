"""Measure blocking FreeANE submissions, optionally using Asahi profile_last."""
import argparse
import ctypes as c
import fcntl
import hashlib
import json
from pathlib import Path
import platform
import re

import numpy as np

MODULE = Path('/sys/module/ane')
STAGES = ('enqueue_ns', 'push_ns', 'wait_ns', 'irq_ns', 'release_ns')
FIELDS = {'tasks', 'poll_sleep_us', *STAGES, 'irq0', 'irq1', 'result'}
OBSERVER = c.CFUNCTYPE(None, c.c_longlong)


def status(params):
    enabled = params/'profile_submit'
    if not enabled.exists():
        return 'unavailable'
    if enabled.read_text().strip() not in ('Y', '1'):
        return 'disabled'
    if not (params/'profile_last').is_file():
        raise RuntimeError('profile_submit enabled without profile_last')
    return 'enabled'


def parse_profile(line, tasks=4, host_ns=None):
    """Validate one global last-submission snapshot, never infer missing stages."""
    record = {}
    for token in line.split():
        match = re.fullmatch(r'(\w+)=(-?\d+)', token)
        if not match or match[1] in record:
            raise ValueError('invalid or duplicate driver field')
        record[match[1]] = int(match[2])
    if set(record) != FIELDS:
        raise ValueError('unexpected driver fields')
    if record['result'] != 0 or record['tasks'] != tasks:
        raise ValueError('failed submission or unexpected task count')
    if min(record.values()) < 0 or record['poll_sleep_us'] > 1000:
        raise ValueError('invalid driver measurement')
    if not record['irq0'] + record['irq1']:
        raise ValueError('missing completion events')
    record['submission_ns'] = record['enqueue_ns'] + record['push_ns']
    record['cleanup_ns'] = record['irq_ns'] + record['release_ns']
    total = sum(record[key] for key in STAGES)
    if not total or (host_ns is not None and total > host_ns):
        raise ValueError('driver stages inconsistent with host interval')
    if host_ns is not None:
        record['unaccounted_ns'] = host_ns-total
    return record


def summarize(records):
    return {key: dict(zip(('p50', 'p95', 'p99'),
                          np.percentile([r[key] for r in records], [50, 95, 99]).tolist()))
            for key in records[0] if key.endswith('_ns')}


def measure(lib, device, m, n, k, repeats, params, mode):
    x = np.ones((m, k), 'f')
    y = np.empty((m, n), 'f')
    w = np.full((n, k), 2**-10, 'e')
    w[:, 3::4] *= -1
    snapshots = []
    errors = []

    @OBSERVER
    def observe(ns):
        # ctypes ignores callback exceptions. Propagate them after freeane_run.
        try:
            line = None
            if mode == 'enabled':
                line = (params/'profile_last').read_text()
            snapshots.append((ns, line))
        except Exception as exc:
            errors.append(exc)

    plan = lib.freeane_prepare(device, n, k, w.ctypes.data)
    if not plan:
        raise RuntimeError(f'prepare failed: {(n,k)}')
    records = []
    try:
        lib.observe_submit(observe)
        for iteration in range(-1, repeats):
            snapshots.clear()
            before = lib.freeane_submissions(device)
            ok = lib.freeane_run(plan, m, x.ctypes.data, y.ctypes.data)
            submitted = lib.freeane_submissions(device) - before
            if errors:
                raise errors[0]
            if not ok or not np.all(y == k/2048):
                raise RuntimeError(f'output mismatch: {(m,n,k)}')
            if len(snapshots) != submitted or submitted != (m+31)//32:
                raise RuntimeError('submission and snapshot counts differ')
            if abs(sum(ns for ns, _ in snapshots) - lib.phase_us(1)*1000) > 1:
                raise RuntimeError('inconsistent host submission times')
            if status(params) != mode:
                raise RuntimeError('driver profiling changed during measurement')
            for batch, (ns, line) in enumerate(snapshots):
                rec = dict(iteration=iteration, batch=batch, blocking_ns=ns)
                if line is not None:
                    rec.update(parse_profile(line, host_ns=ns))
                if iteration >= 0:
                    records.append(rec)
    finally:
        lib.observe_submit(OBSERVER())
        lib.freeane_weight_free(plan)
    return dict(shape=[m,n,k], submissions=len(records), percentiles=summarize(records),
                samples=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library', type=Path)
    parser.add_argument('--repeats', type=int, default=100)
    parser.add_argument('--require-driver', action='store_true')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('positive repeats required')
    lib = c.CDLL(str(args.library.resolve()))
    P, I = c.c_void_p, c.c_int
    lib.freeane_open.restype = P
    lib.freeane_prepare.argtypes = [P, I, I, P]
    lib.freeane_prepare.restype = P
    lib.freeane_run.argtypes = [P, I, P, P]
    lib.freeane_submissions.argtypes = [P]
    lib.freeane_submissions.restype = c.c_uint64
    lib.freeane_weight_free.argtypes = lib.freeane_close.argtypes = [P]
    lib.phase_us.argtypes = [I]
    lib.phase_us.restype = c.c_double
    lib.observe_submit.argtypes = [OBSERVER]
    lib.observe_submit.restype = None
    params = MODULE/'parameters'
    with (Path.home()/'ane.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        mode = status(params)
        if args.require_driver and mode != 'enabled':
            parser.error(f'ANE profile_submit {mode}; cannot separate driver stages')
        note = MODULE/'notes/.note.gnu.build-id'
        report = dict(kernel=platform.release(), driver_profile=mode,
                      module_build_id=note.read_bytes()[16:].hex() if note.exists() else None,
                      library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
                      repeats=args.repeats, cases=[])
        device = lib.freeane_open()
        if not device:
            raise RuntimeError('ANE unavailable')
        try:
            for shape in [(1, 192, 192), (32, 768, 768), (33, 768, 768), (32, 1536, 768)]:
                report['cases'].append(measure(lib, device, *shape, args.repeats, params, mode))
        finally:
            lib.freeane_close(device)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
