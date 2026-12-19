"""Exhaustive raw FP16 activation comparisons and Asahi capture."""
import argparse
import contextlib
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from oracle.m2_mac import m2_dot
from silicon.capture_activations import capture_pair, hashes

ROOT = Path(__file__).parent
OPS = ('silu', 'tanh', 'gelu', 'exp', 'erf', 'softplus')
MODES = ('standalone', 'fused_after_matmul')
X = np.arange(65536, dtype='<u2')
FILLS = (0x55, 0xaa)


def words(a):
    if a.shape != X.shape or a.dtype != X.dtype:
        raise ValueError('expected 65536 little-endian uint16 words')
    return a


def validate_x(x):
    if not np.array_equal(words(x), X):
        raise ValueError('missing or reordered FP16 inputs')


def diff(a, b):
    indices = np.flatnonzero(words(a) != words(b))
    return dict(count=len(indices), examples=[
        dict(input=f'{i:04x}', actual=f'{a[i]:04x}', reference=f'{b[i]:04x}')
        for i in indices[:5]])


def reference(op):
    with np.load(ROOT/'vectors'/f'act_{op}.npz') as data:
        validate_x(data['x'])
        return {m: words(data[m]) for m in MODES}


def control(op):
    with np.load(ROOT/'m1_activations.npz') as data:
        validate_x(data['x'])
        return words(data[op])


def offline():
    mac = np.fromiter((m2_dot([i], [0x3c00]) for i in range(len(X))), '<u2')
    report = {}
    for op in (*OPS, *hashes):
        stand, fused = reference(op).values()
        row = report[op] = dict(fused_vs_raw=diff(fused, stand),
                                fused_vs_mac=diff(fused, stand[mac]))
        if op in hashes:
            row['archived_m1_vs_m2'] = diff(control(op), stand)
    return dict(source='archived M2 tables and M1 standalone controls',
                mac_changes=diff(mac, X), operations=report)


def acquire(op, adapter, digest, examples):
    if b'apple,t8103' not in Path('/proc/device-tree/compatible').read_bytes().split(b'\0'):
        raise RuntimeError('base M1 required')
    tables = dict(x=X, op=op, device='apple,t8103', fills=FILLS)
    with (Path.home()/'ane.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if op in hashes:
            with contextlib.redirect_stdout(sys.stderr):
                pair = capture_pair(op, examples, X)
            tables['adapter_sha256'] = hashes[op]
            tables['standalone'] = np.stack(pair)
        else:
            if not adapter or hashlib.sha256(adapter.read_bytes()).hexdigest() != digest:
                raise ValueError('reviewed activation adapter and matching SHA256 required')
            tables['adapter_sha256'] = digest
            for mode in MODES:
                pair = []
                for fill in FILLS:
                    raw = subprocess.run([adapter.resolve(), op, mode, str(fill)],
                                         input=X.tobytes(), stdout=subprocess.PIPE,
                                         check=True, timeout=120).stdout
                    pair.append(words(np.frombuffer(raw, '<u2')))
                tables[mode] = np.stack(pair)
    return tables


def compare(data):
    validate_x(data['x'])
    if not np.array_equal(data['fills'], FILLS):
        raise ValueError('expected destination fills 0x55 and 0xaa')
    op = str(data['op'])
    if op not in (*OPS, *hashes) or str(data['device']) != 'apple,t8103':
        raise ValueError('unexpected operation or device')
    digest = str(data['adapter_sha256'])
    if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('invalid adapter hash')
    if op in hashes and digest != hashes[op]:
        raise ValueError('unknown control script')
    refs = reference(op)
    report = dict(op=op, device=str(data['device']), adapter_sha256=digest, passed=True)
    for mode in (MODES[:1] if op in hashes else MODES):
        pair = data[mode]
        if pair.shape != (2, len(X)):
            raise ValueError('both destination fills required')
        fills = diff(*pair)
        report[mode] = dict(fill_mismatches=fills, vs_m2=diff(pair[0], refs[mode]))
        if fills['count']:
            report['passed'] = False
    if op in hashes:
        report['vs_archived_m1'] = diff(data['standalone'][0], control(op))
        if report['vs_archived_m1']['count']:
            report['passed'] = False
    else:
        report['fused_vs_raw'] = diff(data[MODES[1]][0], data[MODES[0]][0])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('offline')
    capture = commands.add_parser('capture')
    capture.add_argument('op', choices=(*OPS, *hashes))
    capture.add_argument('path', type=Path)
    capture.add_argument('--examples', type=Path, default=Path.home()/'ane/examples')
    capture.add_argument('--adapter', type=Path)
    capture.add_argument('--sha256')
    commands.add_parser('compare').add_argument('path', type=Path)
    args = parser.parse_args()
    if args.command == 'offline':
        report = offline()
        report['passed'] = all(not r['fused_vs_mac']['count'] for r in report['operations'].values())
    else:
        if args.command == 'capture':
            if args.path.exists():
                parser.error('capture already exists')
            tables = acquire(args.op, args.adapter, args.sha256, args.examples)
            with args.path.open('xb') as f:
                np.savez_compressed(f, **tables)
        with np.load(args.path) as data:
            report = compare(data)
    print(json.dumps(report, indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
