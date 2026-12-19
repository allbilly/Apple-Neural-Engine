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
GEOMETRY = {'standalone': 'fp16-direct', 'fused_after_matmul': 'fp16-k1-weight-one'}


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


def modes_for(op, mode):
    if op not in (*OPS, *hashes):
        raise ValueError('unexpected operation')
    if mode is None:
        return MODES[:1] if op in hashes else MODES
    if mode == 'paired' and op in OPS:
        return MODES
    if mode not in MODES or (op in hashes and mode != 'standalone'):
        raise ValueError('unsupported activation mode')
    return (mode,)


def acquire(op, adapter, digest, examples, mode=None):
    modes = modes_for(op, mode)
    if b'apple,t8103' not in Path('/proc/device-tree/compatible').read_bytes().split(b'\0'):
        raise RuntimeError('base M1 required')
    tables = dict(x=X, op=op, device='apple,t8103', fills=FILLS,
                  modes=modes, geometry=[GEOMETRY[m] for m in modes])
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
            for mode in modes:
                pair = []
                for fill in FILLS:
                    raw = subprocess.run([adapter.resolve(), op, mode, str(fill)],
                                         input=X.tobytes(), stdout=subprocess.PIPE,
                                         check=True, timeout=120).stdout
                    pair.append(words(np.frombuffer(raw, '<u2')))
                tables[mode] = np.stack(pair)
    return tables


def _validate(data):
    if not {'x', 'fills', 'op', 'device', 'adapter_sha256'}.issubset(data):
        raise ValueError('missing capture metadata')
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
    modes = tuple(m for m in MODES if m in data)
    if 'modes' in data or 'geometry' in data:
        if (not modes or 'modes' not in data or 'geometry' not in data
                or not np.array_equal(data['modes'], modes)
                or not np.array_equal(data['geometry'], [GEOMETRY[m] for m in modes])
                or (op in hashes and modes != MODES[:1])):
            raise ValueError('incompatible modes or geometry')
    elif modes != modes_for(op, None):
        # Legacy captures never supported partial acquisition.
        raise ValueError('incomplete legacy capture')
    tables = {}
    for mode in modes:
        pair = data[mode]
        if pair.shape != (2, len(X)) or pair.dtype != X.dtype:
            raise ValueError('both destination fills required')
        tables[mode] = (digest, pair)
    return op, tables


def compare(data, other=None):
    op, tables = _validate(data)
    if other is not None:
        other_op, extra = _validate(other)
        if other_op != op or tables.keys() & extra.keys():
            raise ValueError('expected complementary modes of the same operation')
        tables.update(extra)
    refs = reference(op)
    report = dict(op=op, device=str(data['device']), passed=True,
                  paired=len(tables) == 2)
    if other is None:
        report['adapter_sha256'] = str(data['adapter_sha256'])
    for mode, (digest, pair) in tables.items():
        fills = diff(*pair)
        report[mode] = dict(adapter_sha256=digest, geometry=GEOMETRY[mode],
                            fill_mismatches=fills, vs_m2=diff(pair[0], refs[mode]))
        if fills['count']:
            report['passed'] = False
    if op in hashes:
        report['vs_archived_m1'] = diff(data['standalone'][0], control(op))
        if report['vs_archived_m1']['count']:
            report['passed'] = False
    elif report['paired'] and report['passed']:
        report['fused_vs_raw'] = diff(tables[MODES[1]][1][0], tables[MODES[0]][1][0])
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
    capture.add_argument('--mode', choices=(*MODES, 'paired'))
    comparison = commands.add_parser('compare')
    comparison.add_argument('path', type=Path)
    comparison.add_argument('other', type=Path, nargs='?')
    args = parser.parse_args()
    if args.command == 'offline':
        report = offline()
        report['passed'] = all(not r['fused_vs_mac']['count'] for r in report['operations'].values())
    else:
        if args.command == 'capture':
            if args.path.exists():
                parser.error('capture already exists')
            tables = acquire(args.op, args.adapter, args.sha256, args.examples, args.mode)
            with args.path.open('xb') as f:
                np.savez_compressed(f, **tables)
        with contextlib.ExitStack() as stack:
            data = stack.enter_context(np.load(args.path))
            other = stack.enter_context(np.load(args.other)) if getattr(args, 'other', None) else None
            report = compare(data, other)
    print(json.dumps(report, indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
