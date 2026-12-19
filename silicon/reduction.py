"""Dual-fill H13 reduction probe protocol and strictly offline comparison models."""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from oracle.ane_numerics import ane_dot_product

FILLS = (0x55, 0xaa)
MODELS = ('paper-mac', 'wide-sum')
SCHEMA = 'freeane-reduce-sum-v1'


def vectors():
    yield 'issue2-ones', [4096] + [1]*1024
    yield 'issue2-cancel-first', [4096, -4096, 1]*16
    yield 'issue2-cancel-last', [4096, 1, -4096]*16
    for b in (1024, 3000, 4090, 8000, 16000, 30000):
        yield f'cancel-first-{b}', [b, -b, 1]*16
        yield f'cancel-last-{b}', [b, 1, -b]*16
    for name, values in (
        ('tie-even', [2048, 1]), ('tie-odd', [2050, 1]),
        ('below-half', [2048, 1-2**-11]), ('above-half', [2048, 1+2**-10]),
        ('normal-edge', [2**-14, -2**-24]), ('subnormal', [2**-24]),
        ('ceiling-below', [32752]), ('ceiling', [32768]),
        ('overflow', [65504, 65504]), ('overflow-recover', [65504, 65504, -65504]),
        ('prefix-recover', [16384, 16384, -16384]),
    ):
        yield name, values
    for width in (4, 8, 16, 32, 64, 128, 256, 512, 1024):
        for length in (width-1, width, width+1):
            yield f'length-{length}', [4096] + [1]*(length-1)
        for offset in (-2, -1, 0):
            yield f'cross-{width}-{offset}', [0]*(width+offset) + [4096, 1, -4096]


def cases():
    for name, values in vectors():
        length = len(values)
        # The other dimensions test sign, output order and both ends of the axis.
        lanes = np.zeros((2, 2, length), '<f2')
        lanes[0, 0] = values
        lanes[0, 1] = -lanes[0, 0]
        lanes[1, 0, 0] = 3
        lanes[1, 1, -1] = -7
        for axis in range(3):
            x = np.ascontiguousarray(np.moveaxis(lanes, -1, axis))
            yield dict(name=name, axis=axis, shape=list(x.shape), strides_bytes=list(x.strides),
                       input_sha256=sha256(x.tobytes()).hexdigest()), x


@lru_cache(maxsize=512)
def predict_row(data, model):
    if model == 'paper-mac':
        words = np.frombuffer(data, '<u2').tolist()
        return ane_dot_product(words, [0x3c00]*len(words))
    if model == 'wide-sum':
        with np.errstate(over='ignore'):
            total = np.frombuffer(data, '<f2').sum(dtype=np.float64)
            return int(np.asarray(total, '<f2').view('<u2'))
    raise ValueError(f'unknown model {model}')


def predict(x, axis, model):
    rows = np.moveaxis(x, axis, -1).reshape(4, -1)
    return np.array([predict_row(row.tobytes(), model) for row in rows], '<u2').tobytes()


def request(meta, x, fill):
    return dict(**meta, schema=SCHEMA, op='reduce_sum', dtype='fp16-le', inputs=1,
                input_hex=x.tobytes().hex(), fill=fill, output_shape=[2, 2],
                destination_hex=(bytes([fill])*8).hex())


def valid_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def check_receipt(receipt, meta, fill):
    expected = dict(schema=SCHEMA, device='apple,t8103', placement='ANE', op='reduce_sum',
                    inputs=1, submissions=1, fill=fill, input_sha256=meta['input_sha256'],
                    axis=meta['axis'], shape=meta['shape'], output_shape=[2, 2])
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError(f'invalid native reduction receipt for {meta["name"]}')
    for key in ('descriptor_sha256', 'placement_sha256'):
        if not valid_hash(receipt.get(key)):
            raise ValueError(f'missing {key}')
    if len(bytes.fromhex(receipt['output_hex'])) != 8:
        raise ValueError('expected four raw FP16 outputs')


def native_runner(path, expected_hash):
    import fcntl
    import os
    if not valid_hash(expected_hash) or sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError('adapter hash mismatch')
    if b'apple,t8103' not in Path('/proc/device-tree/compatible').read_bytes().split(b'\0'):
        raise RuntimeError('base M1 required')
    if not os.access('/dev/accel/accel0', os.R_OK | os.W_OK):
        raise RuntimeError('ANE device unavailable')

    def submit(meta, x, fill):
        result = subprocess.run([path.resolve()], input=json.dumps(request(meta, x, fill)),
                                text=True, stdout=subprocess.PIPE, check=True, timeout=30)
        receipt = json.loads(result.stdout)
        check_receipt(receipt, meta, fill)
        return receipt

    with (Path.home()/'ane.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return collect(submit, dict(kind='hardware', device='apple,t8103', adapter_sha256=expected_hash))


def collect(submit, source):
    records = []
    for meta, x in cases():
        runs = [submit(meta, x, fill) for fill in FILLS]
        records.append(dict(case=meta, runs=runs))
    return dict(schema=SCHEMA, source=source, records=records)


def simulate(model):
    def submit(meta, x, fill):
        dst = bytearray([fill]*8)
        dst[:] = predict(x, meta['axis'], model)
        return dict(fill=fill, output_hex=dst.hex())
    return collect(submit, dict(kind='simulation', model=model))


def compare(bundle, require_hardware=False):
    if bundle.get('schema') != SCHEMA:
        raise ValueError('unsupported capture schema')
    source = bundle['source']
    hardware = source.get('kind') == 'hardware'
    if require_hardware and not hardware:
        raise ValueError('simulated fixtures cannot establish native hardware results')
    if hardware:
        if source.get('device') != 'apple,t8103' or not valid_hash(source.get('adapter_sha256')):
            raise ValueError('missing base M1 adapter provenance')
    elif source.get('kind') != 'simulation' or source.get('model') not in (*MODELS, 'rtl/m1'):
        raise ValueError('unknown fixture source')
    records = bundle['records']
    mismatches = {model: [] for model in MODELS}
    unstable = []
    controls = []
    issue2 = {}
    for (meta, x), record in zip(cases(), records, strict=True):
        if record['case'] != meta:
            raise ValueError(f'input or layout mismatch at {meta["name"]}')
        runs = record['runs']
        if [r['fill'] for r in runs] != list(FILLS):
            raise ValueError('expected both destination fills in order')
        if hardware:
            for run in runs:
                check_receipt(run, meta, run['fill'])
            for key in ('descriptor_sha256', 'placement_sha256'):
                if runs[0][key] != runs[1][key]:
                    raise ValueError(f'{key} changed across fills')
        a, b = [np.frombuffer(bytes.fromhex(run['output_hex']), '<u2') for run in runs]
        if a.size != 4 or b.size != 4:
            raise ValueError('wrong output length')
        label = f"{meta['name']}/axis{meta['axis']}"
        for i in np.flatnonzero(a != b):
            unstable.append(dict(case=label, index=int(i), fill55=f'{a[i]:04x}', fillaa=f'{b[i]:04x}'))
        if tuple(a[2:]) != (0x4200, 0xc700):
            controls.append(dict(case=label, actual=[f'{word:04x}' for word in a[2:]]))
        if meta['name'].startswith('issue2-'):
            issue2[label] = f'{a[0]:04x}'
        for model in MODELS:
            expected = np.frombuffer(predict(x, meta['axis'], model), '<u2')
            for i in np.flatnonzero(a != expected):
                mismatches[model].append(dict(case=label, index=int(i),
                                              expected=f'{expected[i]:04x}', actual=f'{a[i]:04x}'))
    return dict(source=source, cases=len(records), outputs=len(records)*4, issue2_bits=issue2,
                fill_mismatches=unstable, control_mismatches=controls, model_mismatches=mismatches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    sim = commands.add_parser('simulate')
    sim.add_argument('--model', choices=MODELS, default=MODELS[0])
    capture = commands.add_parser('capture')
    capture.add_argument('--adapter', type=Path, required=True)
    capture.add_argument('--sha256', required=True)
    check = commands.add_parser('compare')
    check.add_argument('--require-hardware', action='store_true')
    check.add_argument('--expect', choices=MODELS)
    check.add_argument('--report', type=Path)
    for cmd in (sim, capture, check):
        cmd.add_argument('path', type=Path)
    args = parser.parse_args()
    if args.command == 'compare':
        bundle = json.loads(args.path.read_text())
    else:
        if args.path.exists():
            parser.error('capture path already exists')
        bundle = (simulate(args.model) if args.command == 'simulate'
                  else native_runner(args.adapter, args.sha256))
        with args.path.open('x') as f:
            json.dump(bundle, f, indent=2)
    report = compare(bundle, getattr(args, 'require_hardware', False))
    if getattr(args, 'report', None):
        with args.report.open('x') as f:
            json.dump(report, f, indent=2)
    counts = {model: len(values) for model, values in report['model_mismatches'].items()}
    print(report['source'], report['cases'], 'cases,', report['outputs'], 'outputs per fill')
    print('fill mismatches:', len(report['fill_mismatches']),
          'control mismatches:', len(report['control_mismatches']), 'model mismatches:', counts)
    print('issue #2 FP16 bits:', report['issue2_bits'])
    if report['fill_mismatches']:
        raise SystemExit(f"inconsistent writes: {report['fill_mismatches'][0]}")
    if report['control_mismatches']:
        raise SystemExit(f"invalid endpoint controls: {report['control_mismatches'][0]}")
    expect = getattr(args, 'expect', None)
    if expect and counts[expect]:
        raise SystemExit(f"first mismatch: {report['model_mismatches'][expect][0]}")


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, FileExistsError) as exc:
        raise SystemExit(f'invalid reduction capture: {exc}') from exc
