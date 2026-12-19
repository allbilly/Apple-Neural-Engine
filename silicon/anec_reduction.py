"""Standalone H13 width-64 reduction probes. No reshaping of longer reductions."""
import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np

from silicon import anec_compat
from silicon.anec_activation import TILE, _mapped_task
from silicon.audit_h13 import PACKETS, require
from silicon.reduction import FILLS, predict_row


PACKAGES = {
    'sum': 'c502f672ce9309446d28482d7ff92f5b8fa37727e9ad7c86fdff4d351391a425',
    'mean': 'dd04283aa0e23ef4a608500bb95bdca5e07f429da0668a8099c12f232469f6c9',
    'max': '0e21c38691b4fb5eb3f83c533ff696b1cc1e48655205b306884fa4e61cd175ed',
}


def validate(op, package):
    require(op in PACKAGES and sha256(package).hexdigest() == PACKAGES[op], 'unreviewed ANEC')
    require(len(package) == 4096+512+TILE, 'package size')
    require(struct.unpack_from('<QIIQQII32I', package) ==
            (16896, 504, 1, 504, TILE, 1, 1, 2, 0, 0, 0, 1, 1, *([0]*26)), 'header')
    require(struct.unpack_from('<12Q', package, 168+4*48) ==
            (1, 1, 1, 1, 64, 64, 1, 1, 1, 64, 128, 128), 'surface layout')
    require(not any(package[4096+504:]), 'padding or constants')
    words = struct.unpack_from('<126I', package, 4096)
    require(words[:10] == (0x02400000, 0, 0x42a, 0, 0xfff86a, 0, 0x30009800,
                           0, 0x24025, 0), 'bootstrap or BAR selectors')
    pos = 10
    regs = {}
    for base, count in PACKETS:
        require(words[pos] == ((count-1) << 26 | base), 'register packet')
        pos += 1
        regs.update((base+4*i, words[pos+i]) for i in range(count))
        pos += count
    require(pos == 126 and regs[0] == 0x10040 and regs[0x24] == 0x10001, 'geometry')
    require(regs[0x13800] == 0x33881 and regs[0x13804] == 0x8880
            and regs[0x17800] == 0x40000c1, 'DMA configuration')
    for base, span in ((0x13808, 128), (0x17804, 64)):
        require([regs[base+i*4] for i in range(5)] == [0]+[span]*4, 'DMA bounds')
    require((regs[0x4800], regs[0x8800], regs[0x880c]) ==
            (4 if op == 'max' else 0, 2 if op == 'max' else 0,
             0x3c800000 if op == 'mean' else 0x3f800000), 'operation')


def inputs():
    rows = np.vstack([np.eye(64), np.ones(64), -np.arange(1, 65),
                      [4096]+[1]*63, [4096, -4096, 1]*16+[0]*16,
                      [4096, 1, -4096]*16+[0]*16, [65504]*64,
                      [2**-24]*64, [-0.]*64]).astype('<f2').view('<u2')
    return np.vstack([rows, np.arange(65536, dtype='<u2').reshape(-1, 64)])


def capture_pair(op, package, device, rows):
    package = bytes(package)
    validate(op, package)
    require(rows.ndim == 2 and rows.shape[1] == 64 and len(rows) > 0
            and rows.dtype == '<u2', 'expected N x 64 raw FP16 words')
    pair = np.empty((2, len(rows)), '<u2')
    with _mapped_task(device, package, TILE, 504) as (src, dst, submit):
        for i, fill in enumerate(FILLS):
            for j, row in enumerate(rows):
                src[:] = row.tobytes().ljust(TILE, b'\0')
                submit(fill)
                pair[i, j] = int.from_bytes(dst[:2], 'little')
    return pair


def minimal_sequence():
    for values in ([1]*64, [4096]+[1]*63):
        row = np.asarray(values, dtype='<f2').tobytes()
        for fill in FILLS:
            yield row, fill


def _header(package, identity):
    kernel, build, drm = identity
    return dict(format='sum64-minimal-v1', device='apple,t8103/accel0',
                kernel=kernel, build=build, drm=list(drm), anec=PACKAGES['sum'],
                descriptor=sha256(package[4096:4600]).hexdigest())


def _entry(index, row, fill, raw):
    return dict(sequence=index, input=row.hex(), input_sha256=sha256(row).hexdigest(),
                fill=fill, ioctl_return=0, output=raw.hex(),
                output_sha256=sha256(raw).hexdigest())


def _check_word(index, raw, previous):
    word = int.from_bytes(raw[:2], 'little')
    if index < 2:
        require(word == 0x5400, 'incorrect ones control')
    if index % 2:
        require(word == previous, 'destination fill disagreement')
    return word


def capture_minimal(package, device):
    package = bytes(package)
    validate('sum', package)
    runs = []
    previous = None
    with _mapped_task(device, package, TILE, 504, check_commands=True) as (src, dst, submit):
        for index, (row, fill) in enumerate(minimal_sequence()):
            src[:] = row.ljust(TILE, b'\0')
            identity = submit(fill)
            require(src[:] == row.ljust(TILE, b'\0') and
                    dst[64:] == bytes([fill])*(TILE-64), 'unexpected memory modification')
            raw = dst[:64]
            previous = _check_word(index, raw, previous)
            runs.append(_entry(index, row, fill, raw))
    return dict(_header(package, identity), runs=runs)


def verify_minimal(package, receipt):
    validate('sum', package)
    require(isinstance(receipt, dict), 'invalid receipt')
    runs = receipt.get('runs')
    require(isinstance(runs, list) and len(runs) == 4, 'expected four submissions')
    header = {k: v for k, v in receipt.items() if k != 'runs'}
    require(any(digest == PACKAGES['sum'] and json.dumps(header, sort_keys=True) ==
                json.dumps(_header(package, (kernel, build, drm)), sort_keys=True)
                for kernel, build, drm, digest in anec_compat.QUALIFIED), 'unqualified receipt')
    previous = None
    for index, (row, fill) in enumerate(minimal_sequence()):
        entry = runs[index]
        require(isinstance(entry, dict) and isinstance(entry.get('output'), str)
                and len(entry['output']) == 128, 'invalid output')
        raw = bytes.fromhex(entry['output'])
        expected = _entry(index, row, fill, raw)
        require(json.dumps(entry, sort_keys=True) == json.dumps(expected, sort_keys=True),
                'invalid submission receipt')
        previous = _check_word(index, raw, previous)
    return dict(submissions=4, control='0x5400', discriminator=f'0x{previous:04x}',
                matches={0x6c0f: 'paper-mac', 0x6c10: 'wide'}.get(previous, 'neither'))


def compare(data):
    op = str(data['op'])
    x = inputs()
    pair = data['standalone']
    require(op in PACKAGES and str(data['anec_sha256']) == PACKAGES[op]
            and str(data['source']) == 'apple,t8103/standalone'
            and np.array_equal(data['fills'], FILLS) and data['x'].dtype == x.dtype
            and np.array_equal(data['x'], x) and pair.dtype == x.dtype
            and pair.shape == (2, len(x)), 'invalid reduction capture')
    with np.errstate(all='ignore'):
        wide = x.view('<f2').astype('d')
        ref = getattr(wide, op)(axis=1).astype('<f2').view('<u2')
    a, b = pair
    report = dict(op=op, submissions=pair.size, fill_mismatches=np.flatnonzero(a != b).tolist(),
                  control_mismatches=np.flatnonzero(a[:66] != ref[:66]).tolist(),
                  wide_mismatches=np.flatnonzero(a != ref).tolist())
    if op == 'sum':
        paper = [predict_row(row.tobytes(), 'paper-mac') for row in x]
        report['paper_mismatches'] = np.flatnonzero(a != paper).tolist()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest='command', required=True)
    for name in ('minimal', 'verify-minimal'):
        sub = cmds.add_parser(name)
        sub.add_argument('package', type=Path)
        sub.add_argument('path', type=Path)
    cap = cmds.add_parser('capture')
    cap.add_argument('op', choices=PACKAGES)
    cap.add_argument('package', type=Path)
    cap.add_argument('path', type=Path)
    cmds.add_parser('compare').add_argument('path', type=Path)
    args = parser.parse_args()
    if args.command == 'verify-minimal':
        print(json.dumps(verify_minimal(args.package.read_bytes(), json.loads(args.path.read_text()))))
        return
    if args.command in ('capture', 'minimal'):
        minimal = args.command == 'minimal'
        package = args.package.read_bytes()
        validate('sum' if minimal else args.op, package)
        if args.path.exists():
            parser.error('capture exists')
        with (Path.home()/'ane.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with open('/dev/accel/accel0', 'r+b', buffering=0) as device:
                try:
                    if minimal:
                        receipt = capture_minimal(package, device.fileno())
                        report = verify_minimal(package, receipt)
                        with args.path.open('x') as f:
                            json.dump(receipt, f, indent=2)
                        print(json.dumps(report))
                        return
                    rows = inputs()
                    pair = capture_pair(args.op, package, device.fileno(), rows)
                except (RuntimeError, ValueError, OSError) as exc:
                    parser.error(str(exc))
        with args.path.open('xb') as f:
            np.savez_compressed(f, op=args.op, anec_sha256=PACKAGES[args.op], fills=FILLS,
                                source='apple,t8103/standalone', x=rows, standalone=pair)
    with np.load(args.path) as data:
        report = compare(data)
    print(json.dumps(report))
    if report['fill_mismatches'] or report['control_mismatches']:
        raise SystemExit('inconsistent fills or incorrect reduction controls')


if __name__ == '__main__':
    main()
