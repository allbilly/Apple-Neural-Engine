"""Standalone H13 width-64 reduction probes. No reshaping of longer reductions."""
import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np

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
    cap = cmds.add_parser('capture')
    cap.add_argument('op', choices=PACKAGES)
    cap.add_argument('package', type=Path)
    cap.add_argument('path', type=Path)
    cmds.add_parser('compare').add_argument('path', type=Path)
    args = parser.parse_args()
    if args.command == 'capture':
        package = args.package.read_bytes()
        validate(args.op, package)
        if args.path.exists():
            parser.error('capture exists')
        rows = inputs()
        with (Path.home()/'ane.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with open('/dev/accel/accel0', 'r+b', buffering=0) as device:
                try:
                    pair = capture_pair(args.op, package, device.fileno(), rows)
                except RuntimeError as exc:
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
