"""AXI transactions for the ypcb_dma board test: load, start, poll, read back.

The host address map mirrors the DMA's: 0x00 descriptor, 0x01 X, 0x02 W,
0x03 destination; the control registers are at 0x40000000.
"""
import argparse
from pathlib import Path

import numpy as np

from silicon.m1_dma import encode

CONTROL = 0x40000000


CASES = ('ones', 'negative', 'cancel')


def vector(case='ones'):
    """One 2x2 batch of 32-term dots with an exactly representable result.

    ones: every product is 1.0, each result 32.0.
    negative: every product is -1.0, each result -32.0.
    cancel: alternating +1.0/-1.0 weights, each result +0.0.
    """
    x = np.ones((2, 32), '<f2')
    if case == 'ones':
        w, value = np.ones((2, 32), '<f2'), 32.0
    elif case == 'negative':
        w, value = -np.ones((2, 32), '<f2'), -32.0
    elif case == 'cancel':
        w, value = np.tile(np.array([1.0, -1.0]*16, '<f2'), (2, 1)), 0.0
    else:
        raise ValueError(f'unknown case {case}')
    return encode(x, w), np.full((2, 2), value, '<f2').view('<u2')


def words(base, data):
    if len(data) % 4:
        raise ValueError('memory image is not word aligned')
    for i in range(0, len(data), 4):
        yield base + i, int.from_bytes(data[i:i+4], 'little')


def writes(batch):
    yield from words(0x00000000, batch.commands)
    yield from words(0x01000000, batch.inputs)
    yield from words(0x02000000, batch.weights)
    yield from words(0x03000000, batch.initial)
    yield CONTROL + 4, 0          # descriptor address
    yield CONTROL, 1             # start


def reads(batch):
    yield CONTROL
    yield CONTROL + 8
    yield from range(0x03000000, 0x03000000 + len(batch.initial), 4)


def script(batch):
    for addr, data in writes(batch):
        yield f'W {addr:08x} {data:08x}'
    yield f'P {CONTROL:08x}'
    for addr in reads(batch):
        yield f'R {addr:08x}'


def readback(batch, expected, path):
    responses = iter(path.read_text().splitlines())
    values = []
    for addr in reads(batch):
        fields = next(responses, '').split()
        if len(fields) != 2 or int(fields[0], 16) != addr:
            raise ValueError(f'missing or out-of-order read at {addr:#x}')
        values.append(int(fields[1], 16))
    if next(responses, None) is not None:
        raise ValueError('extra readback')
    status, committed, *surface = values
    if status & 4 or not status & 2:
        raise ValueError(f'DMA did not complete cleanly: status {status:#010x}')
    dots = batch.shape[0]*batch.shape[1]
    if committed != dots:
        raise ValueError(f'committed {committed}, expected {dots}')
    raw = b''.join(v.to_bytes(4, 'little') for v in surface)
    batch.compare(raw, expected)
    return dict(status=status, committed=committed, surface_sha256=_digest(raw))


def _digest(data):
    from hashlib import sha256
    return sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--commands', type=Path)
    action.add_argument('--check', type=Path, metavar='READBACK')
    parser.add_argument('--case', choices=CASES, default='ones')
    args = parser.parse_args()
    batch, expected = vector(args.case)
    if args.commands:
        args.commands.write_text('\n'.join(script(batch))+'\n')
        return
    print(readback(batch, expected, args.check))


if __name__ == '__main__':
    main()
