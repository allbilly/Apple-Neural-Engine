"""Transfer the sum32 octet hypothesis to native H13 reductions."""
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).parent


def round_grid(x, bits=11):
    step = np.exp2(np.maximum(-24, np.frexp(x)[1] - bits))
    return np.sign(x) * np.floor(np.abs(x)/step + 0.5) * step


def decode(x, direct=True):
    special = (x & 0x7c00) == 0x7c00
    high = 65536. + (x & 1023)*64. if direct else 65536.
    finite = np.where(special, np.uint16(0), x).view('<f2').astype('d')
    return np.where(special, np.where(x & 0x8000, -high, high), finite)


def reduce(x, op='sum', *, direct=True, folded=False):
    values = decode(x, direct)
    width = x.shape[-1]
    if op == 'max':
        total = values.max(-1)
    else:
        lanes = np.pad(values.reshape(-1, width), ((0, 0), (0, -width % 8)))
        a, b, c, d, e, f, g, h = lanes.reshape(len(lanes), -1, 8).T
        left = round_grid(round_grid(a + b) + c)
        right = round_grid(round_grid(d + e) + f)
        parts = round_grid(round_grid(left + right) + round_grid(g + h))
        if folded:
            # Candidate for 4-row tiles. Only sparse probes constrain this tree.
            tile = lanes.reshape(len(lanes), -1, 32).T
            parts = np.zeros_like(tile[0])
            for i in range(0, 32, 3):
                triple = round_grid(tile[i] + tile[i+1])
                if i+2 < 32:
                    triple = round_grid(triple + tile[i+2])
                parts = round_grid(parts + triple)
        elif width > 256:
            parts = round_grid(left + d) + round_grid(round_grid(round_grid(e + f) + g) + h)
        acc = np.zeros((2, len(lanes)))
        for i, p in enumerate(parts):
            acc[i % 2] = round_grid(acc[i % 2] + p, 24)
        total = round_grid(acc[0] + acc[1], 24).reshape(x.shape[:-1])
        if op == 'mean':
            total /= width
    with np.errstate(over='ignore'):
        return round_grid(total).astype('<f2').view('<u2')


def graphs():
    for batch in ('w64', 'widths', 'batch_b'):
        with np.load(ROOT / f'm1_reduce_{batch}.npz') as data:
            for key in data:
                if not key.endswith('__x'):
                    continue
                name = key[:-3]
                op = re.search('sum|mean|max', name)[0]
                axis = int(name.split('_ax')[1][0]) if '_ax' in name else 3
                x = np.moveaxis(data[key], axis + 1, -1)
                folded = (axis != 3 or batch == 'widths') and x.shape[-1] >= 128 and x.shape[-1] % 128 == 0
                yield batch, name, op, x.reshape(-1, x.shape[-1]), data[name+'__'+name].ravel(), axis == 3, folded


def verify(out=None):
    counts = {}
    for batch, name, op, x, y, direct, folded in graphs():
        p = reduce(x, op, direct=direct, folded=folded)
        np.testing.assert_array_equal(p, y, err_msg=name)
        counts[batch] = counts.get(batch, 0) + y.size
        if out is not None:
            mode = ('sum', 'mean', 'max').index(op)
            for row, word in zip(x, y):
                print(len(row), mode, int(direct), int(folded), f'{word:04x}', file=out)
                print(' '.join(f'{v:04x}' for v in row), file=out)
    return counts


if __name__ == '__main__':
    with open('build/h13-reduce.txt', 'w') as out:
        print(verify(out))
