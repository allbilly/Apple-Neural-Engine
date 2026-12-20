"""Transfer the sum32 octet hypothesis to native H13 reductions."""
from pathlib import Path
import re

import numpy as np
from silicon.layernorm_affine import round_extended_away

ROOT = Path(__file__).parent


def round_grid(x, bits=11):
    step = np.exp2(np.frexp(x)[1] - bits)
    return np.sign(x) * np.floor(np.abs(x)/step + 0.5) * step


def decode(x, direct=True):
    special = (x & 0x7c00) == 0x7c00
    high = 65536. + (x & 1023)*64. if direct else 65536.
    finite = np.where(special, np.uint16(0), x).view('<f2').astype('d')
    return np.where(special, np.where(x & 0x8000, -high, high), finite)


def partials(tile, folded):
    """Effective binary trees from the three-position cancellation probes."""
    def add(a, b):
        return round_grid(a + b)

    def triple(i):
        return add(add(tile[i], tile[i+1]), tile[i+2])

    def six(i):
        return add(triple(i), triple(i+3))

    def nine(i):
        return add(six(i), triple(i+6))

    if len(tile) == 8:
        return add(six(0), add(tile[6], tile[7]))
    tail = add(tile[30], tile[31])
    if folded:
        first = add(add(six(0), add(tile[6], tile[7])), add(tile[8], tile[9]))
        left = add(first, six(10))
        middle = add(add(tile[16], triple(17)), add(triple(20), tile[23]))
        return add(add(left, add(middle, six(24))), tail)
    return add(add(add(nine(0), nine(9)), nine(18)), add(triple(27), tail))


def reduce_values(values, op='sum', folded=False):
    width = values.shape[-1]
    if op == 'max':
        total = values.max(-1)
    else:
        lanes = values.reshape(-1, width)
        if folded:
            lanes = lanes.reshape(len(lanes), 4, -1, 8).transpose(0, 2, 1, 3).reshape(len(lanes), width)
        total = np.zeros(len(lanes))
        for start in range(0, width, 256 if folded else 512):
            block = lanes[:, start:start+(256 if folded else 512)]
            size = 32 if folded or block.shape[1] > 256 else 8
            padded = np.pad(block, ((0, 0), (0, -block.shape[1] % size)))
            parts = partials(padded.reshape(len(lanes), -1, size).T, folded)
            acc = np.zeros((2, len(lanes)))
            for i, p in enumerate(parts):
                acc[i % 2] = round_grid(acc[i % 2] + p, 24)
            total = round_grid(total + round_grid(acc[0] + acc[1], 24), 24)
        total = total.reshape(values.shape[:-1])
        if op == 'mean':
            total /= width
    return total


def reduce(x, op='sum', *, direct=True, folded=False):
    total = reduce_values(decode(x, direct), op, folded)
    with np.errstate(over='ignore'):
        return round_extended_away(total + 0.).view('<u2')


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
    with np.load(ROOT / 'm1_h13_tree.npz') as data:
        np.savetxt('build/h13-gain.hex', data['gains_npz_D_rmsnorm_normal768_whole'], fmt='%04x')
    with open('build/h13-reduce.txt', 'w') as out:
        print(verify(out))
