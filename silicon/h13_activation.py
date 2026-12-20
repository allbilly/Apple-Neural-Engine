"""Effective H13 activation ROM trained only on standalone C64 graphs."""
from pathlib import Path

import numpy as np

OPS = ('erf', 'exp', 'gelu', 'silu', 'softplus', 'tanh')
ARCHIVE = Path(__file__).with_name('m1_activations_batch_c.npz')


def control(words):
    mag = (words & 0x7fff).astype(np.int32)
    step = 1 << np.clip(9 - (mag >> 10), 0, 8)
    rounded = (mag + step // 2) & -step
    rounded = np.where(mag >= 0x7800, 0x7c00, rounded)
    return np.where(rounded, rounded | (words & 0x8000), 0).astype('<u2')


def standalone(op, width):
    return ('' if op in ('erf', 'softplus') else 'C_') + f'{op}_c{width}'


def vectors(data):
    x = np.arange(65536, dtype='<u2')
    m = control(x)
    for i, op in enumerate((*OPS, 'control')):
        graphs = []
        if op != 'control':
            name = standalone(op, 64)
            table = data[f'{name}__{name}'].ravel()
            graphs.extend((standalone(op, w), table) for w in (64, 512))
        graphs.extend((f'matmul_k{k}_{op}', m if op == 'control' else table[m])
                      for k in (1, 256))
        for name, prediction in graphs:
            np.testing.assert_array_equal(data[name + '__x'].ravel(), x)
            actual = data[f'{name}__{name}'].ravel()
            np.testing.assert_array_equal(prediction, actual, err_msg=name)
            yield i, name, actual


def export(out):
    with np.load(ARCHIVE) as data:
        rows = list(vectors(data))
    tables = np.stack([y for _, name, y in rows if name.endswith('_c64')])
    blocks, index = np.unique(tables.reshape(-1, 64), axis=0, return_inverse=True)
    if len(blocks) != 3134 or len(rows) != 26:
        raise ValueError('activation ROM geometry changed')
    np.savetxt(out / 'act-index.hex', index.ravel(), fmt='%03x')
    np.savetxt(out / 'act-data.hex', blocks.ravel(), fmt='%04x')
    np.savetxt(out / 'act-expected.hex', np.concatenate([y for _, _, y in rows]), fmt='%04x')
    print(f'{len(blocks)} unique blocks, {index.size * 12 // 8 + blocks.nbytes} packed bytes')


if __name__ == '__main__':
    export(Path('build'))
