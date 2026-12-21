"""Export the measured M2 activation tables as an exact RTL ROM.

Each stored table (8 ops, standalone and fused after a matmul) is split into
64-word blocks. A 12-bit directory maps every block address to one of the
unique blocks, the same scheme as the M1 activation ROM.
"""
from pathlib import Path

import numpy as np

OPS = ('relu', 'sigmoid', 'tanh', 'exp', 'gelu', 'silu', 'softplus', 'erf')
VARIANTS = ('standalone', 'fused_after_matmul')
VECTORS = Path(__file__).with_name('vectors')


def export(out):
    tables = np.stack([np.load(VECTORS/f'act_{op}.npz')[variant].astype('<u2')
                       for variant in VARIANTS for op in OPS])
    x = np.arange(65536, dtype='<u2')
    for i, op in enumerate(OPS):
        with np.load(VECTORS/f'act_{op}.npz') as data:
            for variant in VARIANTS:
                np.testing.assert_array_equal(data['x'], x, err_msg=op)
                np.testing.assert_array_equal(data[variant], tables[
                    VARIANTS.index(variant)*len(OPS) + i], err_msg=f'{op}/{variant}')
    blocks, index = np.unique(tables.reshape(-1, 64), axis=0, return_inverse=True)
    if tables.shape != (16, 65536) or index.size != 16384:
        raise ValueError('activation table geometry changed')
    np.savetxt(out/'m2-act-index.hex', index.ravel(), fmt='%03x')
    np.savetxt(out/'m2-act-data.hex', blocks.ravel(), fmt='%04x')
    np.savetxt(out/'m2-act-expected.hex', tables.ravel(), fmt='%04x')
    print(f'{len(blocks)} unique blocks, {blocks.nbytes} ROM bytes')


if __name__ == '__main__':
    export(Path('build'))
