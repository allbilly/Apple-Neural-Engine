"""Export independent stage checks, never whole-graph predictions."""
from pathlib import Path
import numpy as np

from silicon.h13_reduction import ROOT


def export(out):
    count = 0
    with np.load(ROOT / 'm1_norm_batch_d.npz') as data, (out/'norm.hex').open('w') as fp:
        def emit(op, x, b, y):
            nonlocal count
            a, b = np.broadcast_arrays(x, np.asarray(b, '<u2'))
            if a.shape != y.shape:
                raise ValueError(op)
            words = (op << 48) | (a.astype('u8') << 32) | (b.astype('u8') << 16) | y
            np.savetxt(fp, words.ravel(), fmt='%013x')
            count += y.size

        rom = []
        for i, op in enumerate(('rsqrt', 'rsqrt_eps1e6', 'D_inverse', 'square')):
            for w in (64, 512):
                name = f'{op}_c{w}'
                y = data[name+'__'+('inverse' if i == 2 else name)]
                if w == 64 and i < 3:
                    rom.append(y.ravel())
                emit(i, data[name+'__x'], 0, y)
        np.savetxt(out/'norm-rom.hex', np.concatenate(rom), fmt='%04x')
        for k in data:
            if not k.endswith('__x') or not k.startswith('D_'):
                continue
            prefix = k[:-1]
            x = data[k]
            kind = k.split('_')[1]

            def get(label):
                return data[prefix + label]

            if kind in ('rsqrt', 'square'):
                emit(0 if kind == 'rsqrt' else 3, x, 0, get(kind))
            if not prefix.endswith('_staged__'):
                continue
            if kind == 'softmax':
                emit(9, x, get('reduce_max'), get('shifted'))
                emit(4, get('exp'), get('sum_exp'), get('softmax'))
                emit(7, get('shifted'), 0, get('exp'))
            elif kind == 'layernorm':
                emit(3, get('centered'), 0, get('squared'))
                emit(6, get('variance'), 168, get('epsilon_arg'))
                emit(0, get('epsilon_arg'), 0, get('rsqrt'))
            elif kind == 'rmsnorm':
                emit(3, x, 0, get('square'))
                emit(6, get('mean_square'), 17, get('epsilon_added'))
                emit(0, get('epsilon_added'), 0, get('scale'))
                emit(8 if x.shape[-1] <= 5 else 5, x, get('scale'), get('rmsnorm'))
    if count != 1956024:
        raise ValueError(f'unexpected Batch D vector count: {count}')
    return count


if __name__ == '__main__':
    print(export(Path('build')))
