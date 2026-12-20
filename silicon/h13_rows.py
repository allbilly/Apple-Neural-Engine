"""Export archived row inputs and references for chained Verilator replay."""
from pathlib import Path
import numpy as np

from silicon.h13_reduction import ROOT
from silicon.h13_tree import designs, gain_rows


def rows(fp, mode, x, y, a=0, b=0, extra=0, scalar=0):
    width = x.shape[-1]
    def words(v):
        return np.broadcast_to(np.asarray(v).view('<u2') if isinstance(v, np.ndarray)
                               else np.uint16(v), x.shape).reshape(-1, width)
    columns = np.stack([words(v) for v in (x, a, b, y, extra)], axis=-1)
    refs = np.broadcast_to(np.asarray(scalar, '<u2'), x.shape[:-1]+(1,)).ravel()
    for row, ref in zip(columns, refs):
        print(mode, width, f'{ref:04x}', file=fp)
        np.savetxt(fp, row, fmt='%04x')


def batch_d(fp):
    with np.load(ROOT / 'm1_norm_batch_d.npz') as z:
        for key in z:
            if not key.startswith('D_') or not key.endswith('__x'):
                continue
            kind = key.split('_')[1]
            x = z[key]
            def get(stage):
                return z[key[:-1]+stage]
            if kind in ('mean', 'max'):
                rows(fp, int(kind == 'max'), x, 0, scalar=get('reduce_'+kind))
            elif kind in ('layernorm', 'rmsnorm', 'softmax'):
                i = ('layernorm', 'rmsnorm', 'softmax').index(kind)
                if '_whole__' in key:
                    rows(fp, 5+i, x, get(kind))
                else:
                    scalar = get(('variance', 'mean_square', 'sum_exp')[i])
                    rows(fp, 2+i, x, get('centered' if i == 0 else kind),
                         extra=get('reduce_max') if i == 2 else 0, scalar=scalar)


def historical(fp):
    with np.load(ROOT / 'm1_whisper_products.npz') as z:
        rows(fp, 11, z['lhs'][None], z['outputs'][0][None], b=z['rhs'][None])
    for path in sorted(ROOT.glob('m1_layernorm_*.npz')):
        with np.load(path) as z:
            y = z['outputs']
            np.testing.assert_array_equal(y[0], y[1])
            if 'grad' in z:
                # Orthogonal gradient probes: both correction terms vanish.
                x, grad = z['x'].astype('d'), z['grad'].astype('d')
                if np.any(grad.sum(-1)) or np.any((grad*x).sum(-1)) or not np.all(z['gain'] == 1):
                    raise ValueError(path)
                rows(fp, 9, z['x'], y[0], grad.astype('<f2'))
            else:
                rows(fp, 8, z['x'], y[0], z['gain'], z['bias'])
    with np.load(ROOT / 'm1_gpt2_epilogues.npz') as z:
        k = 'layernorm_32_768_forward'
        rows(fp, 8, z[k+'_x0'], z[k][0], z[k+'_x1'], z[k+'_x2'])
    for suffix in ('', '_base', '_small'):
        with np.load(ROOT / f'm1_whisper{suffix}_scratch.npz') as z:
            width = z['output'].size//1500
            n = width*1500
            def block(i):
                v = z['scratch'][i*n:(i+1)*n]
                return v.reshape(-1, 1500, 8).transpose(1, 0, 2).reshape(1500, width)
            offset, gain = z['affine'].reshape(2, width)
            if suffix == '_small':
                rows(fp, 10, block(4), block(1), block(5))
            rows(fp, 11, block(int(suffix == '_small')), z['output'].reshape(1500, width),
                 offset, gain)


def probes(fp):
    def emit(mode, x, y):
        for row, expected in zip(x, y, strict=True):
            idx = np.flatnonzero(row)
            print(mode, len(idx), f'{expected:04x}', file=fp)
            print(' '.join(f'{i} {row[i]:04x}' for i in idx), file=fp)
    with np.load(ROOT / 'm1_h13_tree.npz') as z:
        for folded, x, y in designs(z):
            emit(12+folded, x, y)
        emit(14, gain_rows(), z['gains_npz_D_rmsnorm_normal768_whole'])
        for mode, case in enumerate(('D_mean_normal768', 'D_layernorm_staged',
                                     'D_rmsnorm_normal768_whole'), 12):
            emit(mode, z['hold_freeze_x'], z['hold_npz_'+case])


if __name__ == '__main__':
    with Path('build/h13-rows.txt').open('w') as out:
        batch_d(out)
        historical(out)
        probes(out)
        print(-1, 0, 0, file=out)
