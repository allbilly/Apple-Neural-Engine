"""Reconstruct the input designs of the T8103 tree and gain measurements."""
from itertools import combinations
from hashlib import sha256
import numpy as np

from silicon.h13_reduction import ROOT, reduce
from silicon.h13_stages import fused_norm


def gain_rows():
    # A unit witness makes the first output equal to the fused scale.
    # Express 4*(768*variance - 1) in base four; each digit adds up to
    # three power-of-two inputs, in separate reduction tiles.
    target = np.arange(0x3c00, 0x4400, dtype='<u2').view('<f2').astype('d')
    x = np.zeros((2048, 768), '<f2')
    x[:, 0] = 1
    n = (3072*target-4).astype(int)
    for i in range(7):
        for j in range(3):
            x[:, 32*(1+i*3+j)] = np.where(n % 4 > j, 2.**(i-1), 0)
        n //= 4
    np.testing.assert_array_equal(np.mean(x.astype('d')**2, axis=1), target)
    return x.view('<u2')


def designs(data):
    for folded, case in enumerate(('D_mean_normal768', 'D_layernorm_staged')):
        x = np.zeros((765, 768), '<f2')
        x[:, 0], x[:, -1] = 4096, -4096
        x[np.arange(765), np.arange(1, 766)] = 1
        yield folded, x.view('<u2'), data['probe1_npz_'+case]
        positions = np.arange(32)
        if folded:
            positions = positions//8*192 + positions%8
        triples = np.array(list(combinations(positions, 3)))
        x = np.zeros((len(triples), 3, 768), '<f2')
        for i in range(3):
            x[np.arange(len(triples))[:, None], i, triples] = np.roll([1, 4096, -4096], i)
        yield folded, x.reshape(-1, 768).view('<u2'), data['probe2_npz_'+case]
        yield folded, data['probe3_freeze_D_mean_normal768_x'].view('<u2'), data['probe3_npz_'+case]


def verify():
    with np.load(ROOT / 'm1_h13_tree.npz') as data:
        for folded, x, y in designs(data):
            p = reduce(x, 'mean', folded=folded)
            if folded:
                # Measured centered value at the zero witness, channel 766.
                p[p != 0] ^= 0x8000
            np.testing.assert_array_equal(p, y)
        rom = data['gains_npz_D_rmsnorm_normal768_whole']
        np.testing.assert_array_equal(fused_norm(gain_rows(), rom, False)[:, 0], rom)
        x = data['hold_freeze_x']
        # Pin the arrays independently of the ZIP compressor version.
        frozen = b''.join(data['hold_freeze_'+k].tobytes() for k in ('x', 'mean', 'ln', 'rms'))
        if sha256(frozen).hexdigest() != '1ff82d11a19520bb9c1cb6a5be34a899bf6b57e99616ce72392e1cb876d1be62':
            raise ValueError('changed holdout predictions')
        for label, case, pred in (
            ('mean', 'D_mean_normal768', reduce(x, 'mean')),
            ('ln', 'D_layernorm_staged', reduce(x, 'mean', folded=True)),
            ('rms', 'D_rmsnorm_normal768_whole', fused_norm(x, rom, False)[:, 0]),
        ):
            if label == 'ln':
                pred[pred != 0] ^= 0x8000
            np.testing.assert_array_equal(pred, data['hold_freeze_'+label])
            np.testing.assert_array_equal(pred, data['hold_npz_'+case])
