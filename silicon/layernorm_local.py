"""Test local reductions while keeping the measured sparse regional order fixed."""
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from silicon.layernorm_capture import verify
from silicon.layernorm_centers import output
from silicon.layernorm_regional import shared
from silicon.whisper_center import half


KINDS = ('stride', 'folded', 'rotated', 'translated', 'crossing')


def boundary():
    """Move a small operand relative to two cancelling anchors in one local octet."""
    from silicon.layernorm_design import vectors
    cases = [(3, 22, range(12, 20)), (18, 4, range(24, 32)),
             (0, 15, range(1, 9)), (16, 29, range(17, 25))]
    slots = np.array([(p, n, r) for p, n, sweep in cases for r in sweep])
    channels = (192*(slots//8)+8*11+slots%8).astype('<u2')
    x, gain, bias = vectors()
    rows = x.reshape(32, 768)
    rows.fill(0)
    rows[np.arange(32)[:, None], channels] = [64, -64, 1/64]
    # +64 + 1/32 rounds up; -64 + 1/32 is exactly representable.
    rows[np.arange(8), channels[:8, 2]] = 1/32
    v = rows.astype('d').reshape(-1, 4, 24, 8).transpose(0, 2, 1, 3).reshape(-1, 32)
    models = {'wide': v.sum(1)}
    for i, j in [(16, 30), (15, 30), (17, 30), (16, 29), (16, 31)]:
        a, b, c = (half(t.sum(1)) for t in np.split(v, [i, j], axis=1))
        models[f'split_{i}_{j}'] = half(half(a+b)+c)
    for size in (2, 4, 8):
        models[f'block_{size}'] = half(v.reshape(len(v), -1, size).sum(2)).sum(1)
    centers = np.stack([shared(s.reshape(32, 24)) for s in models.values()])
    g = half(1/np.sqrt(rows.astype('d').var(1, keepdims=True)+1e-5))
    predictions = output(half(rows.astype('d')-centers[:, :, None]), g, True).view('<u2')
    return dict(x=x, gain=gain, bias=bias, channels=channels, names=np.array(list(models)),
                centers=centers.astype('<f2'), predictions=predictions)


def inputs(kinds=KINDS):
    xs, ys = [], []
    for kind in kinds:
        path = Path(__file__).with_name(f'm1_layernorm_{"sparse" if kind == "stride" else kind}.npz')
        with np.load(path) as data:
            verify(data, sparse=kind)
            xs.append(data['x'].reshape(32, 768))
            ys.append(data['outputs'][0].reshape(32, 768))
    return np.vstack(xs).astype('d'), np.vstack(ys).view('<u2')


def local(values):
    # Address bits 0..2 select the lane; bits 3..4 select the 192-channel group.
    for order in permutations(range(5)):
        seq = values.reshape(-1, 2, 2, 2, 2, 2).transpose(0, *(5-i for i in order[::-1])).reshape(-1, 32)
        label = ''.join(map(str, order))
        yield 'four', label, half(seq.reshape(-1, 8, 4).sum(2)).sum(1)
        for _ in range(5):
            seq = half(seq[:, ::2]+seq[:, 1::2])
        yield 'balanced', label, seq[:, 0]
    # Inferred from the group-3 lane 6/7 split. Test each possible
    # unbalanced final split using FP16 additions in index order.
    for split in range(1, 32):
        def serial(seq):
            acc = seq[:, 0]
            for v in seq[:, 1:].T:
                acc = half(acc+v)
            return acc
        yield 'split', split, half(serial(values[:, :split])+serial(values[:, split:]))
    for i in range(1, 31):
        for j in range(i+1, 32):
            a, b, c = (half(t.sum(1)) for t in np.split(values, [i, j], axis=1))
            yield 'three', (i, j-i, 32-j), half(half(a+b)+c)


def dense():
    results = {}
    for kind in ('nonzero', 'swaps'):
        with np.load(Path(__file__).with_name(f'm1_layernorm_{kind}.npz')) as data:
            x = data['x'].reshape(32, 768).astype('d')
            positions = verify(data, swaps=kind == 'swaps')['measured']
            v = x.reshape(-1, 4, 24, 8).transpose(0, 2, 1, 3).reshape(-1, 32)
            a, b, c = (half(t.sum(1)) for t in np.split(v, [16, 30], axis=1))
            centers = shared(half(half(a+b)+c).reshape(32, 24))
            results[kind] = int((centers == x[np.arange(32), positions]).sum())
    return results


def evaluate():
    x, y = inputs()
    octets = x.reshape(-1, 4, 24, 8).transpose(0, 2, 1, 3).reshape(-1, 32)
    values, index = np.unique(octets, axis=0, return_inverse=True)
    gain = half(1/np.sqrt(x.var(1, keepdims=True)+1e-5))
    results = {}
    cache = {}
    for family, label, sums in local(values):
        c = shared(sums[index].reshape(-1, 24))
        key = c.tobytes()
        if key not in cache:
            wrong = output(half(x-c[:, None]), gain, True).view('<u2') != y
            cache[key] = int(wrong.any(1).sum()), int(wrong.sum())
        results.setdefault(family, []).append((*cache[key], label))
    return {family: dict(tested=len(records), best=min(records),
                         exact=[label for rows, _, label in records if not rows])
            for family, records in results.items()}


if __name__ == '__main__':
    print(json.dumps(dict(sparse=evaluate(), dense=dense())))
