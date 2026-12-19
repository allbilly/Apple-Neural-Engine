"""Nested FP16 trees inside the proposed 16/14/2 partition."""
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from silicon.layernorm_capture import verify
from silicon.layernorm_centers import output
from silicon.layernorm_local import KINDS, inputs
from silicon.layernorm_regional import shared
from silicon.whisper_center import half


def trees(v):
    """Permute four address bits; pad the 14-input segment with two zeros."""
    padded = np.pad(v, ((0, 0), (0, 16-v.shape[1])))
    for order in permutations(range(4)):
        name = ''.join(map(str, order))
        a = padded.reshape(-1, 2, 2, 2, 2).transpose(0, *(4-i for i in order[::-1])).reshape(-1, 16)
        for level in range(5):
            if level in (0, 1, 2):
                for direction in (1, -1):
                    seq = a[:, ::direction]
                    acc = seq[:, 0]
                    for term in seq[:, 1:].T:
                        acc = half(acc+term)
                    yield (name, level, direction), acc
            if level == 4:
                yield (name, level, 0), a[:, 0]
            else:
                a = half(a[:, ::2]+a[:, 1::2])


def evaluate():
    kinds = (*KINDS, 'boundary')
    x, y = inputs(kinds)
    rows, targets = [], []
    for kind in ('nonzero', 'swaps'):
        with np.load(Path(__file__).with_name(f'm1_layernorm_{kind}.npz')) as data:
            positions = verify(data, swaps=kind == 'swaps')['measured']
            dense = data['x'].reshape(32, 768)
            rows.append(dense)
            targets.extend(dense[np.arange(32), positions])
    v = np.vstack([x, *rows]).reshape(-1, 4, 24, 8).transpose(0, 2, 1, 3).reshape(-1, 32)
    values, index = np.unique(v, axis=0, return_inverse=True)
    index = index.reshape(-1, 24)
    left = list(trees(values[:, :16]))
    labels, right = zip(*trees(values[:, 16:30]))
    right = np.stack(right)
    tail = half(values[:, 30]+values[:, 31])
    gain = half(1/np.sqrt(x.var(1, keepdims=True)+1e-5))
    cache, records = {}, []
    possible = np.zeros((2, 32), bool)
    occupied = np.unique(index[:len(x)])
    for label, a in left:
        sums = half(half(a+right)+tail)
        dense = shared(sums[:, index[len(x):]]).reshape(len(right), 2, 32)
        matches = dense == np.reshape(targets, (2, 32))
        possible |= matches.any(0)
        scores = matches.sum(2)
        # Identical local sums across the sparse rows imply identical words.
        for b, s, score in zip(labels, sums, scores):
            key = s[occupied].tobytes()
            if key not in cache:
                center = shared(s[index[:len(x)]])
                wrong = output(half(x-center[:, None]), gain, True).view('<u2') != y
                cache[key] = wrong.reshape(len(kinds), -1).sum(1).tolist()
            records.append((cache[key], score.tolist(), label, b))
    exact = [r for r in records if not any(r[0])]
    best = max(exact or records, key=lambda r: sum(r[1]))
    return dict(tested=len(records), sparse_words=y.size, sparse_exact=len(exact),
                dense_exact=sum(sum(r[1]) == 64 for r in records),
                joint_exact=sum(sum(r[1]) == 64 for r in exact),
                dense_max=max(sum(r[1]) for r in records), best=best,
                best_count=sum(r[1][0]+r[1][1] == sum(best[1]) for r in exact),
                impossible=[np.flatnonzero(~p).tolist() for p in possible],
                minimum_errors=dict(zip(kinds, map(min, zip(*(r[0] for r in records))))))


if __name__ == '__main__':
    print(json.dumps(evaluate()))
