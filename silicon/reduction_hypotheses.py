"""Offline finite width-64 predictions. No device access or hardware receipts."""
from hashlib import sha256
from itertools import combinations
import json

import numpy as np

from oracle.m1_linear import linear_dot
from silicon.reduction import predict_row, vectors
from silicon.sum32 import predict as sum32


def predictions(x):
    if x.shape != (64,) or x.dtype != '<f2' or not np.isfinite(x).all():
        raise ValueError('expected 64 finite FP16 inputs')

    def serial(a, dtype=np.float16):
        return np.add.accumulate(a, axis=-1, dtype=dtype)[..., -1]

    def word(value):
        return int(np.asarray(value, '<f2').view('<u2'))

    with np.errstate(over='ignore', invalid='ignore'):
        tree = x
        while len(tree) > 1:
            tree = tree[::2] + tree[1::2]
        blocks = x.reshape(8, 8)
        # Speculative extension: materialize two axis-2 results before adding.
        halves = sum32(x.reshape(2, 32).T)
        return {
            'paper-mac': predict_row(x.tobytes(), 'paper-mac'),
            'wide-sum': predict_row(x.tobytes(), 'wide-sum'),
            'linear': linear_dot(x.view('<u2'), [0x3c00]*64),
            'serial16': word(serial(x)),
            'serial32': word(serial(x, np.float32)),
            'pairwise16': word(tree[0]),
            'groups8': word(serial(serial(blocks))),
            'lanes8': word(serial(serial(blocks.T))),
            'two-sum32': word(halves[0] + halves[1]),
        }


def samples(seed, count):
    rng = np.random.default_rng(seed)
    for i in range(count):
        row = np.zeros(64, '<f2')
        n = (3, 8, 16, 32)[i % 4]
        values = rng.choice([1, -1, .5, -.5, 3, -3, 2**-14, -2**-14], n)
        large = rng.choice([2048, 4096, 8192, 16384, 32768])
        values[:2] = [large, -large]
        row[rng.choice(64, n, replace=False)] = values
        yield f'seed{seed}-{i}', row


def discovery():
    for name, values in vectors():
        if len(values) <= 64:
            yield name, np.pad(np.array(values, '<f2'), (0, 64-len(values)))
    yield from samples(64, 128)


def record(name, row):
    raw = row.tobytes()
    return dict(name=name, input_hex=raw.hex(), sha256=sha256(raw).hexdigest(),
                words={k: f'{v:04x}' for k, v in predictions(row).items()})


def separated(item):
    words = item['words']
    return {(a, b) for a, b in combinations(words, 2) if words[a] != words[b]}


def select(pool):
    """Greedy pair coverage, breaking ties in generator order."""
    coverage = [separated(item) for item in pool]
    remaining = set(combinations(pool[0]['words'], 2))
    chosen = []
    while remaining:
        i = max(range(len(pool)), key=lambda j: len(remaining & coverage[j]))
        if not remaining & coverage[i]:
            break
        chosen.append(pool[i])
        remaining -= coverage[i]
    return chosen, sorted(remaining)


def report():
    held = list(samples(1025, 32))
    pool = [record(name, row) for name, row in discovery()]
    chosen, unresolved = select(pool)
    validation = [record(name, row) for name, row in held]
    if {r['sha256'] for r in validation} & {r['sha256'] for r in pool}:
        raise ValueError('validation overlaps discovery')
    # Directed follow-up after inspecting holdout coverage; never count it as blind.
    extra = np.zeros(64, '<f2')
    extra[[1, 32, 63]] = [8192, 2**-12, -8192]
    return dict(source='simulation', width=64, candidates=len(pool), selected=chosen,
                unresolved=unresolved, validation=validation,
                validation_unresolved=select(validation)[1],
                supplemental=record('fp32-cancellation', extra))


if __name__ == '__main__':
    print(json.dumps(report(), indent=2))
