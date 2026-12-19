"""Score interleaved octet accumulators on five sparse M1 LayerNorm archives."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from silicon.gpt2_scratch import require
from silicon.layernorm_capture import verify
from silicon.layernorm_centers import UNIT, output
from silicon.layernorm_irregular import invert
from silicon.whisper_accum import rounded
from silicon.whisper_center import half


ARCHIVES = ('irregular', 'multiple', 'multiple_bias', 'distinct', 'precision')
BITS = (*range(20, 28), 'fp32')


def archives():
    inputs, outputs = [], []
    for name in ARCHIVES:
        with np.load(Path(__file__).with_name(f'm1_layernorm_{name}.npz')) as data:
            verify(data, sparse=name)
            inputs.append(data['x'].reshape(32, 768))
            outputs.append(data['outputs'][0].reshape(32, 768))
    return np.vstack(inputs).astype('d'), np.vstack(outputs).view('<u2')


def add(a, b, bits):
    if bits == 'fp32':
        return (a.astype('<f4')+b.astype('<f4')).astype('d')
    return rounded(a+b, bits)


def serial(seq, bits):
    acc = seq[..., 0]
    for k in range(1, seq.shape[-1]):
        acc = add(acc, seq[..., k], bits)
    return acc


def tree(seq, bits, halves):
    while seq.shape[-1] > 1:
        if seq.shape[-1] % 2:
            seq = np.concatenate((seq, np.zeros_like(seq[..., :1])), axis=-1)
        a, b = np.split(seq, 2, axis=-1) if halves else (seq[..., ::2], seq[..., 1::2])
        seq = add(a, b, bits)
    return seq[..., 0]


def candidates(terms):
    for lanes in range(2, 13):
        pad = (-24) % lanes
        seq = np.pad(terms, ((0, 0), (0, pad))).reshape(len(terms), -1, lanes).swapaxes(1, 2)
        for direction in ((1,) if seq.shape[-1] == 2 else (1, -1)):
            for bits in BITS:
                partial = serial(seq[..., ::direction], bits)
                prefix = (lanes, direction, bits)
                yield prefix+('wide', 'sum', 0, 1), partial.sum(1)
                # Rotate lane priority, preserving the assignment j -> j % lanes.
                for step in ((1,) if lanes == 2 else (1, -1)):
                    order = (np.arange(lanes)[:, None]+step*np.arange(lanes)) % lanes
                    values = partial.T[order].transpose(0, 2, 1)
                    for precision in dict.fromkeys((bits, 24, 'fp32')):
                        modes = {'serial': serial(values, precision)}
                        if lanes >= 4:
                            modes['adjacent'] = tree(values, precision, False)
                            modes['halves'] = tree(values, precision, True)
                        for mode, totals in modes.items():
                            for start, total in enumerate(totals):
                                yield prefix+(precision, mode, start, step), total


def error_table(x, y, centers):
    """Count bit errors for each row and possible predicted center, including multiplicity."""
    gain = half(1/np.sqrt(x.var(1, keepdims=True)+1e-5))
    table = np.empty((len(x), len(centers)), dtype=int)
    for i, row in enumerate(x):
        pairs, counts = np.unique(np.stack([row, y[i]], axis=1), axis=0, return_counts=True)
        values = output(half(pairs[:, :1]-centers), gain[i], True).view('<u2')
        table[i] = counts @ (values != pairs[:, 1:])
    return table


def witnesses(hits):
    """Find the shortest rejection certificate using only irregular rows."""
    masks = [int.from_bytes(np.packbits(col).tobytes(), 'little') for col in hits.T]
    for size in range(1, 7):
        for subset in combinations(range(len(masks)), size):
            alive = masks[subset[0]]
            for i in subset[1:]:
                alive &= masks[i]
            if not alive:
                return list(subset)
    return None


def evaluate():
    x, y = archives()
    require(np.all(np.count_nonzero(x.reshape(-1, 4, 24, 8), axis=(1, 3)) <= 1), 'octet collision')
    terms = x.reshape(-1, 4, 24, 8).sum((1, 3))
    targets = invert(x[:32], y[:32], True)['centers']
    require(all(len(s) == 1 for s in targets), 'ambiguous irregular row')
    configs, totals = zip(*candidates(terms))
    centers = half(np.array(totals)/768)
    levels, index = np.unique(centers.ravel(), return_inverse=True)
    table = error_table(x, y, levels)
    errors = table[np.arange(len(x)), index.reshape(centers.shape)]
    hits = errors == 0
    require(np.array_equal(hits[:, :32], centers[:, :32] == np.ravel(targets)*UNIT), 'center disagreement')
    rows = hits.reshape(len(configs), len(ARCHIVES), 32).sum(2)
    words = errors.sum(1)
    total = rows.sum(1)

    def best(scores, eligible=None):
        if eligible is None:
            eligible = np.ones(len(scores), dtype=bool)
        leaders = np.flatnonzero(eligible & (scores == np.max(scores[eligible])))
        i = leaders[words[leaders].argmin()]
        gain = half(1/np.sqrt(x.var(1, keepdims=True)+1e-5))
        predicted = output(half(x-centers[i, :, None]), gain, True).view('<u2')
        wrong = predicted != y
        require(np.array_equal(wrong.sum(1), errors[i]), 'word count disagreement')
        return dict(config=configs[i], ties=len(leaders), matches=int(total[i]),
                    by_archive=dict(zip(ARCHIVES, rows[i].tolist())), errors=int(words[i]),
                    blank=int(wrong[x == 0].sum()), large=int(wrong[abs(x) == 64].sum()),
                    irregular_misses=np.flatnonzero(~hits[i, :32]).tolist())

    prior = total-rows[:, 0] == 128
    return dict(tested=len(configs), distinct=len(np.unique(centers, axis=0)),
                best_rows=best(total), best_words=best(-words), best_irregular=best(rows[:, 0]),
                best_prior=best(total, prior), exact=int((total == len(x)).sum()),
                prior_exact=int(prior.sum()), witnesses=witnesses(hits[:, :32]),
                prior_witnesses=witnesses(hits[prior, :32]),
                common_misses=np.flatnonzero(~hits.any(0)).tolist())


if __name__ == '__main__':
    print(json.dumps(evaluate()))
