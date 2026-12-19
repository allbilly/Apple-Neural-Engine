"""Choose signed residuals that separate the grouped octet hypotheses."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from silicon.gpt2_scratch import require
from silicon.whisper_accum import rounded
from silicon.whisper_center import half, scale


def configs():
    from silicon.layernorm_centers import study
    fits = study()['grouped']['fits']
    return np.array([[f[k] for k in ('width', 'offset', 'bits', 'direction')]
                     for f in fits], dtype='i1')


def pool():
    rng = np.random.default_rng(994)
    terms = rng.integers(1, 513, (8192, 24))*rng.choice([-1, 1], (8192, 24))*2.**-24
    p, n = rng.random(terms.shape).argsort(1)[:, :2].T
    terms[np.arange(len(p)), p] = 64
    terms[np.arange(len(n)), n] = -64
    return terms


def centers(terms, models):
    result = []
    for config in models:
        width, offset, bits, direction = map(int, config)
        padded = np.pad(terms, ((0, 0), (offset, (-24-offset) % width)))
        blocks = padded.reshape(len(terms), -1, width).sum(2)
        acc = np.zeros(len(terms))
        for block in blocks[:, ::direction].T:
            acc = rounded(acc+block, bits)
        result.append(half(acc/768))
    return np.stack(result)


def select():
    c = centers(pool(), configs())
    a, b = np.triu_indices(len(c), 1)
    different = c[a] != c[b]
    counts = np.zeros(len(a), int)
    chosen = []
    for _ in range(32):
        score = (different * (1 << np.maximum(0, 10-counts))[:, None]).sum(0)
        score[chosen] = -1
        i = int(score.argmax())
        chosen.append(i)
        counts += different[:, i]
    return chosen, counts.min()


INDICES = [1045, 1575, 2344, 4574, 8012, 1655, 6634, 6518, 1997, 3377, 566, 3978,
           3157, 6173, 5519, 7896, 2046, 4952, 1245, 156, 8042, 8157, 4755, 3950,
           4497, 6838, 7702, 4919, 646, 771, 1503, 7926]


def design():
    from silicon.layernorm_design import vectors
    x, gain, bias = vectors()
    rows = x.reshape(32, 768)
    rows.fill(0)
    terms = pool()[INDICES]
    channels = (8*np.arange(24)+np.where(terms == 64, 199, np.where(terms == -64, 384, 576))).astype('<u2')
    rows[np.arange(32)[:, None], channels] = terms
    require(np.array_equal(rows.astype('d').reshape(32, 4, 24, 8).sum((1, 3)), terms), 'octet layout')
    models = configs()
    c = centers(terms, models)
    g = half(1/np.sqrt(rows.astype('d').var(1, keepdims=True)+1e-5))
    y = scale(half(rows.astype('d')-c[:, :, None]), g).view('<f2') + np.float16(0)
    predictions = y.view('<u2')
    require(len(np.unique(predictions.reshape(len(c), -1), axis=0)) == len(c) == 48, 'prediction collision')
    names = np.array(['_'.join(map(str, m)) for m in models])
    return dict(x=x, gain=gain, bias=bias, channels=channels, names=names,
                models=models, centers=c.astype('<f2'), predictions=predictions)


def invert(rows, target, extended):
    """A matching blank is necessary for any exact row; then compare every word."""
    from silicon.layernorm_centers import output, UNIT
    gain = half(1/np.sqrt(rows.var(1, keepdims=True)+1e-5))
    require(np.all(gain == gain[0]) and np.all(rows[:, 0] == 0), 'blank geometry')
    bits = np.arange(65536, dtype='<u2')
    finite = bits[(bits & 0x7fff) < 0x7c00].view('<f2').astype('d')
    response = output(-finite, gain[0], extended).view('<u2')
    sets, minima = [], []
    for x, y in zip(rows, target, strict=True):
        candidates = np.unique(finite[response == y[0]])
        predicted = output(half(x-candidates[:, None]), gain[0], extended).view('<u2')
        errors = (predicted != y).sum(1)
        # Excluded centers miss at least all 744 blanks.
        require(errors.min() < 744, 'blank filter insufficient')
        minima.append(int(errors.min()))
        sets.append((candidates[errors == 0]/UNIT).astype(int).tolist())
    return dict(centers=sets, minimum_errors=sum(minima), exact_rows=sum(map(bool, sets)))


def evaluate(data):
    from silicon.layernorm_capture import verify
    result = verify(data, sparse='irregular')
    p = data['predictions']
    y = data['outputs'][0].reshape(32, 768).view('<u2')
    x = data['x'].reshape(32, 768).astype('d')
    miss = (p != y).any(2)
    proof = next(s for size in range(1, 4) for s in combinations(range(32), size)
                 if miss[:, s].any(1).all())
    separation = min(int(np.any(p[i] != p[j], axis=1).sum()) for i, j in combinations(range(len(p)), 2))
    return dict(**result, separation=separation, rejection_rows=proof,
                best_rows=int((~miss).sum(1).max()), extended=invert(x, y, True), direct=invert(x, y, False))


if __name__ == '__main__':
    with np.load(Path(__file__).with_name('m1_layernorm_irregular.npz')) as archive:
        print(json.dumps(evaluate(archive)))
