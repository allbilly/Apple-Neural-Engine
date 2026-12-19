"""Invert the two multiple-residual LayerNorm captures at fixed input-derived gain."""
import json
from pathlib import Path

import numpy as np

from silicon.gpt2_scratch import require
from silicon.layernorm_capture import verify
from silicon.whisper_accum import rounded
from silicon.whisper_center import half, scale


UNIT = 2.**-24


def output(v, gain, extended):
    # Both archives use identity gain and +0 bias after normalization.
    return scale(v, gain, extended).view('<f2') + np.float16(0)


def evaluate(data, kind):
    verify(data, sparse=kind)
    x = data['x'].reshape(32, 768).astype('d')
    y = data['outputs'][0].reshape(32, 768)
    gain = half(1/np.sqrt(x.var(1, keepdims=True)+1e-5))
    require(np.all(gain == gain[0]), 'variable gain')
    g = gain[0, 0]
    blank = y[x == 0].reshape(32, 744)
    small = (x != 0) & (abs(x) < 64)
    residual = x[small].reshape(32, 22)
    target = y[small].reshape(32, 22)
    require(all(np.all(a == a[:, :1]) for a in (blank, residual, target)), 'nonuniform class')
    terms = x.reshape(32, 4, 24, 8).sum((1, 3))
    acc = np.zeros(32)
    for term in terms.T:
        acc = rounded(acc+term, 24)
    proposed = half(acc/768)
    wide = half(terms.sum(1)/768)
    encodings = np.arange(65536, dtype='<u2')
    finite = encodings[(encodings & 0x7fff) < 0x7c00].view('<f2').astype('d')
    # For the accepted centers, ±64 survive subtraction unchanged. Multiplication
    # by 64 is an exact exponent shift in the observed output range.
    require(np.all(y[x == 64].astype('d') == 64*g) and
            np.all(y[x == -64].astype('d') == -64*g), 'inconsistent gain')
    result = {}
    for extended in (True, False):
        response = output(-finite, g, extended)
        sets = []
        for i in range(32):
            candidates = np.unique(finite[response == blank[i, 0]])
            delta = residual[i, 0]-candidates
            require(np.array_equal(delta, half(delta)), 'inexact residual subtraction')
            centers = candidates[output(delta, g, extended) == target[i, 0]]
            require(len(centers) > 0, 'no joint center')
            require(np.all(half(np.array([-64., 64.])-centers[:, None]) == [-64., 64.]),
                    'large inputs changed')
            require(np.all(output(half(x[i]-centers[:, None]), g, extended).view('<u2') ==
                           y[i].view('<u2')), 'full row mismatch')
            sets.append((centers/UNIT).astype(int).tolist())
        def rejected(v):
            return [i for i, c in enumerate(v/UNIT) if c not in sets[i]]

        result['extended' if extended else 'direct'] = dict(
            sets=sets, unique=sum(len(s) == 1 for s in sets),
            forward_rejected=rejected(proposed), wide_rejected=rejected(wide))

    variants = {}
    for name, center in [('fp16', proposed), ('unrounded', acc/768)]:
        d = x-center[:, None]
        for sub, values in [('away', half(d)), ('even', d.astype('<f2').astype('d')), ('wide', d)]:
            for extended in (True, False):
                wrong = output(values, g, extended).view('<u2') != y.view('<u2')
                variants[f'{name}_{sub}_{"extended" if extended else "direct"}'] = int(wrong.sum())
    return dict(gain=g, forward=(proposed/UNIT).astype(int).tolist(),
                wide=(wide/UNIT).astype(int).tolist(), variants=variants, **result)


def grouped(reports, captures):
    """Check exact block sums followed by a rounded serial merge, without wrapping."""
    x = np.vstack([z['x'].reshape(32, 768) for z in captures]).astype('d')
    y = np.vstack([z['outputs'][0].reshape(32, 768) for z in captures]).view('<u2')
    gain = half(1/np.sqrt(x.var(1, keepdims=True)+1e-5))
    terms = x.reshape(len(x), 4, 24, 8).sum((1, 3))
    sets = [s for r in reports.values() for s in r['extended']['sets']]
    tested, fits = 0, []
    for width in range(1, 13):
        for offset in range(width):
            groups = np.pad(terms, ((0, 0), (offset, (-24-offset) % width)))
            blocks = groups.reshape(len(x), -1, width).sum(2)
            for bits in range(20, 28):
                for direction in (1, -1):
                    tested += 1
                    acc = np.zeros(len(x))
                    for block in blocks[:, ::direction].T:
                        acc = rounded(acc+block, bits)
                    c = half(acc/768)
                    if any(v not in s for v, s in zip(c/UNIT, sets)):
                        continue
                    predicted = output(half(x-c[:, None]), gain, True).view('<u2')
                    errors = (predicted != y).reshape(len(captures), -1).sum(1)
                    require(not errors[:2].any(), 'center fit failed')
                    fits.append(dict(width=width, offset=offset, bits=bits, direction=direction,
                                     distinct=int(errors[2]), precision=int(errors[3])))
    return dict(tested=tested, fits=fits, exact=sum(not (f['distinct'] or f['precision']) for f in fits))


def study():
    reports = {}
    captures = []
    for kind in ('multiple', 'multiple_bias', 'distinct', 'precision'):
        with np.load(Path(__file__).with_name(f'm1_layernorm_{kind}.npz')) as data:
            if kind.startswith('multiple'):
                reports[kind] = evaluate(data, kind)
            else:
                verify(data, sparse=kind)
            captures.append(dict(x=data['x'], outputs=data['outputs']))
    reports['grouped'] = grouped(reports, captures)
    return reports


if __name__ == '__main__':
    print(json.dumps(study()))
