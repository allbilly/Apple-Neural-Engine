"""Locate cancellation boundaries using the 384-byte group and 1536-byte row strides."""
from hashlib import sha256
from itertools import permutations
import json

import numpy as np

from silicon.gpt2_scratch import require
from silicon.layernorm_design import vectors
from silicon.layernorm_irregular import design as irregular
from silicon.layernorm_pairs import design as pairs, regions
from silicon.layernorm_regional import holdout
from silicon.layernorm_local import boundary
from silicon.whisper_center import half

PLAN = 'db7193b9caeb102790b40c0f8e3e518543e657af7c0c4d6515aef8380a97bd0a'
TRANSLATED = '4501ec60e39d2d2ab2aa069462556792e3cb6572a8979917da51184eb0d62f80'
TRANSLATED_OUTPUT = 'b256213065e0c023cdaaaf11cba519af7f7d44ea8cf4857459578e07d9e5319f'
ROTATED = '88ca441e0e91f1cc67b6c2db0a6c768a62b8d57a134d87db8e5d957f97beed69'
ROTATED_OUTPUT = '18800c05aa192937ab9db9cb92288a368a4ee68fc05503d538cb29b13a6aa08a'
FOLLOW = '96259ab892f0b4ccc206f4b06ac9778dd16e38d33eb53803858821991fdf00f2'
OUTPUT = 'a2ddc3d2be98a41054153f17bbbba571e6fff0461940a52f4946f0ec5b77281a'
FOLLOW_OUTPUT = 'b25a5834b28a4fb3530d9dff110776e3c0e4be1e99adb15ba37ec045d7f7508f'


def rotated():
    """Each triple gives the +64, -64 and first residual channel respectively."""
    x, gain, bias = vectors()
    rows = x.reshape(32, 768)
    rows.fill(0)
    # Rotate group 1 to lane 7, exchange signs, then exchange residual
    # group 3 with group 1 or 2 relative to the rotated case.
    cases = [(199, 384, 576), (384, 199, 576), (583, 384, 192), (199, 576, 384)]
    channels = np.array([(p, n, r+d) for p, n, r in cases for d in range(8)], '<u2')
    rows[np.arange(32)[:, None], channels] = [64, -64, 1/64]
    p, n, r = channels.astype(int).T
    tail = r % 8 >= 6
    paired = np.where((p//192 ^ r//192) == 2, p, n)
    same_half = (p//384 == r//384) | (n//384 == r//384)
    adjacent = np.where(p//384 == r//384, p, n)
    predictions = dict(fixed=tail, positive=tail != (p % 8 >= 6),
                       negative=tail != (n % 8 >= 6),
                       xor2=np.where((paired//192 ^ r//192) == 2,
                                     tail != (paired % 8 >= 6), True),
                       adjacent=np.where(same_half, tail != (adjacent % 8 >= 6), True),
                       rotated=(r-p) % 8 >= 6, wide=np.ones(32, bool))
    return dict(x=x, gain=gain, bias=bias, channels=channels, names=np.array(list(predictions)),
                predictions=np.array(list(predictions.values()), 'i1'))


def translated():
    x, gain, bias = vectors()
    rows = x.reshape(32, 768)
    rows.fill(0)
    cases = [(199, 384, 0), (7, 384, 576), (207, 392, 584), (383, 568, 760)]
    channels = np.array([(p, n, r+d) for p, n, r in cases for d in range(8)], '<u2')
    rows[np.arange(32)[:, None], channels] = [64, -64, 1/64]
    p, _, r = channels.T
    tail = r % 8 >= 6
    predictions = dict(group3=tail & (r >= 576), first=tail & (r//8 == 72),
                       original_groups=tail & (r >= 576) & (p >= 192),
                       all_groups=tail, none=np.zeros(32, bool))
    return dict(x=x, gain=gain, bias=bias, channels=channels, names=np.array(list(predictions)),
                predictions=np.array(list(predictions.values()), 'i1'))


def folded(rows):
    from silicon.layernorm_groups import eight
    groups = rows.astype('d').reshape(32, 4, 192)
    merged = groups.sum(1)
    return dict(fold_tree=eight(merged, 1).sum(1),
                fold_block=half(merged.reshape(32, 24, 8).sum(2)).sum(1),
                tree_first=half(eight(groups, 1).sum(1)).sum(1),
                separate=eight(groups, 1).sum((1, 2)))


def followup():
    x, gain, bias = vectors()
    rows = x.reshape(32, 768)
    rows.fill(0)
    channels = []
    for neg in (0, 1, 3, 7):
        for d in range(8):
            channels.append((192, 384+neg, 576+d))
    for i, indices in enumerate(channels):
        rows[i, list(indices)] = [64, -64, 1/64]
    totals = folded(rows)
    return dict(x=x, gain=gain, bias=bias, channels=np.array(channels, '<u2'),
                names=np.array(list(totals)), predictions=np.sign(list(totals.values())).astype('i1'))


def design():
    x, gain, bias = vectors()
    rows = x.reshape(32, 768)
    rows.fill(0)
    anchor = 384//2
    offsets = [-1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 23, 24, 31,
               32, 47, 48, 63, 64, 95, 96, 127, 128, 191, 192, 384]
    channels = [(anchor, 767, anchor+d) for d in offsets]
    channels += [(192, 193, 576), (192, 193, 194), (192, 767, 766), (192, 767, 384)]
    for i, indices in enumerate(channels):
        rows[i, list(indices)] = [64, -64, 1/64 if i != 31 else -1/64]
    values = rows.astype('d')
    totals = {'wide': values.sum(1)}
    for layout, groups in [('contiguous', values.reshape(32, 4, 192)),
                           ('interleaved', values.reshape(32, 192, 4).transpose(0, 2, 1))]:
        for width in (2, 4, 8, 16, 24, 32, 48, 64, 96, 192):
            totals[f'{layout}_{width}'] = half(groups.reshape(32, -1, width).sum(2)).sum(1)
    return dict(x=x, gain=gain, bias=bias, channels=np.array(channels, '<u2'),
                names=np.array(list(totals)), predictions=np.sign(list(totals.values())).astype('i1'))


def crossing():
    """Translate one operand by one octet from translated rows 16–23."""
    x, gain, bias = vectors()
    rows = x.reshape(32, 768)
    rows.fill(0)
    cases = [(215, 392, 584), (207, 400, 584), (207, 392, 592), (207, 392, 576)]
    channels = np.array([(p, n, r+d) for p, n, r in cases for d in range(8)], '<u2')
    rows[np.arange(32)[:, None], channels] = [64, -64, 1/64]
    p, n, r = (channels % 192 // 8).T
    tail = channels[:, 2] % 8 >= 6
    isolated = (r != p) & (r != n)
    predictions = dict(lane=tail, isolated=isolated, isolated_or_tail=isolated | tail,
                       positive_or_tail=(r != p) | tail, negative_or_tail=(r != n) | tail,
                       later_or_tail=((r > p) & (r > n)) | tail,
                       earlier_or_tail=((r < p) & (r < n)) | tail,
                       lost=np.zeros(32, bool), wide=np.ones(32, bool))
    return dict(x=x, gain=gain, bias=bias, channels=channels, names=np.array(list(predictions)),
                predictions=np.array(list(predictions.values()), 'i1'))


TRIPLES = [(0, 1, 2), (1, 2, 3), (3, 4, 8), (7, 8, 16), (0, 12, 23)]


def distinct():
    """Permute octet indices only. Columns are +64, -64 and residual."""
    x, gain, bias = vectors()
    rows = x.reshape(32, 768)
    rows.fill(0)
    indices = [p for triple in TRIPLES for p in permutations(triple)]
    indices.extend([(21, 22, 23), (17, 22, 23)])
    channels = (np.array(indices)*8 + [199, 384, 576]).astype('<u2')
    rows[np.arange(32)[:, None], channels] = [64, -64, 1/64]
    terms = np.zeros((32, 24))
    terms[np.arange(32)[:, None], indices] = [64, -64, 1/64]
    predictions = {'wide': terms.sum(1)}
    for name, seq in [('forward', terms), ('reverse', terms[:, ::-1])]:
        acc = np.zeros(32)
        for term in seq.T:
            acc = half(acc+term)
        predictions[name] = acc
    for name, seq in [('adjacent', terms), ('butterfly', terms)]:
        while seq.shape[1] > 1:
            if seq.shape[1] % 2:
                seq = np.pad(seq, ((0, 0), (0, 1)))
            if name == 'adjacent':
                seq = half(seq[:, ::2]+seq[:, 1::2])
            else:
                a, b = np.split(seq, 2, axis=1)
                seq = half(a+b)
        predictions[name] = seq[:, 0]
    for lanes in (2, 3, 4, 6, 8, 12):
        acc = np.zeros((32, lanes))
        for chunk in np.split(terms, 24//lanes, axis=1):
            acc = half(acc+chunk)
        predictions[f'lanes{lanes}'] = acc.sum(1)
    return dict(x=x, gain=gain, bias=bias, channels=channels, names=np.array(list(predictions)),
                predictions=np.sign(list(predictions.values())).astype('i1'))


CROSSING = '362527279baf9d9f37c92978ffcec541c48f976d7eaca78f5b69e08b96dbc1bb'
CROSSING_OUTPUT = '971976dc7c8440166cf8f1ba793b9f537e87c4c872916174bbfc332a72a9ac9b'

def precision():
    """Compare cancellation first vs last, in both directions, with identical magnitudes."""
    from silicon.whisper_accum import rounded
    x, gain, bias = vectors()
    rows = x.reshape(32, 768)
    rows.fill(0)
    indices = np.repeat([(0, 1, 2), (1, 2, 0), (2, 1, 0), (1, 0, 2)], 8, axis=0)
    channels = (indices*8 + [199, 384, 576]).astype('<u2')
    operands = np.tile([64., -64., 0.], (32, 1))
    operands[:, 2] = np.tile(np.exp2(np.arange(-6, -14, -1)), 4)
    rows[np.arange(32)[:, None], channels] = operands
    terms = np.zeros((32, 3))
    terms[np.arange(32)[:, None], indices] = operands
    predictions = {'wide': terms.sum(1)}
    for bits in range(12, 21):
        for name, seq in [('forward', terms), ('reverse', terms[:, ::-1])]:
            predictions[f'{name}_{bits}'] = rounded(rounded(seq[:, 0]+seq[:, 1], bits)+seq[:, 2], bits)
    return dict(x=x, gain=gain, bias=bias, channels=channels, names=np.array(list(predictions)),
                predictions=np.sign(list(predictions.values())).astype('i1'))


def multi_outputs(x, affine=False):
    """Predict all FP16 words from the input, without output calibration."""
    from silicon.whisper_accum import rounded
    from silicon.whisper_center import scale
    rows = x.reshape(32, 768).astype('d')
    gain = half(1/np.sqrt(rows.var(1, keepdims=True)+1e-5))
    terms = rows.reshape(32, 4, 24, 8).sum((1, 3))
    totals = {'wide': terms.sum(1)}
    for bits in range(20, 29 if affine else 26):
        for direction, seq in [('forward', terms), ('reverse', terms[:, ::-1])]:
            acc = np.zeros(32)
            for term in seq.T:
                acc = rounded(acc+term, bits)
            totals[f'{direction}_{bits}'] = acc
    for direction, seq in [('forward', terms), ('reverse', terms[:, ::-1])]:
        totals[f'{direction}_fp32'] = np.add.accumulate(seq, axis=1, dtype='<f4')[:, -1].astype('d')
    for name, total in totals.items():
        center = half(total[:, None]/768)
        words = scale(half(rows-center), gain)
        if affine:
            words = (words.view('<f2') + np.float16(0)).view('<u2')
        yield name, words


def multiple(affine=False):
    x, gain, bias = vectors()
    rows = x.reshape(32, 768)
    rows.fill(0)
    channels = []
    cases = [(0, 23), (23, 0), (0, 1), (22, 23)]
    residuals = np.exp2(np.arange(-13, -21, -1))
    if affine:
        cases = [(0, 22), (22, 0), (1, 23), (23, 1)]
        residuals = np.array([1, 2, 3, 4, 5, 6, 7, 9])*2.**-20
    for p, n in cases:
        small = [576+8*j for j in range(24) if j not in (p, n)]
        for residual in residuals:
            row = rows[len(channels)]
            channels.append([199+8*p, 384+8*n, *small])
            row[channels[-1][:2]] = [64, -64]
            row[small] = residual
    predictions = dict(multi_outputs(x, affine))
    return dict(x=x, gain=gain, bias=bias, channels=np.array(channels, '<u2'),
                names=np.array(list(predictions)), predictions=np.array(list(predictions.values()), '<u2'))


DISTINCT = '91d2b92eaa6f270ce9bb395322d459c461e739a1ea437780c1e2539112fd1c26'
DISTINCT_OUTPUT = '8cd051166a0563d6a619a4fb5e3b8621b55952d2e0ff4bc1396611b48453bd89'
PRECISION = '4d25b9526125f7c35e2528f85f2aa156e165b430fbf4b5f2810f14529b9e784f'
PRECISION_OUTPUT = 'ee9c574fa7572b6148ea0e3fa5a82e900150fb8a39878820c7d1878d6dc33860'

MULTIPLE = '131dfaac384e8082b5e2b12a62a180de50e980586fe29a2d9d7dac7a4b8b1b9d'
MULTIPLE_OUTPUT = '75a396311ab6d5ba7e49f0394193c67f0a03f719a49d72cc3b915df2ecbb38c7'

AFFINE = '8057502324e35e5a8e7beeff8e00b07c871ce93bb39356e8c696089815b05e7e'
AFFINE_OUTPUT = 'aaf01f8b9f0d82e6ef59c77136e3044ca470afd175c7996427b2ff7c70c93f6c'

IRREGULAR = '8e59eadb7870c868e5c42cfff5f3e19ab79939aee6e676eecf25f317e40d2e47'
IRREGULAR_OUTPUT = 'e8641e5373515919734895200d6b12115a3e658faa9ca44f789377b94a786d05'

PAIRS = 'd89c162f560b4fa2746e6c2410ce1b7f1de2386c49a2bae1af4c26c386abdca6'
PAIRS_OUTPUT = '221da2c606c277bc57cf76c38b76fd6733c653c64bb9a3ab908da889a2249331'

REGIONS = '9058ddd1550bd19d3270d77232af32c2a08e47959d930a743c2734d373656c7e'
REGIONS_OUTPUT = '0824481bbe2d53da8e925116a5812cd724ae0cae7293314df4939bd3cd911f3b'

REGIONAL = 'cd17240314859186328545829d523e7b1d5cf02149173dcfff2ebd9b8f463e35'
REGIONAL_OUTPUT = 'd655f9b8984098104615fe04546b7f4d1a211143802271b0d33f8cf6eee381f8'

BOUNDARY = '22129c83f59d84c0f1b9c087b6d583b780db3f758cbd0bf4667b4f37a6cb5cfe'
BOUNDARY_OUTPUT = 'add84929cb0aee67f790b59e65e1e0c2e9a899bb44cdcf8a1861bf76764be2c3'

PROBES = {
    'boundary': (boundary, BOUNDARY, BOUNDARY_OUTPUT),
    'regional': (holdout, REGIONAL, REGIONAL_OUTPUT),
    'regions': (regions, REGIONS, REGIONS_OUTPUT),
    'pairs': (pairs, PAIRS, PAIRS_OUTPUT),
    'irregular': (irregular, IRREGULAR, IRREGULAR_OUTPUT),
    'multiple_bias': (lambda: multiple(True), AFFINE, AFFINE_OUTPUT),
    'multiple': (multiple, MULTIPLE, MULTIPLE_OUTPUT),
    'precision': (precision, PRECISION, PRECISION_OUTPUT),
    'distinct': (distinct, DISTINCT, DISTINCT_OUTPUT),
    'crossing': (crossing, CROSSING, CROSSING_OUTPUT),
    'stride': (design, PLAN, OUTPUT),
    'folded': (followup, FOLLOW, FOLLOW_OUTPUT),
    'rotated': (rotated, ROTATED, ROTATED_OUTPUT),
    'translated': (translated, TRANSLATED, TRANSLATED_OUTPUT),
}


def fingerprint(data):
    return sha256(b''.join(v.tobytes() for v in data.values())).hexdigest()


def reconstruction(x, y):
    """Post-capture magnitude comparison using an input-derived gain."""
    from silicon.whisper_accum import rounded
    from silicon.whisper_center import scale
    rows = x.astype('d')
    gain = half(1/np.sqrt(rows.var(1, keepdims=True)+1e-5))
    terms = rows.reshape(32, 4, 24, 8).sum((1, 3))
    require(np.all(np.count_nonzero(terms, axis=1) == 3), 'expected three occupied octets')
    ordered = terms[terms != 0].reshape(32, 3)

    def errors(total):
        center = half(total[:, None]/768)
        mismatch = scale(half(rows-center), gain) != y.view('<u2')
        return dict(words=int(mismatch.sum()), rows=np.flatnonzero(mismatch.any(1)).tolist())

    result = {'wide': errors(terms.sum(1))}
    for bits in range(12, 21):
        for name, (a, b, c) in [('forward', ordered.T), ('reverse', ordered.T[::-1])]:
            result[f'{name}_{bits}'] = errors(rounded(rounded(a+b, bits)+c, bits))
    return result


def analyze(data, pair):
    require(pair.shape == (2, 1, 1, 32, 768) and pair.dtype == '<f2' and
            pair[0].tobytes() == pair[1].tobytes() and np.isfinite(pair).all(), 'dual-fill')
    x = data['x'].reshape(32, 768)
    y = pair[0].reshape(32, 768)
    blank = y[x == 0].reshape(32, 768-data['channels'].shape[1])
    require(np.all(blank == blank[:, :1]) and np.all(y[x == 64] > 19) and
            np.all(y[x == -64] < -19), 'invalid sparse response')
    signs = -np.sign(blank[:, 0]).astype(int)
    if data['predictions'].ndim == 3:
        mismatch = data['predictions'] != y.view('<u2')
        numeric = data['predictions'].view('<f2') != y
        return dict(blank_bits=blank[:, 0].view('<u2').tolist(),
                    mismatches={str(name): dict(words=int(mask.sum()),
                                                numeric=int(diff.sum()),
                                                blank=int(mask[x == 0].sum()),
                                                residual=int(mask[(x != 0) & (abs(x) < 64)].sum()),
                                                rows=np.flatnonzero(mask.any(1)).tolist())
                                for name, mask, diff in zip(data['names'], mismatch, numeric, strict=True)})
    scores = dict(zip(data['names'].tolist(), (data['predictions'] == signs).sum(1).tolist()))
    result = dict(signs=signs.tolist(), blank_bits=blank[:, 0].view('<u2').tolist(), scores=scores)
    if fingerprint(data) in (DISTINCT, PRECISION):
        result['mismatches'] = reconstruction(x, y)
    return result


if __name__ == '__main__':
    data = design()
    print(json.dumps(dict(plan=fingerprint(data), octet=data['predictions'][3].tolist())))
