"""Locate cancellation boundaries using the 384-byte group and 1536-byte row strides."""
from hashlib import sha256
import json

import numpy as np

from silicon.gpt2_scratch import require
from silicon.layernorm_design import vectors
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


CROSSING = '362527279baf9d9f37c92978ffcec541c48f976d7eaca78f5b69e08b96dbc1bb'
CROSSING_OUTPUT = '971976dc7c8440166cf8f1ba793b9f537e87c4c872916174bbfc332a72a9ac9b'

PROBES = {
    'crossing': (crossing, CROSSING, CROSSING_OUTPUT),
    'stride': (design, PLAN, OUTPUT),
    'folded': (followup, FOLLOW, FOLLOW_OUTPUT),
    'rotated': (rotated, ROTATED, ROTATED_OUTPUT),
    'translated': (translated, TRANSLATED, TRANSLATED_OUTPUT),
}


def fingerprint(data):
    return sha256(b''.join(v.tobytes() for v in data.values())).hexdigest()


def analyze(data, pair):
    require(pair.shape == (2, 1, 1, 32, 768) and pair.dtype == '<f2' and
            pair[0].tobytes() == pair[1].tobytes() and np.isfinite(pair).all(), 'dual-fill')
    x = data['x'].reshape(32, 768)
    y = pair[0].reshape(32, 768)
    blank = y[x == 0].reshape(32, 765)
    require(np.all(blank == blank[:, :1]) and np.all(y[x == 64] > 19) and
            np.all(y[x == -64] < -19), 'invalid sparse response')
    signs = -np.sign(blank[:, 0]).astype(int)
    scores = dict(zip(data['names'].tolist(), (data['predictions'] == signs).sum(1).tolist()))
    return dict(signs=signs.tolist(), blank_bits=blank[:, 0].view('<u2').tolist(), scores=scores)


if __name__ == '__main__':
    data = design()
    print(json.dumps(dict(plan=fingerprint(data), octet=data['predictions'][3].tolist())))
