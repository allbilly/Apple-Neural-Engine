"""Locate cancellation boundaries using the 384-byte group and 1536-byte row strides."""
from hashlib import sha256
import json

import numpy as np

from silicon.gpt2_scratch import require
from silicon.layernorm_design import vectors
from silicon.whisper_center import half

PLAN = 'db7193b9caeb102790b40c0f8e3e518543e657af7c0c4d6515aef8380a97bd0a'
FOLLOW = '96259ab892f0b4ccc206f4b06ac9778dd16e38d33eb53803858821991fdf00f2'
OUTPUT = 'a2ddc3d2be98a41054153f17bbbba571e6fff0461940a52f4946f0ec5b77281a'
FOLLOW_OUTPUT = 'b25a5834b28a4fb3530d9dff110776e3c0e4be1e99adb15ba37ec045d7f7508f'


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
