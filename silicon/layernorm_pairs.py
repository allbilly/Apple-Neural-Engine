"""Move two sub-half-ULP residuals across local octet boundaries."""
from itertools import product
import json
from pathlib import Path

import numpy as np

from silicon.gpt2_scratch import require
from silicon.layernorm_design import vectors
from silicon.whisper_accum import rounded
from silicon.whisper_center import half, scale


def design():
    x, gain, bias = vectors()
    rows = x.reshape(32, 768)
    rows.fill(0)
    octets = np.array([[0, 22, j, j+1, 23] for j in range(3, 19)])
    octets = np.vstack((octets, 23-octets))
    channels = (8*octets+[199, 384, 576, 576, 576]).astype('<u2')
    rows[np.arange(32)[:, None], channels] = [64, -64, 48*2.**-24, 48*2.**-24, 320*2.**-24]
    values = rows.astype('d')
    terms = values.reshape(32, 4, 24, 8).sum((1, 3))
    require(np.all(terms.sum(1) == 416*2.**-24), 'unexpected sum')
    totals = {'wide': terms.sum(1)}
    for width in (1, 2, 3, 4, 6, 8):
        for offset in range(width):
            seq = np.pad(terms, ((0, 0), (offset, -offset % width))).reshape(32, -1, width).sum(2)
            for label, order in [('forward', 1), ('reverse', -1)]:
                acc = np.zeros(32)
                for block in seq[:, ::order].T:
                    acc = rounded(acc+block, 24)
                totals[f'{label}_{width}_{offset}'] = acc
    centers = half(np.stack(list(totals.values()))/768)
    g = half(1/np.sqrt(values.var(1, keepdims=True)+1e-5))
    predicted = scale(half(values-centers[:, :, None]), g).view('<f2')+np.float16(0)
    return dict(x=x, gain=gain, bias=bias, channels=channels, names=np.array(list(totals)),
                centers=centers.astype('<f2'), predictions=predicted.view('<u2'))


def regions():
    """Move +64 while holding a 48-unit probe and 352-unit threshold offset."""
    x, gain, bias = vectors()
    rows = x.reshape(32, 768)
    rows.fill(0)
    cases = [(3, 21, 12), (10, 2, 22), (13, 21, 3), (20, 2, 11)]
    octets = np.array([(p, n, j, b) for p, n, b in cases for j in (0, 6, 7, 8, 15, 16, 17, 23)])
    channels = (8*octets+[199, 384, 576, 576]).astype('<u2')
    rows[np.arange(32)[:, None], channels] = [64, -64, 48*2.**-24, 352*2.**-24]
    values = rows.astype('d')
    terms = values.reshape(32, 4, 24, 8).sum((1, 3))
    require(np.all(terms.sum(1) == 400*2.**-24), 'unexpected sum')
    p, n, j, _ = octets.T
    totals = {'wide': terms.sum(1)}
    for width in (4, 6, 8, 12):
        for label, anchor in [('positive', p), ('negative', n)]:
            totals[f'{label}_{width}'] = np.where(j//width == anchor//width, 352, 400)*2.**-24
        for label, direction in [('forward', 1), ('reverse', -1)]:
            acc = 0
            for term in terms.reshape(32, -1, width)[:, :, ::direction].transpose(2, 0, 1):
                acc = rounded(acc+term, 24)
            totals[f'{label}_{width}'] = acc.sum(1)
    centers = half(np.stack(list(totals.values()))/768)
    g = half(1/np.sqrt(values.var(1, keepdims=True)+1e-5))
    predicted = scale(half(values-centers[:, :, None]), g).view('<f2')+np.float16(0)
    return dict(x=x, gain=gain, bias=bias, channels=channels, names=np.array(list(totals)),
                centers=centers.astype('<f2'), predictions=predicted.view('<u2'))


def study():
    """Post-capture test of regional serial directions and rounded merges."""
    from silicon.layernorm_capture import verify
    from silicon.layernorm_interleaved import archives, ARCHIVES
    x, y = archives()
    report = {}
    for kind in ('pairs', 'regions'):
        with np.load(Path(__file__).with_name(f'm1_layernorm_{kind}.npz')) as data:
            report[kind] = verify(data, sparse=kind)
            x = np.vstack((x, data['x'].reshape(32, 768)))
            words = data['outputs'][0].reshape(32, 768).view('<u2')
            y = np.vstack((y, words))
            report[kind]['probe'] = words[np.arange(32), data['channels'][:, 2]].tolist()
    labels = (*ARCHIVES, 'pairs', 'regions')
    t = x.reshape(len(x), 4, 24, 8).sum((1, 3)).reshape(len(x), 3, 8)
    g = half(1/np.sqrt(x.var(1, keepdims=True)+1e-5))
    results = []
    for directions in product((1, -1), repeat=3):
        partials = []
        for region, direction in enumerate(directions):
            acc = np.zeros(len(x))
            for term in t[:, region, ::direction].T:
                acc = rounded(acc+term, 24)
            partials.append(acc)
        for i, j, k in [(0, 1, 2), (0, 2, 1), (1, 2, 0)]:
            total = rounded(rounded(partials[i]+partials[j], 24)+partials[k], 24)
            prediction = scale(half(x-half(total[:, None]/768)), g).view('<f2')+np.float16(0)
            errors = (prediction.view('<u2') != y).reshape(len(labels), -1).sum(1)
            results.append(dict(directions=directions, merge=(i, j, k),
                                errors=dict(zip(labels, errors.tolist()))))
    return dict(**report, exploratory=results)


if __name__ == '__main__':
    print(json.dumps(study()))
