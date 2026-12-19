"""Offline width-768 mean hypotheses. Only scoring sees inferred row centers."""
import json
from pathlib import Path

import numpy as np

from silicon.sum32 import predict
from silicon.whisper_center import CALIBRATION, fit_rows, half, residual
from silicon.whisper_scratch import require, verify


def partials(x, stride):
    """Apply the measured eight-input tree to adjacent or interleaved channels."""
    a, b, c, d, e, f, g, h = x.reshape(len(x), -1, 8, stride).transpose(2, 0, 1, 3)
    first = half(half(a+b)+c)
    second = half(half(d+e)+f)
    return half(half(first+second)+half(g+h)).reshape(len(x), 96)


def totals(x):
    require(x.ndim == 2 and x.shape[1] == 768 and x.dtype == np.float64 and
            np.isfinite(x).all() and np.max(abs(x)) < 1024, 'expected bounded residual rows')
    yield 'wide', x.sum(1)
    for width in (8, 16, 32):
        lanes = x.reshape(len(x), -1, width).transpose(2, 0, 1)
        acc = lanes[0]
        for lane in lanes[1:]:
            acc = half(acc+lane)
        yield f'serial{width}', acc.sum(1)
    # Reuse the measured axis-2 model on 24 contiguous chunks per row.
    chunks = x.reshape(-1, 32).T.astype('<f2')
    yield 'axis2_chunks', predict(chunks).astype('d').reshape(len(x), 24).sum(1)
    p = partials(x, 1)
    yield 'tree8', p.sum(1)
    for stride in (2, 4, 8, 16, 32, 96):
        yield f'tree8_stride{stride}', partials(x, stride).sum(1)
    for stride in (1, 2, 4, 8, 16, 48):
        pairs = p.reshape(len(x), -1, 2, stride)
        yield f'tree8_pair{stride}', half(pairs[:, :, 0]+pairs[:, :, 1]).sum((1, 2))


def predictions(x):
    # 0x3aaaaaab at 0x880c, tasks 9993–10008. Test separate rounding
    # points; the two adjacent half reciprocals are sensitivity controls.
    factor = np.array(0x3aaaaaab, '<u4').view('<f4')
    for name, total in totals(x):
        variants = {
            'divide': total/768,
            'descriptor_f32': (total.astype('<f4')*factor).astype('d'),
            'half_total': half(total)*float(factor),
            'lower_half': total*float(np.array(0x1555, '<u2').view('<f2')),
            'upper_half': total*float(np.array(0x1556, '<u2').view('<f2')),
        }
        for method, values in variants.items():
            yield f'{name}/{method}', half(values).astype('<f2').view('<u2')


def score(data):
    require(verify(data)['output_words'] == 1152000, 'small capture required')
    x = residual(data)
    candidates = dict(predictions(x))
    target = data['scratch'].reshape(6, 96, 1500, 8)[1].transpose(1, 0, 2).reshape(1500, 768)
    centers, _ = fit_rows(x, target[:, :CALIBRATION])
    expected = centers[:, 0].astype('<f2').view('<u2')
    large = (x.min(1) <= -256) & (x.max(1) >= 256)
    scores = {}
    for name, bits in candidates.items():
        delta = bits.astype(int)-expected
        scores[name] = dict(matches=int((delta == 0).sum()),
                            cancellation_matches=int((delta[large] == 0).sum()),
                            max_word_distance=int(abs(delta).max()))
    missed = np.all(np.stack(list(candidates.values())) != expected, axis=0)
    return dict(rows=len(x), cancellation_rows=int(large.sum()),
                missed_by_all=np.flatnonzero(missed).tolist(),
                cancellation_missed_by_all=int(missed[large].sum()),
                scale_disagreements=sum(int((bits != candidates[name.replace('/divide', '/descriptor_f32')]).sum())
                                        for name, bits in candidates.items() if name.endswith('/divide')),
                scores=scores)


if __name__ == '__main__':
    with np.load(Path(__file__).with_name('m1_whisper_small_scratch.npz')) as archive:
        print(json.dumps(score(archive), indent=2))
