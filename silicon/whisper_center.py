"""Reconstruct Whisper small row parameters offline; separate fitting from prediction."""
import json
from pathlib import Path

import numpy as np

from silicon.whisper_scratch import require, verify


CALIBRATION = 64


def half(x):
    # Exact sums/products of FP16 operands fit in binary64. Break ties outward.
    return np.nextafter(x, 2*x).astype('<f2').astype('d')


def scale(centered, gain, extended=True):
    p = centered*gain
    if extended:
        step = np.exp2(np.frexp(p)[1]-11)
        p = np.copysign(np.floor(abs(p)/step+.5)*step, p)
    return half(p).astype('<f2').view('<u2')


def neighbors(x, radius):
    bits = x.astype('<f2').view('<u2').astype(int) + np.arange(-radius, radius+1)
    require(np.all((bits > 0) & (bits < 0x7c00)), 'expected positive finite neighborhood')
    return bits.astype('<u2').view('<f2').astype('d')


def fit_rows(x, calibration):
    """Use only the first 64 measured channels; return unique local FP16 solutions."""
    require(calibration.shape == (len(x), CALIBRATION) and calibration.dtype == '<u2',
            'expected 64 calibration words per row')
    centers = neighbors(x.mean(1, keepdims=True), 16)
    gains = neighbors(1/x.std(1, keepdims=True), 3)
    # Fit with direct rounding. The extended product is tested separately.
    centered = half(x[:, :CALIBRATION, None]-centers[:, None, :])
    matches = np.stack([np.all(scale(centered, g[:, None, None], False) ==
                               calibration[:, :, None], axis=1) for g in gains.T], axis=1)
    require(np.all(matches.sum((1, 2)) == 1), 'missing or ambiguous row parameters')
    rows, gi, ci = np.nonzero(matches)
    return centers[rows, ci, None], gains[rows, gi, None]


def residual(data):
    """Unpack the two archived operands without consulting block 1."""
    blocks = data['scratch'].reshape(6, 96, 1500, 8)
    def operand(i):
        return blocks[i].transpose(1, 0, 2).reshape(1500, 768).view('<f2').astype('d')
    return half(operand(4)+operand(5))


def reconstruct(data):
    require(verify(data)['output_words'] == 1152000, 'expected small archive')
    blocks = data['scratch'].reshape(6, 96, 1500, 8)

    x = residual(data)
    target = blocks[1].transpose(1, 0, 2).reshape(1500, 768)
    # Independent baseline: exact row moments of the rounded residual,
    # FP16 center and reciprocal standard deviation, descriptor epsilon.
    epsilon = float(np.array(0x00a8, '<u2').view('<f2'))
    mean = half(x.mean(1, keepdims=True))
    gain = half(1/np.sqrt(x.var(1, keepdims=True)+epsilon))
    baseline = scale(half(x-mean), gain)
    mu, g = fit_rows(x, target[:, :CALIBRATION])
    centered = half(x-mu)
    direct = scale(centered, g, False)
    extended = scale(centered, g)
    report = dict(words=target.size, calibration_words=len(x)*CALIBRATION,
                  validation_words=target[:, CALIBRATION:].size,
                  baseline_mismatches=int((baseline != target).sum()),
                  baseline_center_matches=int((mean == mu).sum()),
                  baseline_gain_matches=int((gain == g).sum()),
                  direct_mismatches=np.argwhere(direct != target).tolist(),
                  extended_mismatches=int((extended != target).sum()),
                  validation_mismatches=int((extended[:, CALIBRATION:] !=
                                             target[:, CALIBRATION:]).sum()),
                  unrounded_center_mismatches=int((scale(x-mu, g) != target).sum()))
    return report, mu, g, direct, extended


if __name__ == '__main__':
    with np.load(Path(__file__).with_name('m1_whisper_small_scratch.npz')) as archive:
        print(json.dumps(reconstruct(archive)[0], indent=2))
