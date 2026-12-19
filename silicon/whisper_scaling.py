"""Test where the width-768 reciprocal enters Whisper small reductions."""
import json
from pathlib import Path

import numpy as np

from silicon.whisper_accum import ROWS, rounded
from silicon.whisper_center import CALIBRATION, fit_rows, half, residual
from silicon.whisper_mean import partials
from silicon.whisper_scratch import require, verify


ADDITIONAL = [536, 545, 633, 758, 881, 951, 1021, 1045, 1176, 1183, 1331]
FACTORS = {
    'descriptor': float(np.array(0x3aaaaaab, '<u4').view('<f4')),
    'lower': float(np.array(0x1555, '<u2').view('<f2')),
    'upper': float(np.array(0x1556, '<u2').view('<f2')),
}


def product(x, factor, precision):
    v = x*factor
    if precision == 'half':
        return half(v)
    if precision == 'float':
        return v.astype('<f4').astype('d')
    require(precision == 'wide', 'unknown product precision')
    return v


def before_merge(x, stride, factor, precision):
    """Cross each path through the tree once, preserving FP16 add rounding."""
    yield 'input', partials(product(x, factor, precision), stride)
    a, b, c, d, e, f, g, h = x.reshape(len(x), -1, 8, stride).transpose(2, 0, 1, 3)
    ab, de, pair = half(a+b), half(d+e), half(g+h)
    last = product(pair, factor, precision)
    first = half(product(ab, factor, precision)+product(c, factor, precision))
    second = half(product(de, factor, precision)+product(f, factor, precision))
    yield 'pairs', half(half(first+second)+last).reshape(len(x), 96)
    left, right = half(ab+c), half(de+f)
    first = half(product(left, factor, precision)+product(right, factor, precision))
    yield 'triples', half(first+last).reshape(len(x), 96)
    yield 'six_and_two', half(product(half(left+right), factor, precision)+last).reshape(len(x), 96)


def accumulate(p, bits, prefix, factor, precision):
    """Scale the unscaled prefix once and each remaining addend once."""
    require(1 <= prefix <= 4, 'invalid prefix')
    lanes = p.reshape(len(p), 24, 4).transpose(2, 0, 1)
    acc = lanes[0]
    for lane in lanes[1:prefix]:
        acc = rounded(acc+lane, bits)
    acc = product(acc, factor, precision)
    for lane in lanes[prefix:]:
        acc = rounded(acc+product(lane, factor, precision), bits)
    return half(acc.sum(1))


def predictions(x):
    for stride in (1, 2, 4, 8, 16, 32):
        p = partials(x, stride)
        for name, factor in FACTORS.items():
            for precision in ('half', 'float', 'wide'):
                for stage, values in before_merge(x, stride, factor, precision):
                    yield (stride, name, precision, stage, 'wide'), half(values.sum(1))
                    for bits in (11, 12, 24):
                        yield (stride, name, precision, stage, bits), accumulate(values, bits, 4, 1., 'wide')
                yield (stride, name, precision, 'partial', 'wide'), half(product(p, factor, precision).sum(1))
                for bits in (11, 12, 24):
                    for prefix in range(1, 5):
                        yield (stride, name, precision, f'prefix{prefix}', bits), accumulate(
                            p, bits, prefix, factor, precision)


def evaluate(data):
    require(verify(data)['output_words'] == 1152000, 'small archive required')
    x = residual(data)
    block = data['scratch'].reshape(6, 96, 1500, 8)[1]
    calibration = block.transpose(1, 0, 2).reshape(1500, 768)[:, :CALIBRATION]
    expected = fit_rows(x, calibration)[0][:, 0].astype('<f2').view('<u2')
    screen_rows = ROWS+ADDITIONAL
    screen = dict(predictions(x[screen_rows]))
    large = (x.min(1) <= -256) & (x.max(1) >= 256)
    hits = np.zeros(len(x), dtype=int)
    results = []
    for config, values in predictions(x):
        require(np.array_equal(screen[config], values[screen_rows]), 'inconsistent screen')
        bits = values.astype('<f2').view('<u2')
        matches = bits == expected
        hits += matches
        results.append(dict(config=config, original=int(matches[ROWS].sum()),
                            additional=int(matches[ADDITIONAL].sum()),
                            cancellation=int(matches[large].sum()), matches=int(matches.sum())))

    def best(key):
        return max(results, key=lambda r: (key(r), r['matches']))

    rare = ROWS[int(hits[ROWS].argmin())]
    return dict(configurations=len(results), rows=len(x),
                best={key: best(lambda r: r[key]) for key in
                      ('original', 'additional', 'matches', 'cancellation')},
                combined=best(lambda r: r['original']+r['additional']),
                missed_by_all=np.flatnonzero(hits == 0).tolist(),
                screen_hits={i: int(hits[i]) for i in screen_rows},
                rare_row=rare,
                rare_results=[r for r in results if
                              screen[r['config']][screen_rows.index(rare)] == expected[rare].view('<f2')],
                by_stage={stage: max(r['matches'] for r in results if r['config'][3] == stage)
                          for stage in sorted({r['config'][3] for r in results})},
                controlled=[r for r in results if r['config'][:3] == (1, 'descriptor', 'half')
                            and r['config'][-1] == 12])


if __name__ == '__main__':
    with np.load(Path(__file__).with_name('m1_whisper_small_scratch.npz')) as archive:
        print(json.dumps(evaluate(archive)))
