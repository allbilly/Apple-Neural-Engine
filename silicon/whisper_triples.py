"""Compare rounding within the two levels of Whisper (3+3)+2 reductions."""
import json
from pathlib import Path

import numpy as np

from silicon.whisper_accum import ROWS, merge, rounded
from silicon.whisper_center import CALIBRATION, fit_rows, half, residual
from silicon.whisper_scratch import require, verify


RULES = ('pair11', 'pair12', 'pair13', 'pair24', 'single', 'single_even', 'pair_even')
ALIGNED = tuple(f'{mode}{guard}' for mode in ('trunc', 'floor') for guard in range(4))


def triple(a, b, c, rule):
    """All operands are binary64 representations of bounded FP16 values."""
    if rule == 'single':
        return half(a+b+c)
    if rule == 'single_even':
        return (a+b+c).astype('<f2').astype('d')
    if rule == 'pair_even':
        return ((a+b).astype('<f2').astype('d')+c).astype('<f2').astype('d')
    if rule in ALIGNED:
        peak = np.maximum(np.maximum(abs(a), abs(b)), abs(c))
        step = np.exp2(np.maximum(-24, np.frexp(peak)[1]-11-int(rule[-1])))
        shift = np.trunc if rule.startswith('trunc') else np.floor
        return half((shift(a/step)+shift(b/step)+shift(c/step))*step)
    require(rule in RULES, 'unknown triple rule')
    return half(rounded(a+b, int(rule[4:]))+c)


def predictions(x):
    for stride in (1, 2, 4, 8, 16, 32):
        lanes = x.reshape(len(x), -1, 8, stride).transpose(2, 0, 1, 3)
        a, b, c, d, e, f, g, h = lanes.reshape(8, len(x), 96)
        pair = half(g+h)
        for leaf in RULES+ALIGNED:
            left, right = triple(a, b, c, leaf), triple(d, e, f, leaf)
            for root in RULES+ALIGNED:
                p = triple(left, right, pair, root)
                for distance in (0, 8, 48):
                    yield (stride, leaf, root, f'pair{distance}' if distance else 'wide'), merge(p, distance)
                groups = p.reshape(len(x), 24, 4)
                acc = groups[:, :, 0]
                for lane in range(1, 4):
                    acc = rounded(acc+groups[:, :, lane], 12)
                yield (stride, leaf, root, 'serial12'), half(acc.sum(1)/768)


def evaluate(data):
    require(verify(data)['output_words'] == 1152000, 'small archive required')
    x = residual(data)
    block = data['scratch'].reshape(6, 96, 1500, 8)[1]
    target = block.transpose(1, 0, 2).reshape(1500, 768)
    centers = fit_rows(x, target[:, :CALIBRATION])[0][:, 0]
    large = (x.min(1) <= -256) & (x.max(1) >= 256)
    screen = dict(predictions(x[ROWS]))
    # Score every configuration, including those rejected by the screen.
    results = []
    covered = np.zeros(len(x), bool)
    controlled = {}
    for config, values in predictions(x):
        require(np.array_equal(values[ROWS], screen[config]), 'row-dependent prediction')
        matches = values == centers
        covered |= matches
        results.append(dict(config=config, screen=int(matches[ROWS].sum()),
                            matches=int(matches.sum()), cancellation=int(matches[large].sum())))
        stride, leaf, root, method = config
        if stride == 1 and method == 'serial12' and {leaf, root} <= {'pair11', 'single'}:
            controlled[f'{leaf}/{root}'] = results[-1]

    def best(rows):
        return max(rows, key=lambda r: (r['matches'], r['cancellation']))

    return dict(configurations=len(results), rows=len(x), screen_rows=ROWS,
                histogram=np.bincount([r['screen'] for r in results], minlength=8).tolist(),
                best=best(results), best_screen=max(results, key=lambda r: (r['screen'], r['matches'])),
                best_cancellation=max(results, key=lambda r: (r['cancellation'], r['matches'])),
                missed_by_all=np.flatnonzero(~covered).tolist(),
                same_rule={rule: best(r for r in results if r['config'][1:3] == (rule, rule))
                           for rule in RULES+ALIGNED},
                controlled=controlled)


if __name__ == '__main__':
    with np.load(Path(__file__).with_name('m1_whisper_small_scratch.npz')) as archive:
        print(json.dumps(evaluate(archive)))
