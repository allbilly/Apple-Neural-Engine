"""Screen width-768 partial accumulation rules using the archived small encoder."""
import json
from itertools import permutations
from pathlib import Path

import numpy as np

from silicon.whisper_center import CALIBRATION, fit_rows, half, residual
from silicon.whisper_mean import partials
from silicon.whisper_scratch import require, verify


ROWS = [405, 449, 675, 907, 1285, 1391, 1468]
BITS = (11, 12, 13, 14, 15, 16, 18, 20, 24)


def rounded(x, bits):
    """Round exact sums to the requested significand width, ties outward."""
    step = np.exp2(np.frexp(x)[1]-bits)
    return np.copysign(np.floor(abs(x)/step+.5)*step, x)


def serial(x):
    """Accumulate 96 partials in parallel lanes, then sum the lanes widely."""
    for stride in (1, 2, 4, 8, 16, 32):
        p = partials(x, stride)
        for lanes in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32):
            for layout in (('interleaved', 'contiguous') if lanes > 1 else ('contiguous',)):
                if layout == 'interleaved':
                    seq = p.reshape(len(x), -1, lanes)
                else:
                    seq = p.reshape(len(x), lanes, -1).swapaxes(1, 2)
                for direction in (1, -1):
                    ordered = seq[:, ::direction].transpose(1, 0, 2)
                    acc = ordered[0, :, :, None]
                    for value in ordered[1:]:
                        acc = rounded(acc+value[:, :, None], BITS)
                    means = half(acc.sum(1)/768)
                    for bits, values in zip(BITS, means.T):
                        yield (stride, lanes, layout, direction, bits), values


def lane_orders():
    # Eliminate exchanges of the two triples and reversals of each pair.
    return np.array([p for p in permutations(range(8))
                     if p[0] < p[1] and p[3] < p[4] and p[6] < p[7] and p[0] < p[3]])


def permuted(x, stride, order):
    lanes = x.reshape(len(x), -1, 8, stride).transpose(2, 0, 1, 3)
    a, b, c, d, e, f, g, h = lanes.reshape(8, len(x), 96)[order.T]
    return half(half(half(half(a+b)+c)+half(half(d+e)+f))+half(g+h))


def merge(p, distance):
    if distance:
        q = p.reshape(*p.shape[:-1], -1, 2, distance)
        total = half(q[..., 0, :]+q[..., 1, :]).sum((-2, -1))
    else:
        total = p.sum(-1)
    return half(total/768)


def screen(x, target):
    """Score permutations in batches on just the original counterexamples."""
    orders = lane_orders()
    for stride in (1, 2, 4, 8):
        for start in range(0, len(orders), 128):
            batch = orders[start:start+128]
            p = permuted(x, stride, batch)
            for distance in (0, 1, 2, 4, 8, 16, 48):
                hits = (merge(p, distance) == target).sum(1)
                for order, count in zip(batch.tolist(), hits.tolist()):
                    yield (stride, order, distance), count


def summarize(scores):
    histogram = np.bincount([n for _, n in scores], minlength=len(ROWS)+1)
    return dict(configurations=len(scores), screen_histogram=histogram.tolist())


def evaluate(data):
    require(verify(data)['output_words'] == 1152000, 'small archive required')
    x = residual(data)
    block = data['scratch'].reshape(6, 96, 1500, 8)[1]
    target = block.transpose(1, 0, 2).reshape(1500, 768)
    centers = fit_rows(x, target[:, :CALIBRATION])[0][:, 0]
    large = (x.min(1) <= -256) & (x.max(1) >= 256)

    def result(config, values):
        matches = values == centers
        return dict(config=config, screen=int(matches[ROWS].sum()), matches=int(matches.sum()),
                    cancellation=int(matches[large].sum()))

    scores = [result(k, v) for k, v in serial(x)]
    report = summarize([(r['config'], r['screen']) for r in scores])
    report['best_full'] = max(scores, key=lambda r: r['matches'])
    report['best_cancellation'] = max(scores, key=lambda r: r['cancellation'])
    report['best_screen'] = max(scores, key=lambda r: (r['screen'], r['matches']))
    report['best_by_bits'] = {b: max(r['matches'] for r in scores if r['config'][-1] == b)
                              for b in BITS}
    screened = list(screen(x[ROWS], centers[ROWS]))
    permutations_report = summarize(screened)
    best = max(n for _, n in screened)
    finalists = []
    for config, n in screened:
        if n == best:
            stride, order, distance = config
            p = permuted(x, stride, np.array([order]))[0]
            finalists.append(result(config, merge(p, distance)))
    permutations_report['rescored'] = len(finalists)
    permutations_report['best_rescored'] = max(finalists, key=lambda r: r['matches'])
    return dict(rows=len(x), screen_rows=ROWS, serial=report, permutations=permutations_report)


if __name__ == '__main__':
    with np.load(Path(__file__).with_name('m1_whisper_small_scratch.npz')) as archive:
        print(json.dumps(evaluate(archive)))
