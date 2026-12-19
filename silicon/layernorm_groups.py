"""Offline four-by-192 reductions against the pinned GPT-2 LayerNorm capture."""
import json
from pathlib import Path

import numpy as np

from silicon.layernorm_capture import verify
from silicon.layernorm_design import COUNT
from silicon.whisper_accum import rounded
from silicon.whisper_center import half
from silicon.whisper_scaling import FACTORS


def reachability(centers):
    """Exhaust finite FP16 total magnitudes; all tested operations are sign symmetric."""
    totals = np.arange(0x7c00, dtype='<u2').view('<f2').astype('d')
    results = {}
    for name, factor in FACTORS.items():
        values = half((totals.astype('<f4')*np.float32(factor)).astype('d'))
        missed = abs(centers[~np.isin(abs(centers), values)])
        results[name] = dict(unreachable=np.unique(missed).tolist(), rows=len(missed))
    return results


def four(x):
    """Combine axis 1, preserving any trailing channel or partial axes."""
    a, b, c, d = x.swapaxes(0, 1)
    yield 'wide', x.sum(1)
    for bits, final in ((11, 11), (12, 12), (24, 24), (11, 24), (12, 24)):
        def add(u, v):
            return rounded(u+v, bits)

        suffix = f'{bits}_{final}'
        for label, w, y, z in [('01', b, c, d), ('02', c, b, d), ('03', d, b, c)]:
            yield f'{label}_{suffix}', rounded(add(a, w)+add(y, z), final)
        yield f'forward_{suffix}', rounded(add(add(a, b), c)+d, final)
        yield f'reverse_{suffix}', rounded(add(add(d, c), b)+a, final)


def eight(x, stride):
    """Reduce groups of eight inside each 192-channel block to 24 partials."""
    lanes = x.reshape(*x.shape[:-1], -1, 8, stride)
    a, b, c, d, e, f, g, h = np.moveaxis(lanes, -2, 0)
    first = half(half(a+b)+c)
    second = half(half(d+e)+f)
    return half(half(first+second)+half(g+h)).reshape(*x.shape[:-1], 24)


def finish(p):
    yield 'wide', p.sum(-1)
    for lanes in (1, 3, 6, 12):
        seq = p.reshape(*p.shape[:-1], -1, lanes)
        for bits in (11, 12, 24):
            acc = seq[..., 0, :]
            for j in range(1, seq.shape[-2]):
                acc = rounded(acc+seq[..., j, :], bits)
            yield f'lanes{lanes}_{bits}', acc.sum(-1)


def candidates(x, combine=four):
    """Emit totals, or means if combine applies the reciprocal at the merge."""
    for layout, groups in [('contiguous', x.reshape(-1, 4, 192)),
                           ('interleaved', x.reshape(-1, 192, 4).transpose(0, 2, 1))]:
        for stride in (1, 2, 4, 8, 24):
            p = eight(groups, stride)
            for inner, sums in finish(p):
                for outer, total in combine(sums):
                    yield (layout, 'last', stride, inner, outer), total
            for outer, merged in combine(p):
                for inner, total in finish(merged):
                    yield (layout, 'middle', stride, inner, outer), total
        for outer, merged in combine(groups):
            for stride in (1, 2, 4, 8, 24):
                for inner, total in finish(eight(merged, stride)):
                    yield (layout, 'first', stride, inner, outer), total


def evaluate(data):
    measured = np.asarray(verify(data)['measured'])
    x = data['x'].reshape(32, 768).astype('d')
    centers = x[np.arange(len(x)), measured]
    scores = []
    for config, total in candidates(x):
        predicted = half((total.astype('<f4')*np.float32(FACTORS['descriptor'])).astype('d'))
        matches = predicted == centers
        scores.append((int(matches.sum()), config, predicted))
    best_count = max(s[0] for s in scores)
    leaders = [s for s in scores if s[0] == best_count]
    def details(config, values):
        # A prediction outside the 65-channel probe is a miss, never clipped.
        positions = np.where(x[:, :COUNT] == values[:, None], np.arange(COUNT), -1).max(1)
        return dict(config=config, predictions=positions.tolist(),
                    mismatches=np.flatnonzero(positions != measured).tolist())

    return dict(configurations=len(scores), reachability=reachability(centers),
                best_widened=max(n for n, c, _ in scores if c[-1].endswith(('_11_24', '_12_24'))),
                best_by_order={f'{layout}/{order}': max(n for n, c, _ in scores
                                                       if c[:2] == (layout, order))
                               for layout in ('contiguous', 'interleaved')
                               for order in ('first', 'middle', 'last')},
                best_matches=best_count, measured=measured.tolist(),
                leaders=[details(config, values) for _, config, values in leaders])


if __name__ == '__main__':
    with np.load(Path(__file__).with_name('m1_layernorm_nonzero.npz')) as archive:
        print(json.dumps(evaluate(archive)))
