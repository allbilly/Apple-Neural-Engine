"""Test binary octet assignments with exact blank and large-output constraints."""
import json
from itertools import combinations

import numpy as np

from silicon.gpt2_scratch import require
from silicon.layernorm_centers import output, UNIT
from silicon.layernorm_interleaved import archives, error_table
from silicon.whisper_center import half


def assignments():
    j = np.arange(24)
    seen = set()
    for shift in range(24):
        for mask in range(1, 32):
            lane = np.array([((int(i)+shift) % 24 & mask).bit_count() % 2 for i in j])
            lane ^= lane[0]
            if lane.tobytes() not in seen:
                seen.add(lane.tobytes())
                yield ('xor', mask, shift), lane
    for width in range(2, 13):
        for shift in range(width):
            lane = (j+shift)//width % 2
            if lane.tobytes() not in seen:
                seen.add(lane.tobytes())
                yield ('block', width, shift), lane


def quantize(x, bits, rule):
    """Inputs are signed integers in units of 2^-24, exactly representable in float64."""
    step = np.exp2(np.maximum(0, np.frexp(x)[1]-bits))
    q = x/step
    if rule == 'even':
        return np.rint(q)*step
    if rule == 'truncate':
        return np.trunc(q)*step
    if rule == 'up':
        return np.floor(q+.5)*step
    if rule == 'down':
        return np.ceil(q-.5)*step
    if rule == 'toward':
        return np.copysign(np.ceil(abs(q)-.5)*step, q)
    require(rule == 'away', 'unknown rule')
    return np.copysign(np.floor(abs(q)+.5)*step, q)


def neighbors(eligible):
    base = dict(assignments())
    seen = {v.tobytes() for v in base.values()}
    for name in sorted(eligible):
        for count in (1, 2):
            for indices in combinations(range(24), count):
                lane = base[name].copy()
                lane[list(indices)] ^= 1
                lane ^= lane[0]
                if lane.any() and lane.tobytes() not in seen:
                    seen.add(lane.tobytes())
                    yield (name, indices), lane


def accumulate(terms, lanes, bits, rule, order):
    a = b = np.zeros((len(lanes), len(terms)))
    for j in range(24)[::order]:
        lane = lanes[:, j, None]
        updated = quantize(np.where(lane, b, a)+terms[:, j], bits, rule)
        a, b = np.where(lane, a, updated), np.where(lane, updated, b)
    return a+b


def screen(x, y):
    names, lanes = zip(*assignments())
    lanes = np.stack(lanes)
    terms = x.reshape(-1, 4, 24, 8).sum((1, 3))/UNIT
    gain = half(1/np.sqrt(x.var(1, keepdims=True)+1e-5))
    require(np.all(x[:, 0] == 0) and np.all(gain == gain[0]), 'blank geometry')
    # A single blank per row suffices here; replay all protected channels below.
    accepted = []
    counts = {}
    for bits in (24, 22, 23, 25, 26):
        for rule in ('away', 'even', 'toward', 'up', 'down', 'truncate'):
            for order in (1, -1):
                merged = accumulate(terms, lanes, bits, rule, order)
                for final in ('wide', 'same'):
                    total = merged if final == 'wide' else quantize(merged, bits, rule)
                    for rounding, c in [('away', half(total*UNIT/768)),
                                        ('even', (total*UNIT/768).astype('<f2').astype('d'))]:
                        ok = (output(-c, gain[0], True).view('<u2') == y[:, 0]).all(1)
                        counts[rule] = counts.get(rule, 0)+int(ok.sum())
                        for k in np.flatnonzero(ok):
                            accepted.append((names[k]+(bits, rule, order, final, rounding), c[k].copy()))
    # Only expand the arithmetic variants that passed the first filter.
    variants = sorted({cfg[3:] for cfg, _ in accepted})
    extra, masks = zip(*neighbors({cfg[:3] for cfg, _ in accepted}))
    masks = np.stack(masks)
    initial = len(accepted)
    for bits, rule, order in sorted({v[:3] for v in variants}):
        merged = accumulate(terms, masks, bits, rule, order)
        for variant in variants:
            if variant[:3] != (bits, rule, order):
                continue
            final, rounding = variant[3:]
            total = merged if final == 'wide' else quantize(merged, bits, rule)
            c = half(total*UNIT/768) if rounding == 'away' else (total*UNIT/768).astype('<f2').astype('d')
            ok = (output(-c, gain[0], True).view('<u2') == y[:, 0]).all(1)
            counts[rule] += int(ok.sum())
            for k in np.flatnonzero(ok):
                accepted.append((('flip', *extra[k])+variant, c[k].copy()))
    return len(names), len(extra), len(variants), initial, counts, accepted


def evaluate():
    x, y = archives()
    size, extra, variants, initial, counts, accepted = screen(x, y)
    names, centers = zip(*accepted)
    levels, ids = np.unique(np.stack(centers).ravel(), return_inverse=True)
    ids = ids.reshape(len(names), len(x))
    errors = error_table(x, y, levels)[np.arange(len(x)), ids]
    gain = half(1/np.sqrt(x.var(1, keepdims=True)+1e-5))
    protected = (x == 0) | (abs(x) == 64)
    require(np.all(half(64+levels) == 64) and np.all(half(-64+levels) == -64), 'large shift')
    require(np.all(output(x, gain, True).view('<u2')[abs(x) == 64] == y[abs(x) == 64]), 'large output')
    require(np.all((x != 0) | (y == y[:, :1])), 'nonuniform blank')
    baseline = names.index(('xor', 1, 0, 24, 'away', 1, 'wide', 'away'))

    def misses(i):
        wrong = output(half(x-centers[i][:, None]), gain, True).view('<u2') != y
        require(not wrong[protected].any() and np.array_equal(wrong.sum(1), errors[i]), 'replay')
        return wrong

    old = misses(baseline)
    totals = errors.sum(1)
    best = int(totals.argmin())
    wrong = misses(best)
    residual = (x != 0) & (abs(x) != 64)
    r, j = np.nonzero(residual)
    predicted = output(half(x[r, j]-np.stack(centers)[:, r]), gain[r, 0], True).view('<u2')
    remaining = predicted != y[r, j]
    require(np.array_equal(remaining.sum(1), totals), 'protected channel violation')
    introduced = remaining[:, ~old[residual]].sum(1)
    clean = int(np.argmin(np.where(introduced == 0, totals, y.size+1)))
    return dict(assignments=size, extra=extra, variants=variants, initial_pass=initial,
                initial_best=int(totals[:initial].min()),
                tested=size*5*6*2*2*2+extra*variants, accepted=len(names), by_rule=counts,
                distinct=len(np.unique(ids, axis=0)), protected=int(protected.sum()),
                baseline=int(old.sum()), best=int(totals[best]), ties=int((totals == totals[best]).sum()),
                config=names[best], fixed=int((old & ~wrong).sum()), introduced=int((wrong & ~old).sum()),
                best_without_regression=int(totals[clean]), clean_config=names[clean],
                misses=np.flatnonzero(wrong.any(1)).tolist(),
                best_by_rule={rule: min((int(n) for n, cfg in zip(totals, names) if cfg[4] == rule),
                                        default=None) for rule in counts},
                remaining=errors[best].reshape(5, 32).sum(1).tolist(),
                improved=int((totals < totals[baseline]).sum()), exact=int((totals == 0).sum()))


if __name__ == '__main__':
    print(json.dumps(evaluate()))
