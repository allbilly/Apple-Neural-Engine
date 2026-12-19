"""Exhaust binary octet assignments for the sixteen surviving arithmetic variants."""
import json
from pathlib import Path
import subprocess

import numpy as np

from silicon.gpt2_scratch import require
from silicon.layernorm_centers import UNIT, output
from silicon.layernorm_interleaved import archives, error_table
from silicon.layernorm_irregular import invert
from silicon.layernorm_lanes import accumulate
from silicon.whisper_center import half


SCREEN = [6, 22, 24, 26, 28, 29]
CHECK = [5, 10, 18]
FAMILIES = [(24, 'away', 1), (24, 'up', 1), (25, 'away', -1), (25, 'down', -1)]


def screened(executable, terms, target, bits, rule):
    lines = [f'{bits} {int(rule != "away")}']
    for i in SCREEN:
        lines.append(' '.join(map(str, [target[i], *terms[i].astype(int)])))
    raw = subprocess.check_output([executable], input='\n'.join(lines), text=True)
    records = np.fromstring(raw, dtype=int, sep=' ').reshape(-1, 2)
    masks, flags = records.T
    require(len(np.unique(masks)) == len(masks) and np.all((masks >= 0) & (masks < 2**23))
            and np.all((flags > 0) & (flags <= 3)), 'invalid assignments')
    return masks, flags


def evaluate(executable):
    x, y = archives()
    terms = x.reshape(-1, 4, 24, 8).sum((1, 3))/UNIT
    # Each lane contains at most one +64 and one -64. At 24+ bits the
    # maximum rounding error per addition is 64 units at these magnitudes.
    require(np.all(np.abs(terms).max(1) == 2**30) and
            np.all((terms == 2**30).sum(1) == 1) and np.all((terms == -2**30).sum(1) == 1)
            and np.all(np.where(abs(terms) == 2**30, 0, abs(terms)).sum(1) <= 2**18),
            'outside integer bounds')
    targets = invert(x[:32], y[:32], True)['centers']
    require(all(len(s) == 1 for s in targets), 'ambiguous center')
    targets = np.ravel(targets)
    # The older three-operand probes include a single 1/64 residual.
    bound = (2**18 + 24*64 + 767)//768
    levels = np.arange(-bound, bound+1)*UNIT
    errors = error_table(x, y, levels)
    gain = half(1/np.sqrt(x.var(1, keepdims=True)+1e-5))
    protected = (x == 0) | (abs(x) == 64)
    require(np.all((x != 0) | (y == y[:, :1])) and np.all(x[:, 0] == 0), 'blank mismatch')
    require(np.all(output(x, gain, True)[abs(x) == 64].view('<u2') == y[abs(x) == 64]),
            'large operand mismatch')
    blank = output(-levels, gain, True).view('<u2') == y[:, :1]
    row = np.arange(len(x))
    reports = []
    for bits, rule, order in FAMILIES:
        masks, flags = screened(executable, terms, targets, bits, rule)
        stats = [dict(bits=bits, rule=rule, order=order, rounding=r, screened=0,
                      protected=0, exact=0, irregular=0, check=0, protected_check=0,
                      best=None) for r in ('away', 'even')]
        for start in range(0, len(masks), 1024):
            batch = masks[start:start+1024]
            lane = (batch[:, None] >> np.arange(24)) & 1
            total = accumulate(terms, lane, bits, rule, order)
            # At most 2^18 + 24*64 units: the final merge is exact
            # for both wide and same-precision variants on every row.
            require(np.all(abs(total) <= 2**18+24*64), 'final merge bound')
            for k, report in enumerate(stats):
                c = half(total*UNIT/768) if k == 0 else (total*UNIT/768).astype('<f2').astype('d')
                keep = (flags[start:start+1024] & (1 << k)) != 0
                require(np.array_equal(keep, (c[:, SCREEN]/UNIT == targets[SCREEN]).all(1)),
                        'integer screen disagreement')
                index = (c[keep]/UNIT).astype(int)+bound
                counts = errors[row, index]
                ok = blank[row, index].all(1)
                words = counts.sum(1)
                report['screened'] += len(index)
                report['protected'] += int(ok.sum())
                report['exact'] += int((words == 0).sum())
                report['irregular'] += int((counts[:, :32].sum(1) == 0).sum())
                passed = counts[:, CHECK].sum(1) == 0
                report['check'] += int(passed.sum())
                report['protected_check'] += int((ok & passed).sum())
                if not ok.any():
                    continue
                i = np.where(ok, words, y.size+1).argmin()
                if report['best'] is None or words[i] < report['best']['errors']:
                    predicted = output(half(x-levels[index[i], None]), gain, True).view('<u2')
                    wrong = predicted != y
                    require(not wrong[protected].any() and np.array_equal(wrong.sum(1), counts[i]),
                            'word replay disagreement')
                    report['best'] = dict(mask=int(batch[keep][i]), errors=int(words[i]),
                                          misses=np.flatnonzero(counts[i]).tolist())
        reports.extend(stats)
    return dict(assignments=2**23, tested=16*2**23, merge_multiplicity=2, variants=reports,
                **{key: 2*sum(r[key] for r in reports) for key in
                   ('screened', 'protected', 'exact', 'irregular', 'check', 'protected_check')})


if __name__ == '__main__':
    print(json.dumps(evaluate(Path('build/layernorm-binary'))))
