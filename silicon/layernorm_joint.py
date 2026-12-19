"""Prune commutative pairs and score GPT-2 reductions on both M1 archives."""
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from silicon.layernorm_capture import verify
from silicon.layernorm_groups import candidates
from silicon.layernorm_scaling import SCALES, predictions
from silicon.whisper_center import half
from silicon.whisper_scaling import FACTORS


def witnesses(swaps, measured):
    """Return (row, baseline, first channel, second channel) for changed centers."""
    result = []
    for group, pairs in enumerate(swaps):
        base = 8*group
        for row, (i, j) in enumerate(pairs, base+1):
            if measured[row] != measured[base]:
                result.append((row, base, int(i), int(j)))
    return tuple(result)


@lru_cache(maxsize=4096)
def invariant(layout, stage, stride, order, i, j):
    """Sufficient condition: the two inputs enter the same commutative node first."""
    def coords(channel):
        if layout == 'contiguous':
            return divmod(channel, 192)
        return channel % 4, channel // 4

    a, u = coords(i)
    b, v = coords(j)
    if stage == 'first':
        pairs = {'01': ((0, 1), (2, 3)), '02': ((0, 2), (1, 3)),
                 '03': ((0, 3), (1, 2)), 'forward': ((0, 1),), 'reverse': ((2, 3),)}
        return u == v and (order == 'wide' or (a, b) in pairs[order])
    # In the (3+3)+2 tree only (0,1), (3,4), (6,7) exchange freely.
    return (a == b and v-u == stride and (u//stride) % 8 in (0, 3, 6))


def blocked(config, probes):
    layout, stage, stride, _, outer = config
    return [k for k, (_, _, i, j) in enumerate(probes)
            if invariant(layout, stage, stride, outer.split('_')[0], i, j)]


def batches(x):
    for config, total in candidates(x):
        value = half((total.astype('<f4')*np.float32(FACTORS['descriptor'])).astype('d'))
        yield config, [('post', 'float')], value[:, None]
    for config, values in predictions(x):
        yield config, SCALES, values


def rejection_controls(failures, controls):
    """Smallest common set of unchanged rows exposing at least one error per finalist."""
    if not failures or not all(failures):
        return []
    for size in range(1, len(controls)+1):
        for subset in combinations(controls, size):
            if all(any(row in failed for row in subset) for failed in failures):
                return list(subset)
    return []


def evaluate(original, swaps):
    first = verify(original)['measured']
    second = verify(swaps, swaps=True)['measured']
    probes = witnesses(swaps['swaps'], second)
    x = np.vstack([d['x'].reshape(32, 768) for d in (original, swaps)]).astype('d')
    target = x[np.arange(64), first+second]
    rows, bases = np.asarray(probes)[:, :2].T + 32
    changes = target[rows]-target[bases]
    pruned = 0
    scores, finalists, signed_checks = [], [], []
    swap_rows = np.arange(32).reshape(4, 8)[:, 1:]
    controls = sorted(set(swap_rows.ravel().tolist())-set((rows-32).tolist()))
    expected = target[32:].reshape(4, 8, 1)
    for config, scales, values in batches(x):
        delta = values[rows]-values[bases]
        grouped = values[32:].reshape(4, 8, -1)
        correct = ((grouped[:, 1:]-grouped[:, :1]) == (expected[:, 1:]-expected[:, :1]))
        signed_checks.append(correct.reshape(28, -1))
        excluded = blocked(config, probes)
        if excluded:
            if np.any(delta[excluded] != 0):
                raise ValueError('commutative-pair contradiction')
            pruned += len(scales)
            continue
        hit = values == target[:, None]
        shifted = (delta == changes[:, None]).sum(0)
        changed = (delta != 0).sum(0)
        shifts = correct.sum((0, 1))
        for k, scale in enumerate(scales):
            scores.append(dict(config=config+scale, changed=int(changed[k]),
                               witnesses=int(shifted[k]), shifts=int(shifts[k]),
                               original=int(hit[:32, k].sum()), swaps=int(hit[32:, k].sum()),
                               total=int(hit[:, k].sum())))
            if shifted[k] == len(probes):
                finalists.append(dict(**scores[-1], failed_controls=swap_rows[~correct[:, :, k]].tolist(),
                                      witness_positions=int(hit[rows, k].sum()),
                                      wrong_positions=np.flatnonzero(~hit[:, k]).tolist()))

    def summary(records):
        if not records:
            return dict(count=0)
        return dict(count=len(records), best=max(records, key=lambda r: (r['total'], r['shifts'])))

    rejected = rejection_controls([r['failed_controls'] for r in finalists], controls)
    # Check the short signature directly, even for structurally pruned orders.
    checks = np.concatenate(signed_checks, axis=1)
    mask = np.ones(checks.shape[1], dtype=bool)
    survivors = []
    for row in (rows-32).tolist()+rejected:
        mask &= checks[swap_rows.ravel().tolist().index(row)]
        survivors.append(int(mask.sum()))
    return dict(probes=probes, pruned=pruned, remaining=summary(scores),
                rejection_controls=rejected, survivors=survivors, finalists=finalists,
                all_changed=summary([r for r in scores if r['changed'] == len(probes)]),
                all_shifts=summary([r for r in scores if r['shifts'] == 28]),
                histogram=np.bincount([r['witnesses'] for r in scores], minlength=5).tolist(),
                by_witnesses=[summary([r for r in scores if r['witnesses'] == n]) for n in range(5)])


if __name__ == '__main__':
    root = Path(__file__).parent
    with np.load(root/'m1_layernorm_nonzero.npz') as original, np.load(root/'m1_layernorm_swaps.npz') as swaps:
        print(json.dumps(evaluate(original, swaps)))
