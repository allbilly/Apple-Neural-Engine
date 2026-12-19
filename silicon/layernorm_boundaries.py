"""Test shifted, non-wrapping reduction boundaries on both M1 GPT-2 captures."""
import json
from pathlib import Path

import numpy as np

from silicon.gpt2_scratch import require
from silicon.layernorm_capture import verify
from silicon.layernorm_groups import four
from silicon.layernorm_joint import rejection_controls
from silicon.whisper_accum import rounded
from silicon.whisper_center import half
from silicon.whisper_scaling import FACTORS, product


PROBES = np.array([4, 21, 22, 26, 3, 5, 6])
WIDTHS = (16, 24, 32, 48, 64, 96)


def tiles(groups, width, offsets):
    """Axis order: row, group, offset, tile, channel. No cross-group carry."""
    require(width in WIDTHS and groups.shape[1:] == (4, 192), 'geometry')
    offsets = np.asarray(offsets)
    require(offsets.ndim == 1 and offsets.dtype.kind in 'iu' and
            np.all((offsets >= 0) & (offsets < width)), 'offset')
    # One extra tile accommodates all partial prefixes and suffixes.
    padded = np.pad(groups, ((0, 0), (0, 0), (width, width)))
    idx = np.arange(192+width).reshape(-1, width)
    return padded[:, :, width+idx-offsets[:, None, None].astype(int)]


def partials(t, order, tree='axis2'):
    """Each tile contains adjacent octets or eight interleaved channel lanes."""
    prefix = t.shape[:-1]
    if order == 'adjacent':
        a, b, c, d, e, f, g, h = np.moveaxis(t.reshape(*prefix, -1, 8), -1, 0)
    else:
        a, b, c, d, e, f, g, h = np.moveaxis(t.reshape(*prefix, 8, -1), -2, 0)
    if tree == 'axis2':
        return half(half(half(half(a+b)+c)+half(half(d+e)+f))+half(g+h))
    lanes = [a, b, c, d, e, f, g, h]
    if tree in ('forward', 'reverse'):
        if tree == 'reverse':
            lanes.reverse()
        acc = lanes[0]
        for term in lanes[1:]:
            acc = half(acc+term)
        return acc
    # Each level pairs indices differing in one bit.
    nodes = dict(enumerate(lanes))
    for bit in tree:
        mask = int(bit)
        nodes = {i: half(v+nodes[i+mask]) for i, v in nodes.items() if not i & mask}
    return nodes[0]


def reduce_tile(p, direction, bits):
    seq = np.moveaxis(p[..., ::direction], -1, 0)
    total = seq[0]
    for term in seq[1:]:
        total = rounded(total+term, bits)
    return total


def merge(totals):
    """Combine corresponding tiles across four groups; sum remaining tiles widely."""
    factor = FACTORS['descriptor']
    scaled = np.stack([totals, product(totals, factor, 'half'),
                       product(totals, factor, 'float')], axis=-2)
    for label, combined in four(scaled):
        sums = combined.sum(-1)
        sums[..., 0] = sums[..., 0].astype('<f4')*np.float32(factor)
        yield label, half(sums)


def batches(x, selected=None, tree='axis2'):
    """Yield row × offset × scale arrays; selected keys restrict full replay."""
    for layout, groups in [('contiguous', x.reshape(-1, 4, 192)),
                           ('interleaved', x.reshape(-1, 192, 4).transpose(0, 2, 1))]:
        for width in WIDTHS:
            offsets = (np.arange(width) if selected is None else
                       np.array(sorted({k[-2] for k in selected if k[:2] == (layout, width)})))
            if not len(offsets):
                continue
            t = tiles(groups, width, offsets)
            for order in ('adjacent', 'interleaved'):
                p = partials(t, order, tree)
                for direction in ((1,) if width == 16 else (1, -1)):
                    for bits in (11, 12, 24):
                        sums = reduce_tile(p, direction, bits)
                        for label, values in merge(sums):
                            key = (layout, width, order, direction, bits, label)
                            yield key, offsets, values


def evaluate(original, swaps, tree='axis2'):
    measured = verify(original)['measured'] + verify(swaps, swaps=True)['measured']
    x = np.vstack([d['x'].reshape(32, 768) for d in (original, swaps)]).astype('d')
    expected = x[np.arange(64), measured]
    rows, bases = 32+PROBES, 32+PROBES//8*8
    indices, inverse = np.unique(np.r_[rows, bases], return_inverse=True)
    left, right = np.split(inverse, 2)
    shifts = expected[rows]-expected[bases]
    screen_center = tree != 'axis2'
    if screen_center:
        indices = np.r_[indices, 0]
    counts = np.zeros(8+screen_center, dtype=int)
    selected = {}
    for key, offsets, values in batches(x[indices], tree=tree):
        correct = values[left]-values[right] == shifts[:, None, None]
        if screen_center:
            correct = np.concatenate([values[-1:] == expected[0], correct])
        counts[0] += correct.shape[1]*correct.shape[2]
        counts[1:] += np.logical_and.accumulate(correct, axis=0).sum((1, 2))
        for i, j in np.argwhere(correct.all(0)):
            selected[key+(int(offsets[i]), int(j))] = values[:, i, j].copy()
    results = []
    for key, offsets, values in batches(x, selected, tree):
        for i, offset in enumerate(offsets.tolist()):
            for j, scale in enumerate(('post', 'pre_half', 'pre_float')):
                config = key+(offset, j)
                if config not in selected:
                    continue
                v = values[:, i, j]
                require(np.array_equal(v[indices], selected[config]), 'inconsistent replay')
                hits = v == expected
                diff = (v-expected)[32:].reshape(4, 8)
                failures = np.flatnonzero((diff != diff[:, :1]).ravel()).tolist()
                results.append(dict(config=key+(offset, scale), original=int(hits[:32].sum()),
                                    swaps=int(hits[32:].sum()), total=int(hits.sum()),
                                    shifts=28-len(failures), failed_controls=failures,
                                    center_bits=v.astype('<f2').view('<u2').tolist(),
                                    misses=np.flatnonzero(~hits).tolist()))
    require(len(results) == counts[-1], 'incomplete replay')
    controls = sorted(set(range(32))-set(PROBES)-set(range(0, 32, 8)))
    extra = rejection_controls([r['failed_controls'] for r in results], controls)
    return dict(counts=counts.tolist(), best=max(results, key=lambda r: r['total'], default=None),
                best_shifts=max(results, key=lambda r: r['shifts'], default=None),
                rejection_controls=extra,
                exact=sum(r['total'] == 64 for r in results), survivors=results)


if __name__ == '__main__':
    root = Path(__file__).parent
    with np.load(root/'m1_layernorm_nonzero.npz') as original, np.load(root/'m1_layernorm_swaps.npz') as swaps:
        print(json.dumps(evaluate(original, swaps)))
