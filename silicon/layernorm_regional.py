"""Search independent binary addition trees within three eight-octet regions."""
import json
from pathlib import Path

import numpy as np

from silicon.gpt2_scratch import require
from silicon.layernorm_capture import verify
from silicon.layernorm_centers import UNIT, output
from silicon.layernorm_interleaved import ARCHIVES, archives, error_table
from silicon.whisper_accum import rounded
from silicon.whisper_center import half


LABELS = (*ARCHIVES, 'pairs', 'regions')
MERGES = ((0, 1, 2), (0, 2, 1), (1, 2, 0))


def shared(terms):
    """Tree 108578, expressed directly without the enumerator."""
    blocks = terms.reshape(-1, 3, 4, 2)
    acc = blocks[:, :, 0]
    for j in range(1, 4):
        acc = rounded(acc+blocks[:, :, j], 24)
    a, b, c = rounded(acc.sum(2), 24).T
    return half(rounded(rounded(a+b, 24)+c, 24)/768)


def holdout():
    from silicon.layernorm_design import vectors
    rng = np.random.default_rng(108578)
    terms = rng.integers(1, 1025, (4096, 24))*rng.choice([-1, 1], (4096, 24))*UNIT
    p, n = rng.random(terms.shape).argsort(1)[:, :2].T
    terms[np.arange(len(p)), p] = 64
    terms[np.arange(len(n)), n] = -64
    # Each selected row distinguishes the common tree from an exact sum.
    c = shared(terms)
    terms = terms[c != half(terms.sum(1)/768)][:32]
    x, gain, bias = vectors()
    rows = x.reshape(32, 768)
    rows.fill(0)
    channels = (8*np.arange(24)+np.where(terms == 64, 199, np.where(terms == -64, 384, 576))).astype('<u2')
    rows[np.arange(32)[:, None], channels] = terms
    g = half(1/np.sqrt(rows.astype('d').var(1, keepdims=True)+1e-5))
    centers = np.stack([shared(terms), half(terms.sum(1)/768)])
    predictions = output(half(rows.astype('d')-centers[:, :, None]), g, True).view('<u2')
    require(np.all(np.any(predictions[0] != predictions[1], axis=1)), 'ambiguous holdout')
    return dict(x=x, gain=gain, bias=bias, channels=channels, names=np.array(['shared', 'wide']),
                centers=centers.astype('<f2'), predictions=predictions)


def captures(include_holdout=False):
    x, y = archives()
    for name in LABELS[-2:]+(('regional',) if include_holdout else ()):
        with np.load(Path(__file__).with_name(f'm1_layernorm_{name}.npz')) as data:
            verify(data, sparse=name)
            x = np.vstack((x, data['x'].reshape(32, 768)))
            y = np.vstack((y, data['outputs'][0].reshape(32, 768).view('<u2')))
    require(np.all(np.count_nonzero(x.reshape(-1, 4, 24, 8), axis=(1, 3)) <= 1), 'octet collision')
    return x, y


def splits(mask):
    """All nonempty bipartitions, identifying exchanged children."""
    a = (mask-1) & mask
    while a:
        if a & (mask & -mask):
            yield a, mask ^ a
        a = (a-1) & mask


def bounds(terms, bits):
    # Rounded addition is monotone, so extrema for a split are attained
    # by combining the corresponding extrema of its disjoint children.
    limits = {}
    counts = {}
    for mask in range(1, 256):
        if mask.bit_count() == 1:
            v = terms[..., mask.bit_length()-1]
            limits[mask] = np.stack((v, v))
            counts[mask] = 1
            continue
        pairs = list(splits(mask))
        counts[mask] = sum(counts[a]*counts[b] for a, b in pairs)
        sums = np.stack([limits[a]+limits[b] for a, b in pairs])
        limits[mask] = rounded(np.stack((sums[:, 0].min(0), sums[:, 1].max(0))), bits)
    return counts[255], limits[255]


def trees(terms, bits):
    """Enumerate every tree in a common order across rows."""
    partials = {}
    for mask in range(1, 256):
        if mask.bit_count() == 1:
            partials[mask] = terms[None, :, mask.bit_length()-1]
            continue
        sums = [(partials[a][:, None, :]+partials[b][None, :, :]).reshape(-1, len(terms))
                for a, b in splits(mask)]
        partials[mask] = rounded(np.concatenate(sums), bits)
    return partials[255]


def prune(terms, limits, bits, merge, allowed):
    """Require each local tree to have a possible completion on every row."""
    i, j, k = merge
    candidates = []
    for region in range(3):
        indices = np.flatnonzero(limits[0, :, region] != limits[1, :, region])
        keep = np.ones(135135, bool)
        columns = []
        for start in range(0, len(indices), 8):
            idx = indices[start:start+8]
            v = trees(terms[idx, region, :], bits)
            for col, row in enumerate(idx):
                parts = list(limits[:, row, :, None].transpose(1, 0, 2))
                parts[region] = v[:, col]
                total = rounded(rounded(parts[i]+parts[j], bits)+parts[k], bits)
                lo, hi = half(total/768)/UNIT
                keep &= (lo <= allowed[row, 1]) & (hi >= allowed[row, 0])
            columns.append((v/UNIT).astype('i4'))
        candidates.append((indices, np.hstack(columns)[keep], np.flatnonzero(keep)))
    return candidates


def balanced_ids():
    """IDs in trees() order for perfect three-level trees."""
    flags = {}
    for mask in range(1, 256):
        if mask.bit_count() == 1:
            flags[mask] = np.ones(1, bool)
        else:
            flags[mask] = np.concatenate([
                (np.outer(flags[a], flags[b]) & (a.bit_count() == b.bit_count())).ravel()
                for a, b in splits(mask)])
    return flags[255]


def compatible(candidates, limits, bits, merge, allowed, x, y):
    """At most two regional totals vary per row, so join by pairwise constraints."""
    values, ids, weights, members = [], [], [], []
    balanced = balanced_ids()
    variable = limits[0] != limits[1]
    require(np.all(variable.sum(1) <= 2), 'three-way constraint')
    for region, (idx, v, indices) in enumerate(candidates):
        distinct, first, inverse, count = np.unique(v, axis=0, return_index=True, return_inverse=True,
                                                     return_counts=True)
        matrix = np.tile(limits[0, :, region], (len(first), 1))
        matrix[:, idx] = distinct*UNIT
        values.append(matrix)
        ids.append(indices[first])
        weights.append(count)
        members.append(dict(zip(indices.tolist(), inverse.ravel().tolist())))

    def pair(a, b):
        mask = np.ones((len(values[a]), len(values[b])), bool)
        for row in np.flatnonzero(variable[:, a] & variable[:, b]):
            va, ia = np.unique(values[a][:, row], return_inverse=True)
            vb, ib = np.unique(values[b][:, row], return_inverse=True)
            parts = list(limits[0, row])
            parts[a], parts[b] = va[:, None], vb[None, :]
            i, j, k = merge
            c = half(rounded(rounded(parts[i]+parts[j], bits)+parts[k], bits)/768)/UNIT
            ok = (c >= allowed[row, 0]) & (c <= allowed[row, 1])
            if not ok.all():
                mask &= ok[ia[:, None], ib[None, :]]
            if not mask.any():
                break
        return mask

    outer = pair(0, 2)
    left, right = pair(0, 1), pair(2, 1)
    matches = []
    for a, c in zip(*np.nonzero(outer)):
        matches.extend((a, b, c) for b in np.flatnonzero(left[a] & right[c]))
    # Range tests above only prune. Check every output word for every
    # surviving combination, sharing the table across identical centers.
    a, b, c = np.asarray(matches, dtype=int).reshape(-1, 3).T
    parts = [values[0][a], values[1][b], values[2][c]]
    i, j, k = merge
    center = half(rounded(rounded(parts[i]+parts[j], bits)+parts[k], bits)/768)
    levels, codes = np.unique(center.ravel(), return_inverse=True)
    errors = error_table(x, y, levels)[np.arange(len(x)), codes.reshape(center.shape)]
    exact = np.flatnonzero(~errors.any(1))
    fits = {matches[index] for index in exact}
    shared = [t for t in set.intersection(*(set(m) for m in members))
              if tuple(m[t] for m in members) in fits]
    sizes = []
    for region in range(3):
        sizes.append(np.bincount([v for t, v in members[region].items() if balanced[t]],
                                 minlength=len(weights[region])))

    def multiplicity(counts):
        return sum(int(counts[0][a])*int(counts[1][b])*int(counts[2][c]) for a, b, c in fits)

    return dict(joined=len(matches), exact_classes=len(fits), exact_trees=multiplicity(weights),
                balanced=multiplicity(sizes), shared=shared,
                center_vectors=len(np.unique(center[exact], axis=0)),
                representatives=[[int(ids[r][t]) for r, t in enumerate(m)] for m in sorted(fits)])


def center_ranges(x, y, gain):
    # All centers are subnormal here; retain only exact full-row reconstructions.
    levels = np.arange(-512, 513)*UNIT
    require(np.all(x[:, 0] == 0), 'expected blank channel')
    blank = output(-levels, gain, True).view('<u2')
    ranges = []
    for row, target, g, b in zip(x, y, gain, blank):
        c = levels[b == target[0]]
        values = output(half(row-c[:, None]), g, True).view('<u2')
        valid = c[(values == target).all(1)]/UNIT
        require(len(valid) > 0, 'no compatible center')
        ranges.append((valid.min(), valid.max()))
    return np.array(ranges)


def evaluate(include_holdout=False):
    x, y = captures(include_holdout)
    labels = LABELS+(('regional',) if include_holdout else ())
    terms = x.reshape(len(x), 4, 24, 8).sum((1, 3)).reshape(len(x), 3, 8)
    gain = half(1/np.sqrt(x.var(1, keepdims=True)+1e-5))
    results = []
    allowed = center_ranges(x, y, gain)
    for bits in range(20, 28):
        count, limits = bounds(terms, bits)
        for i, j, k in MERGES:
            pair = rounded(limits[..., i]+limits[..., j], bits)
            total = rounded(pair+limits[..., k], bits)
            center = half(total/768)
            # Outputs decrease with center. Outside either endpoint is
            # impossible; equality at an endpoint alone does not prove a fit.
            lo, hi = output(half(x-center[::-1, :, None]), gain, True).astype('d')
            actual = y.view('<f2').astype('d')
            bad = (actual < lo) | (actual > hi)
            results.append(dict(bits=bits, merge=[i, j, k], impossible_words=int(bad.sum()),
                                impossible_rows=np.flatnonzero(bad.any(1)).tolist(),
                                by_archive=dict(zip(labels, bad.any(1).reshape(-1, 32).sum(1).tolist()))))
            if not bad.any():
                require(abs(center).max() < 512*UNIT, 'center bounds')
                candidates = prune(terms, limits, bits, (i, j, k), allowed)
                results[-1]['local'] = [(len(idx), len(v), len(np.unique(v, axis=0))) for idx, v, _ in candidates]
                results[-1].update(compatible(candidates, limits, bits, (i, j, k), allowed, x, y))
    centers = shared(terms.reshape(len(x), 24))
    wrong = output(half(x-centers[:, None]), gain, True).view('<u2') != y
    return dict(trees=count, configurations=count**3*len(results), results=results,
                shared_errors=dict(zip(labels, wrong.reshape(len(labels), -1).sum(1).tolist())))


def export_hex(out_path):
    """Export 256 verified sparse/regional octet rows for Verilator replay."""
    x, y = captures(include_holdout=True)
    terms = x.reshape(len(x), 4, 24, 8).sum((1, 3))
    gain = half(1/np.sqrt(x.var(1, keepdims=True)+1e-5))
    centers = shared(terms)
    wrong = int((output(half(x-centers[:, None]), gain, True).view('<u2') != y).sum())
    require(wrong == 0, f'shared tree mismatch: {wrong} words')
    # Every octet sum must be exactly representable in FP16 for the RTL port.
    terms_f16 = terms.astype('<f2')
    require(np.array_equal(terms_f16.astype('d'), terms), 'non-FP16 octet sum')
    terms_u16 = terms_f16.view('<u2')
    centers_u16 = centers.astype('<f2').view('<u2')
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('w') as f:
        for i in range(len(x)):
            # Pack lane 0 in LSB (x[15:0]) to match SystemVerilog x[i*16 +: 16].
            lane_hex = ''.join(f'{int(terms_u16[i, j]):04x}' for j in range(23, -1, -1))
            f.write(f'{lane_hex}{int(centers_u16[i]):04x}\n')
    return len(x)


def export_full_hex(out_path):
    """Export all 256 rows (196,608 words) for chained ln_regional + pe_affine RTL replay."""
    x, y = captures(include_holdout=True)
    terms = x.reshape(len(x), 4, 24, 8).sum((1, 3))
    gain = half(1/np.sqrt(x.var(1, keepdims=True)+1e-5))
    centers = shared(terms)
    wrong = int((output(half(x-centers[:, None]), gain, True).view('<u2') != y).sum())
    require(wrong == 0, f'shared tree mismatch: {wrong} words')

    terms_f16 = terms.astype('<f2')
    require(np.array_equal(terms_f16.astype('d'), terms), 'non-FP16 octet sum')
    terms_u16 = terms_f16.view('<u2')
    gain_u16 = gain.astype('<f2').view('<u2').ravel()
    x_u16 = x.astype('<f2').view('<u2')

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('w') as f:
        for i in range(len(x)):
            # Line 1: 24 octet sums (lane 0 in LSB) + row gain (400 hex chars total).
            lane_hex = ''.join(f'{int(terms_u16[i, j]):04x}' for j in range(23, -1, -1))
            f.write(f'{lane_hex}{int(gain_u16[i]):04x}\n')
            # Next 768 lines: (x_u16, actual_m1_y_u16)
            for c in range(768):
                f.write(f'{int(x_u16[i, c]):04x}{int(y[i, c]):04x}\n')
    return len(x), len(x) * 768


if __name__ == '__main__':
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == '--hex':
        n = export_hex(sys.argv[2])
        print(f'exported {n} regional rows (0/196608 archive errors) to {sys.argv[2]}')
    elif len(sys.argv) == 3 and sys.argv[1] == '--full-hex':
        nrows, nwords = export_full_hex(sys.argv[2])
        print(f'exported {nrows} rows ({nwords} archive words) to {sys.argv[2]}')
    else:
        print(json.dumps(dict(original=evaluate(), combined=evaluate(True))))
