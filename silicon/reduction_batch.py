"""Batch B (T3 reductions): supplemental width-64 padded, raw-exceptional, and split manifest.

Preserves ``silicon.reduction`` (240 cases, 139 shapes, 141 axis/shape pairs)
unchanged. Separately defines:
  1. Explicit width-64 zero-padded versions of both width-48 cancellation orders
     and alignment shifts (all 3 axes, sign mirrors, both fills).
  2. Raw FP16 bit-level exceptional cases (exponent-31 infinities, qNaN/sNaN
     payloads, exponent-31 cancellation, signed zeros, subnormal carries) at
     widths 32, 48 and 64 across all 3 axes.
  3. Family-level discovery/holdout split covering both the original corpus
     and supplemental cases, keeping axes, orders, sign variants and fills
     together so zero leakage crosses the split boundary.

Strictly offline; never accesses or submits to hardware.
"""
import argparse
from hashlib import sha256
from itertools import combinations
import json
import re

import numpy as np

from oracle.m1_linear import linear_dot
from silicon import reduction
from silicon.gpt2_scratch import require
from silicon.sum32 import predict_raw as sum32_raw

SCHEMA = 'freeane-reduce-batch-v1'
PLAN = '43e6681e8749d77fac31173bbaad7e4b168f6ed87d085429c9f40d04bea8a699'
FILLS = reduction.FILLS

MODELS = (
    'wide-sum',
    'paper-mac',
    'serial16',
    'serial32',
    'pairwise16',
    'groups8',
    'lanes8',
    'sum32-raw',
)

# Holdout families: independent amplitudes, intermediate power-of-two widths,
# shifted pad64 alignments, and reserved raw NaN/signed-zero families.
HOLDOUT_FAMILIES = frozenset({
    'cancel-8000',
    'cancel-16000',
    'cancel-30000',
    'cancel-pad64-8000',
    'cancel-pad64-16000',
    'cancel-pad64-30000',
    'issue2-cancel-pad64-shifted',
    'width-128',
    'width-512',
    'rounding-neighbors',
    'raw-snan',
    'raw-signed-zero-cancel',
})


def family_of(name):
    """Map a case name to its leakage-free input family."""
    if name in ('issue2-cancel-first', 'issue2-cancel-last'):
        return 'issue2-cancel-48'
    if name in ('issue2-cancel-first-pad64', 'issue2-cancel-last-pad64'):
        return 'issue2-cancel-pad64'
    if name.startswith('issue2-cancel-pad64-shift'):
        return 'issue2-cancel-pad64-shifted'
    if name == 'issue2-ones':
        return 'issue2-ones-1025'
    m = re.fullmatch(r'cancel-(?:first|last)-(\d+)', name)
    if m:
        return f'cancel-{m.group(1)}'
    m = re.fullmatch(r'cancel-(?:first|last)-pad64-(\d+)', name)
    if m:
        return f'cancel-pad64-{m.group(1)}'
    m = re.fullmatch(r'length-(\d+)', name)
    if m:
        length = int(m.group(1))
        for width in (4, 8, 16, 32, 64, 128, 256, 512, 1024):
            if abs(length - width) <= 1:
                return f'width-{width}'
    m = re.fullmatch(r'cross-(\d+)-(-?\d+)', name)
    if m:
        return f'width-{m.group(1)}'
    if name in ('tie-even', 'tie-odd', 'below-half', 'above-half'):
        return 'rounding-neighbors'
    if name in ('normal-edge', 'subnormal', 'ceiling-below', 'ceiling'):
        return 'range-edges'
    if name in ('overflow', 'overflow-recover', 'prefix-recover'):
        return 'overflow-recovery'
    if name.startswith('raw-inf-'):
        return 'raw-inf'
    if name.startswith('raw-qnan-'):
        return 'raw-qnan'
    if name.startswith('raw-snan-'):
        return 'raw-snan'
    if name.startswith('raw-sz-cancel-'):
        return 'raw-signed-zero-cancel'
    if name.startswith('raw-sz-'):
        return 'raw-signed-zero'
    if name.startswith('raw-subnormal-'):
        return 'raw-subnormal'
    raise ValueError(f'unclassified reduction case {name!r}')


def split_of(name):
    return 'holdout' if family_of(name) in HOLDOUT_FAMILIES else 'discovery'


def _neg_words(words):
    return (np.asarray(words, '<u2') ^ np.uint16(0x8000)).astype('<u2')


def _f16_words(values):
    return np.asarray(values, '<f2').view('<u2')


def supplemental_vectors():
    """Yield (name, kind, raw_uint16_row) without altering silicon.reduction.vectors()."""
    # 1. Explicit width-64 zero-padded versions of both width-48 orders
    yield 'issue2-cancel-first-pad64', 'padded64', _f16_words([4096, -4096, 1] * 16 + [0] * 16)
    yield 'issue2-cancel-last-pad64', 'padded64', _f16_words([4096, 1, -4096] * 16 + [0] * 16)
    # Alignment-shifted pad64 variants (holdout family)
    yield 'issue2-cancel-pad64-shift8-first', 'padded64', _f16_words([0] * 8 + [4096, -4096, 1] * 16 + [0] * 8)
    yield 'issue2-cancel-pad64-shift8-last', 'padded64', _f16_words([0] * 8 + [4096, 1, -4096] * 16 + [0] * 8)
    yield 'issue2-cancel-pad64-shift16-first', 'padded64', _f16_words([0] * 16 + [4096, -4096, 1] * 16)
    yield 'issue2-cancel-pad64-shift16-last', 'padded64', _f16_words([0] * 16 + [4096, 1, -4096] * 16)

    # Padded-64 amplitude sweep matching the original width-48 cancellation suite
    for b in (1024, 3000, 4090, 8000, 16000, 30000):
        yield f'cancel-first-pad64-{b}', 'padded64', _f16_words([b, -b, 1] * 16 + [0] * 16)
        yield f'cancel-last-pad64-{b}', 'padded64', _f16_words([b, 1, -b] * 16 + [0] * 16)

    # 2. Raw exceptional FP16 word probes at widths 32, 48, and 64
    for width in (32, 48, 64):
        half_w = width // 2

        def row(entries, fill=0x0000):
            arr = np.full(width, fill, dtype='<u2')
            for idx, word in entries:
                arr[idx] = np.uint16(word)
            return arr

        # Exponent-31 infinities & cancellation (tests sum32-raw +-65536 hypothesis)
        yield f'raw-inf-pos-w{width}', 'raw_exceptional', row([(0, 0x7c00)])
        yield f'raw-inf-cancel-adj-w{width}', 'raw_exceptional', row([(0, 0x7c00), (1, 0xfc00), (2, 0x3c00)])
        yield f'raw-inf-cancel-split-w{width}', 'raw_exceptional', row([(0, 0x7c00), (half_w, 0xfc00), (width - 1, 0x3c00)])
        yield f'raw-inf-minus-max-w{width}', 'raw_exceptional', row([(0, 0x7c00), (1, 0xfbff)])

        # Quiet NaN payloads (+inf/-inf cancellation with qNaN)
        yield f'raw-qnan-single-w{width}', 'raw_exceptional', row([(0, 0x7e01), (1, 0x3c00)])
        yield f'raw-qnan-cancel-w{width}', 'raw_exceptional', row([(0, 0x7e01), (1, 0xfc00), (2, 0x4000)])
        yield f'raw-qnan-maxpay-w{width}', 'raw_exceptional', row([(0, 0x7fff), (half_w, 0xffff), (width - 1, 0x3c00)])

        # Signaling NaN payloads (holdout family)
        yield f'raw-snan-single-w{width}', 'raw_exceptional', row([(0, 0x7c01), (1, 0x3c00)])
        yield f'raw-snan-cancel-w{width}', 'raw_exceptional', row([(0, 0x7c01), (1, 0xfc00), (2, 0x4000)])
        yield f'raw-snan-maxpay-w{width}', 'raw_exceptional', row([(0, 0x7dff), (half_w, 0xfdff), (width - 1, 0x3c00)])

        # Signed-zero preservation & cancellation
        yield f'raw-sz-all-neg-w{width}', 'raw_exceptional', row([], fill=0x8000)
        yield f'raw-sz-mixed-w{width}', 'raw_exceptional', np.tile(np.array([0x8000, 0x0000], '<u2'), half_w)
        yield f'raw-sz-cancel-negpad-w{width}', 'raw_exceptional', row([(0, 0x3c00), (1, 0xbc00)], fill=0x8000)
        yield f'raw-sz-cancel-pospad-w{width}', 'raw_exceptional', row([(0, 0xbc00), (1, 0x3c00)], fill=0x0000)

        # Subnormal carry across lanes
        yield f'raw-subnormal-ones-w{width}', 'raw_exceptional', row([], fill=0x0001)


def supplemental_cases():
    """Yield (meta_dict, raw_uint16_tensor) for all supplemental reduction cases."""
    for name, kind, row in supplemental_vectors():
        length = len(row)
        lanes = np.zeros((2, 2, length), '<u2')
        lanes[0, 0] = row
        lanes[0, 1] = _neg_words(row)
        lanes[1, 0, 0] = np.uint16(0x4200)  # +3.0 control
        lanes[1, 1, -1] = np.uint16(0xc700)  # -7.0 control
        fam = family_of(name)
        spl = split_of(name)
        for axis in range(3):
            x = np.ascontiguousarray(np.moveaxis(lanes, -1, axis))
            meta = dict(
                name=name,
                kind=kind,
                family=fam,
                split=spl,
                axis=axis,
                width=length,
                shape=list(x.shape),
                strides_bytes=list(x.strides),
                input_sha256=sha256(x.tobytes()).hexdigest(),
            )
            yield meta, x


def predict_raw_row(words, model):
    """Predict one raw uint16 row under a candidate reduction model."""
    w = np.asarray(words, '<u2')
    if model == 'paper-mac':
        return reduction.predict_row(w.tobytes(), 'paper-mac')
    if model == 'wide-sum':
        with np.errstate(all='ignore'):
            total = w.view('<f2').astype(np.float64).sum()
            return int(np.asarray(total, '<f2').view('<u2'))
    if model == 'serial16':
        with np.errstate(all='ignore'):
            acc = w.view('<f2')[0]
            for v in w.view('<f2')[1:]:
                acc = np.float16(acc + v)
            return int(np.asarray(acc, '<f2').view('<u2'))
    if model == 'serial32':
        with np.errstate(all='ignore'):
            acc = np.float32(w.view('<f2')[0])
            for v in w.view('<f2')[1:]:
                acc = np.float32(acc + np.float32(v))
            return int(np.asarray(acc, '<f2').view('<u2'))
    if model == 'pairwise16':
        with np.errstate(all='ignore'):
            tree = w.view('<f2').copy()
            while len(tree) > 1:
                if len(tree) % 2:
                    tree = np.concatenate([tree[:-1:2] + tree[1::2], tree[-1:]])
                else:
                    tree = tree[::2] + tree[1::2]
            return int(tree[0].view('<u2'))
    if model == 'groups8':
        with np.errstate(all='ignore'):
            vals = w.view('<f2')
            pad = (-len(vals)) % 8
            if pad:
                vals = np.pad(vals, (0, pad))
            blocks = vals.reshape(-1, 8)
            sub = np.add.accumulate(blocks, axis=1, dtype=np.float16)[:, -1]
            tot = np.add.accumulate(sub, axis=0, dtype=np.float16)[-1]
            return int(tot.view('<u2'))
    if model == 'lanes8':
        with np.errstate(all='ignore'):
            vals = w.view('<f2')
            pad = (-len(vals)) % 8
            if pad:
                vals = np.pad(vals, (0, pad))
            blocks = vals.reshape(-1, 8).T
            sub = np.add.accumulate(blocks, axis=1, dtype=np.float16)[:, -1]
            tot = np.add.accumulate(sub, axis=0, dtype=np.float16)[-1]
            return int(tot.view('<u2'))
    if model == 'sum32-raw':
        # Apply measured 32-row axis-2 raw model per 32-element chunk, then combine.
        pad = (-len(w)) % 32
        padded = np.pad(w, (0, pad)) if pad else w
        chunks = padded.reshape(-1, 32).T  # shape (32, n_chunks)
        partials = sum32_raw(chunks)  # shape (n_chunks,) uint16
        if len(partials) == 1:
            return int(partials[0])
        with np.errstate(all='ignore'):
            # Combine chunk outputs via measured FP16 sum
            acc = partials[0].view('<f2')
            for p in partials[1:]:
                acc = np.float16(acc + p.view('<f2'))
            return int(np.asarray(acc, '<f2').view('<u2'))
    raise ValueError(f'unknown reduction model {model}')


def predict_case(x, axis, model):
    rows = np.moveaxis(x, axis, -1).reshape(4, -1)
    return [predict_raw_row(row, model) for row in rows]


def _finite_linear_prediction(row):
    vals = row.view('<f2')
    if not np.isfinite(vals).all():
        return None
    return int(linear_dot(row.tolist(), [0x3c00] * len(row)))


def audit_split():
    """Verify zero family leakage across discovery/holdout for original + supplemental corpora."""
    orig = list(reduction.cases())
    supp = list(supplemental_cases())

    seen_families = {}
    orig_counts = {'discovery': 0, 'holdout': 0}
    supp_counts = {'discovery': 0, 'holdout': 0}

    for meta, _ in orig:
        fam = family_of(meta['name'])
        spl = split_of(meta['name'])
        prev = seen_families.setdefault(fam, spl)
        require(prev == spl, f'split leak for family {fam}')
        orig_counts[spl] += 1

    for meta, _ in supp:
        fam = meta['family']
        spl = meta['split']
        prev = seen_families.setdefault(fam, spl)
        require(prev == spl, f'split leak for family {fam}')
        supp_counts[spl] += 1

    disc_fams = sorted(f for f, s in seen_families.items() if s == 'discovery')
    hold_fams = sorted(f for f, s in seen_families.items() if s == 'holdout')
    require(not (set(disc_fams) & set(hold_fams)), 'overlapping discovery/holdout families')
    return dict(
        original_cases=len(orig),
        original_by_split=orig_counts,
        supplemental_cases=len(supp),
        supplemental_by_split=supp_counts,
        discovery_families=disc_fams,
        holdout_families=hold_fams,
    )


def _manifest_word(row, model):
    """Serialize NaNs using the original supplemental plan's sign convention.

    NumPy's invalid infinity sum and competing NaN signs vary by CPU and
    ufunc implementation. Keep raw inputs, measured outputs and non-NaN
    predictions untouched. This convention only defines the offline plan.
    """
    word = predict_raw_row(row, model)
    if (word & 0x7fff) <= 0x7c00:
        return word
    if model == 'sum32-raw':
        # Opposite infinite partials in the chunk combiner generate +qNaN.
        return 0x7e00 if (word & 0x7fff) == 0x7e00 else word
    if model == 'paper-mac':
        return word
    operands = row[(row & 0x7fff) > 0x7c00]
    if not len(operands):
        return word & 0x7fff
    if len(operands) == 1:
        return word
    sign = int(operands[-1 if model == 'serial32' else 0]) & 0x8000
    return (word & 0x7fff) | sign


def frozen_manifest():
    """Freeze supplemental case IDs, input digests, controls, splits, and predictions."""
    split_audit = audit_split()
    entries = []
    # Compute model predictions once per unique vector (axes share identical 4 rows).
    row_preds = {}
    for name, kind, row in supplemental_vectors():
        lanes = np.zeros((2, 2, len(row)), '<u2')
        lanes[0, 0] = row
        lanes[0, 1] = _neg_words(row)
        lanes[1, 0, 0] = np.uint16(0x4200)
        lanes[1, 1, -1] = np.uint16(0xc700)
        preds = {}
        for model in MODELS:
            out = [_manifest_word(lanes[i // 2, i % 2], model) for i in range(4)]
            require(out[2:] == [0x4200, 0xc700], f'bad endpoint control for {name}/{model}')
            preds[model] = [f'{w:04x}' for w in out]
        lin0 = _finite_linear_prediction(lanes[0, 0])
        if lin0 is not None:
            lin1 = _finite_linear_prediction(lanes[0, 1])
            preds['linear'] = [f'{lin0:04x}', f'{lin1:04x}', '4200', 'c700']
        row_preds[name] = preds

    # Check pairwise separation on supplemental rows across the core models.
    sep = {}
    for a, b in combinations(MODELS, 2):
        diffs = sum(1 for p in row_preds.values() if p[a] != p[b])
        sep[f'{a}__vs__{b}'] = diffs
    # Every model pair must disagree on at least one supplemental case.
    for pair, count in sep.items():
        require(count > 0, f'unseparated reduction models: {pair}')

    h = sha256()
    for meta, x in supplemental_cases():
        preds = row_preds[meta['name']]
        rec = dict(**meta, fills=list(FILLS), controls=['4200', 'c700'], predictions=preds)
        entries.append(rec)
        h.update(json.dumps(rec, sort_keys=True).encode() + b'\n')

    return dict(
        schema=SCHEMA,
        batch='B-T3-reductions-supplemental',
        plan_sha256=h.hexdigest(),
        preserved_original_cases=split_audit['original_cases'],
        supplemental_cases=len(entries),
        unique_supplemental_vectors=len(row_preds),
        split_audit=split_audit,
        model_separation=sep,
        cases=entries,
    )


def summary():
    m = frozen_manifest()
    out = dict(m)
    out['cases'] = len(m['cases'])
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='emit all frozen case records')
    args = parser.parse_args()
    print(json.dumps(frozen_manifest() if args.full else summary(), indent=2))
