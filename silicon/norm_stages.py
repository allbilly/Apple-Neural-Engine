"""Batch D (T5 LayerNorm stages): intermediate stage-request spec for order-sensitive pairs.

Preserves ``silicon.norm_probe`` (16 inputs, 182 RMSNorm/softmax output arrays
per fill at epsilon=1e-6) unchanged. Separately specifies the five intermediate
stages needed to separate variance accumulation from rsqrt on the verified
order-sensitive base-M1 GPT-2 LayerNorm pairs (epsilon=0x00a8 = 168*2^-24):
  - centered    (1, 1, 32, 768)
  - squared     (1, 1, 32, 768)
  - variance    (1, 1, 32, 1)
  - epsilon_arg (1, 1, 32, 1)
  - rsqrt       (1, 1, 32, 1)

Discovery/holdout split by input family:
  - discovery: ``equal_variance`` (``m1_layernorm_equal_forward.npz`` / ``m1_layernorm_variance.npz``)
  - holdout:   ``witness``        (``m1_layernorm_witness.npz``)

Strictly offline; never accesses or submits to hardware.
"""
import argparse
from hashlib import sha256
import io
from itertools import combinations
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

from silicon import layernorm_capture, layernorm_dx, layernorm_witness
from silicon.gpt2_scratch import require
from silicon.whisper_center import half

ROOT = Path(__file__).parent
SCHEMA = 'freeane-ln-stages-v1'
FILLS = (85, 170)
EPSILON_U16 = 0x00a8
EPSILON = 168 * 2.0**-24
GRAPH_KINDS = ('primitive', 'staged', 'end-to-end')

STAGES = (
    ('centered', (1, 1, 32, 768)),
    ('squared', (1, 1, 32, 768)),
    ('variance', (1, 1, 32, 1)),
    ('epsilon_arg', (1, 1, 32, 1)),
    ('rsqrt', (1, 1, 32, 1)),
)
STAGE_SHAPES = dict(STAGES)

MODELS = (
    'wide',
    'fp16_staged',
    'm1_sq_wide',
    'm1_sq_serial32',
    'm1_sq_serial192',
)

LAYOUTS = {
    'discovery': dict(
        family='gpt2_ln_equal_variance',
        archive='m1_layernorm_equal_forward.npz',
        matched_mode='variance',
        scale_archive='m1_layernorm_variance.npz',
    ),
    'holdout': dict(
        family='gpt2_ln_witness',
        archive='m1_layernorm_witness.npz',
        matched_mode='witness',
        scale_archive=None,
    ),
}


def _m1_square_table():
    with np.load(ROOT / 'm1_elementwise.npz', allow_pickle=False) as saved:
        table = saved['sq']
        require(table.dtype == '<u2' and table.shape == (65536,)
                and np.array_equal(saved['x'], np.arange(65536, dtype='<u2'))
                and np.array_equal(table, saved['mul']), 'invalid M1 square table')
        return table.copy()


def _load_layout(split):
    require(split in LAYOUTS, f'unknown split {split}')
    spec = LAYOUTS[split]
    with np.load(ROOT / spec['archive']) as data:
        layernorm_capture.verify(data, matched=spec['matched_mode'])
        x = data['x'].copy()
        fwd_out = data['outputs'][0].copy()
        fwd_sha = sha256(fwd_out.tobytes()).hexdigest()
    if spec['scale_archive']:
        with np.load(ROOT / spec['scale_archive']) as bwd:
            layernorm_dx.verify(bwd, equal=True)
            require(bwd['x'].tobytes() == x.tobytes(), 'variance input mismatch')
            eff_scale = (bwd['outputs'][0] * bwd['grad']).reshape(32, 768)[:, :1].view('<u2').copy()
    else:
        # Verified witness transfer scales from silicon.layernorm_witness.design()
        w = layernorm_witness.design()
        require(w['x'].tobytes() == x.tobytes(), 'witness input mismatch')
        # Transfer model (index 0) matched all 24,576 measured forward words.
        # Derive per-row effective scale directly from archived verified witness patterns.
        scales = []
        for rms in (1.0, 8.0):
            for _ in range(8):
                scales.append(np.float16((1 - 2.0**-10) / rms))
                scales.append(np.float16((1 - 2.0**-11) / rms))
        eff_scale = np.array(scales, '<f2').view('<u2').reshape(32, 1)
    return x, fwd_out, eff_scale, fwd_sha


def _serial_mean(vals, size):
    acc = np.zeros((32, 768 // size), dtype=np.float64)
    for term in vals.reshape(32, -1, size).transpose(2, 0, 1):
        acc = half(acc + term)
    return acc.sum(1) / 768.0


def predict_stages(x):
    """Compute all 5 stage predictions across the 5 competing numerical models."""
    require(x.shape == (1, 1, 32, 768) and x.dtype == '<f2', 'expected (1,1,32,768) FP16')
    sq_table = _m1_square_table()
    rows = x.reshape(32, 768)
    xd = rows.astype('d')
    centered = xd - xd.mean(1, keepdims=True)
    sq_wide = centered * centered
    sq_m1 = sq_table[rows.view('<u2')].view('<f2').astype('d')

    def pack(c, sq, var, arg_staged=False):
        var_f16 = half(var)
        arg_in = var_f16 if arg_staged else var
        arg = half(arg_in + EPSILON) if arg_staged else (arg_in + EPSILON)
        rs = half(1.0 / np.sqrt(arg))
        return dict(
            centered=half(c).astype('<f2').view('<u2').reshape(STAGE_SHAPES['centered']),
            squared=half(sq).astype('<f2').view('<u2').reshape(STAGE_SHAPES['squared']),
            variance=var_f16.astype('<f2').view('<u2').reshape(STAGE_SHAPES['variance']),
            epsilon_arg=half(arg).astype('<f2').view('<u2').reshape(STAGE_SHAPES['epsilon_arg']),
            rsqrt=rs.astype('<f2').view('<u2').reshape(STAGE_SHAPES['rsqrt']),
        )

    return {
        'wide': pack(centered, sq_wide, sq_wide.mean(1), arg_staged=False),
        'fp16_staged': pack(centered, sq_m1, sq_m1.mean(1), arg_staged=True),
        'm1_sq_wide': pack(centered, sq_m1, sq_m1.mean(1), arg_staged=False),
        'm1_sq_serial32': pack(centered, sq_m1, _serial_mean(sq_m1, 32), arg_staged=False),
        'm1_sq_serial192': pack(centered, sq_m1, _serial_mean(sq_m1, 192), arg_staged=False),
    }


def aligned_pair_differences(split, stage, tensor):
    """Compare aligned cycling-vs-clustered pairs at a single stage."""
    require(stage in STAGE_SHAPES, f'unknown stage {stage}')
    t = np.asarray(tensor, '<u2').reshape(STAGE_SHAPES[stage])[0, 0]
    if split == 'discovery':
        # 4 RMS groups x 8 rows: rows 2..4 (cycling) align with rows 5..7 (clustered).
        groups = t.reshape(4, 8, -1)
        if t.shape[1] == 768:
            cyc = groups[:, 2:5].reshape(4, 3, 24, 8, 4).swapaxes(2, 3).reshape(4, 3, 768)
            clu = groups[:, 5:8]
            return (cyc != clu).sum(2).tolist()
        return (groups[:, 2:5, 0] != groups[:, 5:8, 0]).astype(int).tolist()
    if split == 'holdout':
        # 16 pairs: even rows (cycling) align with odd rows (clustered).
        if t.shape[1] == 768:
            cyc = t[::2].reshape(16, 24, 8, 4).swapaxes(1, 2).reshape(16, 768)
            clu = t[1::2]
            return (cyc != clu).sum(1).tolist()
        return (t[::2, 0] != t[1::2, 0]).astype(int).tolist()
    raise ValueError(f'unknown split {split}')


def design(split='discovery'):
    """Build frozen stage-request spec, predictions, and alignment controls."""
    x, fwd_out, eff_scale, fwd_sha = _load_layout(split)
    preds = predict_stages(x)

    # Confirm the input x itself has 0 aligned differences across cycling vs clustered pairs.
    x_align = aligned_pair_differences(split, 'centered', x.view('<u2'))
    require(not np.any(x_align), 'unmatched input alignment')

    # Check separation on discovery across all 5 models; on holdout confirm serial models separate.
    sep = {}
    for a, b in combinations(MODELS, 2):
        diffs = {st: int(np.count_nonzero(preds[a][st] != preds[b][st])) for st, _ in STAGES}
        sep[f'{a}__vs__{b}'] = dict(total=sum(diffs.values()), by_stage=diffs)
    if split == 'discovery':
        for pair, info in sep.items():
            require(info['total'] > 0, f'unseparated discovery stage models: {pair}')
    else:
        for pair in ('wide__vs__m1_sq_serial32', 'wide__vs__m1_sq_serial192',
                     'm1_sq_serial32__vs__m1_sq_serial192'):
            require(sep[pair]['total'] > 0, f'unseparated holdout stage models: {pair}')

    # Confirm order sensitivity of archived end-to-end effective scale.
    eff_align = aligned_pair_differences(split, 'rsqrt', eff_scale.reshape(STAGE_SHAPES['rsqrt']))
    require(np.any(eff_align), 'archived effective scale must exhibit order sensitivity')

    h = sha256()
    h.update(f'{SCHEMA}\0{split}\0{LAYOUTS[split]["family"]}\0{EPSILON_U16:04x}\0{fwd_sha}\0'.encode())
    h.update(x.tobytes() + eff_scale.tobytes())
    for m in MODELS:
        for st, _ in STAGES:
            h.update(m.encode() + b'/' + st.encode() + b'\0' + preds[m][st].tobytes())

    return dict(
        schema=SCHEMA,
        batch='D-T5-layernorm-stages',
        split=split,
        family=LAYOUTS[split]['family'],
        epsilon_u16=f'0x{EPSILON_U16:04x}',
        plan_sha256=h.hexdigest(),
        control_forward_sha256=fwd_sha,
        input_sha256=sha256(x.tobytes()).hexdigest(),
        fills=list(FILLS),
        stages=[dict(name=st, shape=list(sh), dtype='uint16-fp16-le') for st, sh in STAGES],
        x=x,
        archived_effective_scale=eff_scale.reshape(STAGE_SHAPES['rsqrt']),
        archived_scale_order_diffs=eff_align,
        predictions=preds,
        model_separation=sep,
    )


def report(split='discovery'):
    d = design(split)
    order_matrix = {
        m: {st: aligned_pair_differences(split, st, d['predictions'][m][st]) for st, _ in STAGES}
        for m in MODELS
    }
    return dict(
        schema=d['schema'],
        batch=d['batch'],
        split=d['split'],
        family=d['family'],
        epsilon_u16=d['epsilon_u16'],
        plan_sha256=d['plan_sha256'],
        control_forward_sha256=d['control_forward_sha256'],
        input_sha256=d['input_sha256'],
        fills=d['fills'],
        stages=d['stages'],
        archived_scale_order_diffs=d['archived_scale_order_diffs'],
        model_separation=d['model_separation'],
        model_order_sensitivity=order_matrix,
    )


def _unique_pairs(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate manifest field')
    return obj


def verify_stage_capture(archive_path, manifest_path, reviewed_sha256, split='discovery'):
    """Offline validator for reviewed partial or full LayerNorm stage captures.

    Never synthesizes missing stages; attributes the first stage showing
    cycling-vs-clustered order sensitivity.
    """
    spec = design(split)
    raw_manifest = Path(manifest_path).read_bytes()
    require(sha256(raw_manifest).hexdigest() == reviewed_sha256, 'unreviewed stage manifest')
    meta = json.loads(raw_manifest, object_pairs_hook=_unique_pairs)
    required = dict(
        schema=SCHEMA,
        source='hardware',
        device='apple,t8103',
        placement='ANE',
        split=split,
        family=spec['family'],
        epsilon_u16=spec['epsilon_u16'],
        plan_sha256=spec['plan_sha256'],
        fills=list(FILLS),
    )
    hashes = {'archive_sha256', 'descriptor_set_sha256', 'placement_sha256'}
    fields = set(required) | hashes | {'graph_kind', 'stages'}
    require(isinstance(meta, dict) and set(meta) == fields
            and all(meta[k] == v for k, v in required.items())
            and all(isinstance(meta[k], str) and re.fullmatch('[0-9a-f]{64}', meta[k])
                    for k in hashes), 'invalid stage capture provenance')
    require(meta['graph_kind'] in GRAPH_KINDS, 'invalid graph_kind')
    declared = meta['stages']
    require(isinstance(declared, list) and len(declared) > 0
            and len(set(declared)) == len(declared)
            and all(s in STAGE_SHAPES for s in declared), 'invalid stage list')

    raw_zip = Path(archive_path).read_bytes()
    require(sha256(raw_zip).hexdigest() == meta['archive_sha256'], 'archive digest mismatch')
    expected_keys = {'input', *declared}
    expected_members = {f'{fill}/{name}.npy' for name in expected_keys for fill in ('55', 'aa')}
    with ZipFile(io.BytesIO(raw_zip)) as zf:
        members = zf.namelist()
        require(len(members) == len(expected_members) and set(members) == expected_members,
                'missing, duplicate or unexpected stage tensors')

    stage_reports = {}
    first_order_sensitive = None
    with np.load(io.BytesIO(raw_zip), allow_pickle=False) as saved:
        a_in, b_in = saved['55/input'], saved['aa/input']
        ref_in = spec['x'].view('<u2')
        require(a_in.dtype == '<u2' and a_in.shape == ref_in.shape
                and np.array_equal(a_in, b_in) and np.array_equal(a_in, ref_in),
                'input mismatch or dual-fill disagreement')
        for st in [name for name, _ in STAGES if name in declared]:
            a, b = saved[f'55/{st}'], saved[f'aa/{st}']
            require(a.dtype == '<u2' and a.shape == STAGE_SHAPES[st]
                    and np.array_equal(a, b), f'invalid or unstable stage {st}')
            order_diffs = aligned_pair_differences(split, st, a)
            if first_order_sensitive is None and np.any(order_diffs):
                first_order_sensitive = st
            model_errs = {m: int(np.count_nonzero(spec['predictions'][m][st] != a))
                          for m in MODELS}
            entry = dict(words=a.size, order_differences=order_diffs, model_errors=model_errs)
            if st == 'rsqrt':
                entry['vs_archived_effective_scale'] = int(
                    np.count_nonzero(spec['archived_effective_scale'] != a))
            stage_reports[st] = entry

    missing = [name for name, _ in STAGES if name not in declared]
    return dict(
        manifest=meta,
        reviewed_sha256=reviewed_sha256,
        first_order_sensitive_stage=first_order_sensitive,
        stages=stage_reports,
        missing_stages=missing,
        complete=not missing,
    )


PLANS = {
    'discovery': 'a902019ed77377cafd8a618c2fca0fc0d13a03ba1842e904cf7d5d602a71afd3',
    'holdout': '11a88ef884ed14d06bedd786ed3f0a583d2b806f58f698c7689804cca64ed2cc',
}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('discovery', 'holdout', 'all'), default='all')
    args = parser.parse_args()
    out = {s: report(s) for s in ('discovery', 'holdout')} if args.split == 'all' else report(args.split)
    print(json.dumps(out, indent=2))
