"""Batch A (T5 affine): offline GPT-2 LayerNorm affine discriminator design.

Reuses verified base-M1 unit-gain, zero-bias forward captures as bitwise
controls and designs two independent 32x768 affine test layouts:
  - discovery: ``m1_layernorm_matched.npz`` (input family ``gpt2_ln_matched``)
  - holdout:   ``m1_layernorm_equal_forward.npz`` (input family ``gpt2_ln_equal_variance``)

No device access or submission occurs here.
"""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from silicon import layernorm_capture, layernorm_dx
from silicon.gpt2_scratch import require


ROOT = Path(__file__).parent
SHAPE = (1, 1, 32, 768)
PARAM_SHAPE = (1, 1, 1, 768)
FILLS = (85, 170)

PLANS = {
    'discovery': '3be46bafc887b6a7c934fb29af8940c2fc97efa92a2128dca8bea97aba419f21',
    'holdout': '81df99b2a401c3490bbda71d2a899335927d9377d97e3c53d32bd4dd6bc79d38',
}

BLOCKS = (
    ('identity_head', 0, 64),
    ('subnormal_gain', 64, 192),
    ('unrounded_folded', 192, 320),
    ('fusion_bias', 320, 480),
    ('cancellation_sz', 480, 608),
    ('stress', 608, 736),
    ('identity_tail', 736, 768),
)

MODELS = (
    'staged_extended_away',
    'staged_direct_away',
    'staged_direct_even',
    'staged_extended_even',
    'fma_direct_away',
    'fma_extended_away',
    'fma_direct_even',
    'unrounded_z_staged',
    'unrounded_z_fma',
    'folded_scale_away',
)

LAYOUTS = {
    'discovery': dict(
        family='gpt2_ln_matched',
        forward_archive='m1_layernorm_matched.npz',
        backward_archive='m1_layernorm_dx.npz',
        equal=False,
        seed=20261220,
    ),
    'holdout': dict(
        family='gpt2_ln_equal_variance',
        forward_archive='m1_layernorm_equal_forward.npz',
        backward_archive='m1_layernorm_variance.npz',
        equal=True,
        seed=20261221,
    ),
}


def round_fp16_away(x):
    """Exact binary64 -> FP16 ties away from zero, preserving signed zero."""
    x = np.asarray(x, dtype=np.float64)
    ax = np.abs(x)
    _, exp = np.frexp(ax)
    step = np.ldexp(1.0, np.maximum(-24, exp - 11))
    out = np.where(ax == 0.0, x, np.copysign(np.floor(ax / step + 0.5) * step, x))
    with np.errstate(over='ignore'):
        return out.astype('<f2')


def round_fp16_even(x):
    """Exact binary64 -> FP16 ties to even (IEEE 754), preserving signed zero."""
    with np.errstate(over='ignore'):
        return np.asarray(x, dtype=np.float64).astype('<f2')


def round_extended_away(x):
    """Round to 11 significant bits (ties away), then FP16 subnormal grid (ties away)."""
    x = np.asarray(x, dtype=np.float64)
    ax = np.abs(x)
    _, exp = np.frexp(ax)
    step11 = np.ldexp(1.0, exp - 11)
    r11 = np.where(ax == 0.0, x, np.copysign(np.floor(ax / step11 + 0.5) * step11, x))
    return round_fp16_away(r11)


def round_extended_even(x):
    """Round to 11 significant bits (ties to even), then FP16 subnormal grid (ties to even)."""
    x = np.asarray(x, dtype=np.float64)
    ax = np.abs(x)
    _, exp = np.frexp(ax)
    step11 = np.ldexp(1.0, exp - 11)
    r11 = np.where(ax == 0.0, x, np.copysign(np.rint(ax / step11) * step11, x))
    return round_fp16_even(r11)


def _add_fp16(a, b, rounder):
    return rounder(a.astype('d') + b.astype('d'))


def predict_models(x, scale, z_fp16, gain, bias):
    """Evaluate all candidate affine arithmetic models on (32, 768) inputs."""
    xd = x.astype('d')
    sd = scale.astype('d')
    zd = z_fp16.astype('d')
    gd = gain.astype('d')
    bd = bias.astype('d')
    z_exact = xd * sd
    sg = round_extended_away(sd * gd).astype('d')
    return {
        'staged_extended_away': _add_fp16(round_extended_away(zd * gd), bias, round_fp16_away),
        'staged_direct_away': _add_fp16(round_fp16_away(zd * gd), bias, round_fp16_away),
        'staged_direct_even': _add_fp16(round_fp16_even(zd * gd), bias, round_fp16_even),
        'staged_extended_even': _add_fp16(round_extended_even(zd * gd), bias, round_fp16_even),
        'fma_direct_away': round_fp16_away(zd * gd + bd),
        'fma_extended_away': round_extended_away(zd * gd + bd),
        'fma_direct_even': round_fp16_even(zd * gd + bd),
        'unrounded_z_staged': _add_fp16(round_extended_away(z_exact * gd), bias, round_fp16_away),
        'unrounded_z_fma': round_fp16_away(z_exact * gd + bd),
        'folded_scale_away': _add_fp16(round_extended_away(xd * sg), bias, round_fp16_away),
    }


def _load_controls(split):
    spec = LAYOUTS[split]
    fwd_path = ROOT / spec['forward_archive']
    bwd_path = ROOT / spec['backward_archive']
    with np.load(fwd_path) as fwd:
        layernorm_capture.verify(fwd, matched='variance' if spec['equal'] else True)
        x = fwd['x'].reshape(32, 768).copy()
        z_fp16 = fwd['outputs'][0].reshape(32, 768).copy()
        fwd_sha = sha256(fwd['outputs'][0].tobytes()).hexdigest()
    with np.load(bwd_path) as bwd:
        layernorm_dx.verify(bwd, equal=spec['equal'])
        require(bwd['x'].tobytes() == x.tobytes(), 'forward/backward input mismatch')
        scale = (bwd['outputs'][0] * bwd['grad']).reshape(32, 768)[:, :1].copy()
        bwd_sha = sha256(bwd['outputs'][0].tobytes()).hexdigest()
    return x, scale, z_fp16, fwd_sha, bwd_sha


def _f16(word):
    return np.uint16(word).view('<f2')


def _neg(word):
    return np.uint16(int(word) ^ 0x8000)


def _neighbors_u16(word):
    w = int(word) & 0x7fff
    lo = max(1, w - 1)
    hi = min(0x7bff, w + 1)
    return (np.uint16(lo), np.uint16(w), np.uint16(hi))


def _find_subnormal_gains(uz):
    """Select positive FP16 gains distinguishing direct vs extended and away vs even."""
    all_g = np.arange(1, 0x3c00, dtype='<u2')
    gd = all_g.view('<f2').astype('d')
    p = uz[:, None] * gd[None, :]
    da = round_fp16_away(p).view('<u2')
    de = round_fp16_even(p).view('<u2')
    ea = round_extended_away(p).view('<u2')
    ee = round_extended_even(p).view('<u2')

    def top_gains(mask, limit):
        scores = mask.sum(0)
        idx = np.flatnonzero(scores > 0)
        order = idx[np.lexsort((idx, -scores[idx]))]
        return [int(all_g[i]) for i in order[:limit]]

    # 1. Direct vs extended subnormal double-rounding (away)
    g_da_ea = top_gains(da != ea, 16)
    # 2. Ties-away vs ties-even on direct rounding
    g_da_de = top_gains(da != de, 16)
    # 3. Ties-away vs ties-even on extended rounding (disjoint from g_da_de where possible)
    g_ea_ee = top_gains((ea != ee) & (da == de), 12)
    # 4. Direct-even vs extended-even
    g_de_ee = top_gains((de != ee) & (da == ea), 8)
    # 5. Midpoint neighbor triplets around the strongest witnesses
    triplet_seeds = (g_da_ea[:4] + g_da_de[:4])
    return g_da_ea, g_da_de, g_ea_ee, g_de_ee, triplet_seeds


def _find_fma_extended_witnesses(uz, limit=12):
    """Find (g_u16, b_u16) pairs where fma_direct_away != fma_extended_away."""
    gs = np.arange(0x0400, 0x2000, dtype='<u2')
    gd = gs.view('<f2').astype('d')
    found = []
    seen = set()
    for zv in uz:
        p = zv * gd
        b0 = -round_fp16_away(p).astype('d')
        for k in (1, 2, 3, 5, 7, 15, 31):
            b = (b0 + k * 2.0**-24).astype('<f2')
            val = p + b.astype('d')
            da = round_fp16_away(val).view('<u2')
            ea = round_extended_away(val).view('<u2')
            idx = np.flatnonzero(da != ea)
            for i in idx[:2]:
                pair = (int(gs[i]), int(b[i].view('<u2')))
                if pair not in seen:
                    seen.add(pair)
                    found.append(pair)
                    if len(found) >= limit:
                        return found
    return found


def _find_add_midpoint_witnesses(uz, limit=16):
    """Find (g_u16, b_u16) pairs where product is exact and p + b hits an FP16 tie."""
    found = []
    seen = set()
    # Use exact power-of-two gains so z * g has zero multiplication rounding error.
    for g_u16 in (0x3c00, 0x3800, 0x3400, 0x3000, 0x4000):
        gd = float(_f16(g_u16))
        for zv in uz:
            p = zv * gd
            # Find exponent of p so half-ULP of bias = p -> ULP(bias) = 2*p -> bias ~ 2048*p.
            _, exp_p = np.frexp(abs(p))
            ulp_b = np.ldexp(1.0, exp_p)  # so 0.5 * ulp_b = 2^(exp_p - 1)
            # Only exact half-ULP when p == 0.5 * ulp_b, or scale bias so p is a half-ULP.
            # Instead, directly construct bias whose ULP is 2 * step_b where p = (2k+1) * (ulp_b/2).
            for shift in range(10, 14):
                base_b = np.ldexp(1.0, exp_p + shift)
                if base_b > 32768.0:
                    continue
                # Test even-significand bias (tie-to-even stays, tie-away rounds up)
                # and odd-significand bias (both round up, useful as neighbor control).
                for k in (0, 2, 4, 6):
                    b_cand = float(round_fp16_even(base_b + k * np.ldexp(1.0, exp_p + shift - 10)))
                    if not np.isfinite(b_cand) or b_cand > 65504.0:
                        continue
                    b_u16 = int(np.float16(b_cand).view('<u2'))
                    p_da = round_fp16_away(p)
                    p_de = round_fp16_even(p)
                    if int(p_da.view('<u2')) != int(p_de.view('<u2')):
                        continue
                    s_da = int(_add_fp16(p_da, _f16(b_u16), round_fp16_away).view('<u2'))
                    s_de = int(_add_fp16(p_de, _f16(b_u16), round_fp16_even).view('<u2'))
                    if s_da != s_de:
                        key = (g_u16, b_u16)
                        if key not in seen:
                            seen.add(key)
                            found.append(key)
                            if len(found) >= limit:
                                return found
    return found


def _find_fma_vs_staged_witnesses(uz, limit=32):
    """Find (g_u16, b_u16) pairs separating staged vs FMA and FMA away vs even."""
    gs = np.arange(0x2800, 0x4400, 7, dtype='<u2')
    gd = gs.view('<f2').astype('d')
    staged_vs_fma = []
    fma_away_vs_even = []
    seen = set()
    for zv in uz:
        p = zv * gd
        p_da = round_fp16_away(p)
        err = p - p_da.astype('d')
        # Catastrophic cancellation: bias = -p_da + small offset
        for shift_ulp in (0, 1, -1, 2, -2):
            b_u16 = (p_da.view('<u2').astype(np.int32) ^ 0x8000)
            mag = np.clip((b_u16 & 0x7fff) + shift_ulp, 0x0400, 0x7bff)
            b_adj = ((b_u16 & 0x8000) | mag).astype('<u2').view('<f2')
            bd = b_adj.astype('d')
            s_da = _add_fp16(p_da, b_adj, round_fp16_away).view('<u2')
            f_da = round_fp16_away(p + bd).view('<u2')
            f_de = round_fp16_even(p + bd).view('<u2')

            if len(staged_vs_fma) < limit:
                for i in np.flatnonzero((s_da != f_da) & (np.abs(err) > 0))[:3]:
                    key = (int(gs[i]), int(b_adj[i].view('<u2')))
                    if key not in seen:
                        seen.add(key)
                        staged_vs_fma.append(key)
                        if len(staged_vs_fma) >= limit:
                            break
            if len(fma_away_vs_even) < limit // 2:
                for i in np.flatnonzero(f_da != f_de)[:2]:
                    key = (int(gs[i]), int(b_adj[i].view('<u2')))
                    if key not in seen:
                        seen.add(key)
                        fma_away_vs_even.append(key)
                        if len(fma_away_vs_even) >= limit // 2:
                            break
    return staged_vs_fma, fma_away_vs_even


def _pack_channels(split, x, scale, z_fp16):
    """Build deterministic (768,) FP16 gain and bias vectors covering all blocks."""
    spec = LAYOUTS[split]
    rng = np.random.default_rng(spec['seed'])
    gain = np.full(768, 0x3c00, dtype='<u2')
    bias = np.zeros(768, dtype='<u2')

    # Pick representative unique positive |z| values present in this layout.
    nz = np.unique(np.abs(z_fp16[z_fp16 != 0]))
    if len(nz) > 24:
        pick = np.linspace(0, len(nz) - 1, 24, dtype=int)
        uz = nz[pick].astype('d')
    else:
        uz = nz.astype('d')

    def place_pairs(start, end, pairs):
        pos = start
        for g_u16, b_u16 in pairs:
            if pos >= end:
                break
            gain[pos] = np.uint16(g_u16)
            bias[pos] = np.uint16(b_u16)
            pos += 1
        require(pos == end, f'underfilled block [{start}:{end}] at {pos}')

    # Block 0 (0..64): Identity controls (+1.0, +0.0) — already initialized.

    # Block 1 (64..192, 128 channels): Pure-gain subnormal & midpoint rounding (bias = +0.0).
    g_da_ea, g_da_de, g_ea_ee, g_de_ee, triplet_seeds = _find_subnormal_gains(uz)
    b1 = []
    # Pair every gain with its negative mirror for both signs.
    for pool in (g_da_ea[:16], g_da_de[:14], g_ea_ee[:10], g_de_ee[:8]):
        for g in pool:
            b1.append((g, 0x0000))
            b1.append((_neg(g), 0x0000))
    # Midpoint neighbor triplets (g-1, g, g+1) in both signs.
    for seed_g in triplet_seeds[:5]:
        for nb in _neighbors_u16(seed_g):
            b1.append((int(nb), 0x0000))
            b1.append((_neg(nb), 0x0000))
    # Subnormal-output tiny gains & exact powers of 2 to anchor scale.
    for g in (0x0001, 0x0002, 0x0003, 0x0005, 0x01ff, 0x0200, 0x0201, 0x03ff, 0x0400, 0x0401):
        b1.append((g, 0x0000))
        b1.append((_neg(g), 0x0000))
    place_channels_b1 = b1[:128]
    place_pairs(64, 192, place_channels_b1)

    # Block 2 (192..320, 128 channels): Unrounded-z and folded-(s*gain) probes.
    # Keep max |s * gain| < 65504 (max s ~ 316 -> max |gain| <= 128).
    max_s = float(np.max(np.abs(scale.astype('d'))))
    max_gain_cap = min(128.0, 48000.0 / max(max_s, 1.0))
    b2 = []
    # Non-power-of-two gains across decades (both signs, bias = 0 and small nonzero bias).
    anchor_gains = [
        0x0403, 0x0615, 0x0993, 0x0c7d, 0x1005, 0x1555, 0x1999, 0x1e67,
        0x2223, 0x2667, 0x2aa9, 0x2e65, 0x3199, 0x3555, 0x3801, 0x3999,
        0x3b33, 0x3bff, 0x3c01, 0x3d99, 0x3f33, 0x4199, 0x4401, 0x4667,
        0x4801, 0x4a67, 0x4c01, 0x4e67, 0x5001, 0x5267, 0x5401, 0x5667,
    ]
    safe_gains = [g for g in anchor_gains if float(_f16(g)) <= max_gain_cap]
    for g in safe_gains:
        b2.append((g, 0x0000))
        b2.append((_neg(g), 0x0000))
    # Fill remaining with moderate gains + offsetting biases to separate unrounded_z_staged vs unrounded_z_fma.
    for g in safe_gains:
        for b_hex in (0xbc00, 0x3c00):
            b2.append((g, b_hex))
            b2.append((_neg(g), int(_neg(b_hex))))
    place_pairs(192, 320, b2[:128])

    # Block 3 (320..480, 160 channels): Product+bias fusion & single-rounding vs two-step.
    fma_ext = _find_fma_extended_witnesses(uz, limit=12)
    staged_vs_fma, fma_ae = _find_fma_vs_staged_witnesses(uz, limit=32)
    add_mid = _find_add_midpoint_witnesses(uz, limit=16)
    b3 = []
    # 3a. Subnormal FMA double-rounding witnesses (both signs + bias neighbors)
    for g, b in fma_ext[:10]:
        b3.append((g, b))
        b3.append((_neg(g), _neg(b)))
    for g, b in fma_ext[:4]:
        for nb in _neighbors_u16(b):
            signed_nb = (int(b) & 0x8000) | int(nb)
            b3.append((g, signed_nb))
            b3.append((_neg(g), _neg(signed_nb)))
    # 3b. Staged vs FMA cancellation witnesses (both signs)
    for g, b in staged_vs_fma[:24]:
        b3.append((g, b))
        b3.append((_neg(g), _neg(b)))
    # 3c. FMA ties-away vs ties-even witnesses
    for g, b in fma_ae[:14]:
        b3.append((g, b))
        b3.append((_neg(g), _neg(b)))
    # 3d. Pure addition midpoint witnesses (product exact, bias addition tie)
    for g, b in add_mid[:10]:
        b3.append((g, b))
        b3.append((_neg(g), _neg(b)))
    # 3e. Midpoint neighbor triplets on bias for strongest staged-vs-FMA pairs
    for g, b in staged_vs_fma[:8]:
        for nb in _neighbors_u16(b):
            signed_nb = (int(b) & 0x8000) | int(nb)
            b3.append((g, signed_nb))
            b3.append((_neg(g), _neg(signed_nb)))
    place_pairs(320, 480, b3[:160])

    # Block 4 (480..608, 128 channels): Exact cancellation & signed-zero probes.
    b4 = []
    # Exact signed-zero / bias passthrough controls
    sz_controls = [
        (0x3c00, 0x8000),  # +1 * z + (-0.0)
        (0xbc00, 0x0000),  # -1 * z + (+0.0)
        (0xbc00, 0x8000),  # -1 * z + (-0.0)
        (0x0000, 0x0000),  # +0 * z + (+0.0)
        (0x0000, 0x8000),  # +0 * z + (-0.0)
        (0x8000, 0x0000),  # -0 * z + (+0.0)
        (0x8000, 0x8000),  # -0 * z + (-0.0)
        (0x0000, 0x0001),  # +0 * z + min subnormal
        (0x0000, 0x8001),  # +0 * z - min subnormal
        (0x0000, 0x03ff),  # +0 * z + max subnormal
        (0x0000, 0x83ff),  # +0 * z - max subnormal
        (0x0000, 0x0400),  # +0 * z + min normal
    ]
    b4.extend(sz_controls)
    # Exact cancellation pairs against observed |z| values (and ±1 ULP neighbors)
    z_words = [int(np.float16(v).view('<u2')) for v in uz]
    for zw in z_words[:14]:
        # gain=+1, bias=-|z| and gain=-1, bias=+|z| and opposite signs
        b4.append((0x3c00, _neg(zw)))
        b4.append((0x3c00, zw))
        b4.append((0xbc00, zw))
        b4.append((0xbc00, _neg(zw)))
        # Exact cancellation at half and double gain
        half_z = int(round_fp16_away(0.5 * float(_f16(zw))).view('<u2'))
        b4.append((0x3800, _neg(half_z)))
        b4.append((0xb800, half_z))
        # Near-cancellation (±1 ULP around exact cancellation, both signs)
        for nb in _neighbors_u16(zw):
            if int(nb) != zw:
                b4.append((0x3c00, _neg(nb)))
                b4.append((0xbc00, int(nb)))
    place_pairs(480, 608, b4[:128])

    # Block 5 (608..736, 128 channels): Seeded diverse stress pairs (strictly finite).
    # Sample gains in [2^-18, min(16, max_gain_cap)] and biases in [-8, 8], mirrored by sign.
    low_gains = rng.integers(0x0040, 0x4c00, size=64, dtype=np.uint16)
    low_biases = rng.integers(0x0001, 0x4800, size=64, dtype=np.uint16)
    b_signs = rng.choice([0x0000, 0x8000], size=64).astype(np.uint16)
    b5 = []
    for g, b, sgn in zip(low_gains, low_biases, b_signs):
        g_pos = int(g)
        b_val = int(b) | int(sgn)
        b5.append((g_pos, b_val))
        b5.append((_neg(g_pos), _neg(b_val)))
    place_pairs(608, 736, b5[:128])

    # Block 6 (736..768): Tail identity controls (+1.0, +0.0) — already initialized.
    return gain.view('<f2').reshape(PARAM_SHAPE), bias.view('<f2').reshape(PARAM_SHAPE)


def design(split='discovery'):
    """Construct frozen affine inputs, controls, and candidate predictions."""
    require(split in LAYOUTS, f'unknown split {split}')
    spec = LAYOUTS[split]
    x, scale, z_fp16, fwd_sha, bwd_sha = _load_controls(split)
    gain, bias = _pack_channels(split, x, scale, z_fp16)

    preds = predict_models(x, scale, z_fp16, gain.reshape(1, 768), bias.reshape(1, 768))
    names = np.array(MODELS)
    predicted = np.stack([preds[m] for m in MODELS])

    # Strict pre-replay invariants
    require(np.isfinite(x).all() and np.isfinite(gain).all() and np.isfinite(bias).all(),
            'nonfinite affine input')
    require(np.isfinite(predicted).all(), 'nonfinite affine prediction')

    # Identity channels (0..64 and 736..768) must be exact (+1.0, +0.0) and match archive bitwise.
    g_u16 = gain.reshape(768).view('<u2')
    b_u16 = bias.reshape(768).view('<u2')
    id_mask = np.zeros(768, dtype=bool)
    id_mask[:64] = True
    id_mask[736:] = True
    require(np.all(g_u16[id_mask] == 0x3c00) and np.all(b_u16[id_mask] == 0x0000),
            'corrupted identity controls')
    z_u16 = z_fp16.view('<u2')
    for idx, name in enumerate(MODELS):
        require(np.array_equal(predicted[idx][:, id_mask].view('<u2'), z_u16[:, id_mask]),
                f'identity control mismatch for {name}')

    # Every pair of candidate models must differ before replay.
    pred_u16 = predicted.view('<u2')
    for i, j in combinations(range(len(MODELS)), 2):
        diffs = int(np.count_nonzero(pred_u16[i] != pred_u16[j]))
        require(diffs >= 8, f'insufficient separation ({diffs}) between {MODELS[i]} and {MODELS[j]}')

    # Verify both signs of gain and bias are present.
    require((g_u16 & 0x8000).any() and (~(g_u16 & 0x8000).astype(bool)).any(), 'missing gain signs')
    require((b_u16 & 0x8000).any() and ((b_u16 & 0x7fff) > 0).any(), 'missing bias signs')

    return dict(
        split=np.array(split),
        family=np.array(spec['family']),
        control_forward_sha256=np.array(fwd_sha),
        control_backward_sha256=np.array(bwd_sha),
        x=x.reshape(SHAPE),
        scale=scale,
        control_z=z_fp16.reshape(SHAPE),
        gain=gain,
        bias=bias,
        names=names,
        predicted=predicted,
    )


def fingerprint(data):
    """Deterministic SHA-256 over frozen case metadata, inputs, controls, and predictions."""
    keys = ('split', 'family', 'control_forward_sha256', 'control_backward_sha256',
            'x', 'scale', 'control_z', 'gain', 'bias', 'names', 'predicted')
    h = sha256()
    for key in keys:
        arr = np.asarray(data[key])
        h.update(key.encode() + b'\0' + str(arr.dtype).encode() + b'\0' +
                 repr(arr.shape).encode() + b'\0' + arr.tobytes())
    return h.hexdigest()


def separation_matrix(data):
    """Pairwise bitwise disagreement counts across all candidate models."""
    names = data['names'].tolist()
    pred = data['predicted'].view('<u2')
    pairs = {}
    min_diff = None
    for i, j in combinations(range(len(names)), 2):
        count = int(np.count_nonzero(pred[i] != pred[j]))
        pairs[f'{names[i]}__vs__{names[j]}'] = count
        if min_diff is None or count < min_diff:
            min_diff = count
    return dict(models=names, pair_count=len(pairs), min_pair_differences=min_diff, pairs=pairs)


def report(split='discovery'):
    data = design(split)
    sep = separation_matrix(data)
    g_u16 = data['gain'].reshape(768).view('<u2')
    b_u16 = data['bias'].reshape(768).view('<u2')
    return dict(
        batch='A-T5-affine',
        split=split,
        family=str(data['family']),
        plan_sha256=fingerprint(data),
        shape=list(SHAPE),
        param_shape=list(PARAM_SHAPE),
        control_forward_sha256=str(data['control_forward_sha256']),
        control_backward_sha256=str(data['control_backward_sha256']),
        identity_control_channels=96,
        identity_control_words=96 * 32,
        negative_gains=int(np.count_nonzero(g_u16 & 0x8000)),
        negative_biases=int(np.count_nonzero(b_u16 & 0x8000)),
        blocks=[dict(name=n, start=s, end=e, channels=e - s) for n, s, e in BLOCKS],
        separation=sep,
    )


def verify_capture(capture_data, split='discovery'):
    """Offline verifier for future Phase-2 dual-fill T8103 affine captures."""
    expected = design(split)
    require(str(capture_data['plan_sha256']) == fingerprint(expected), 'plan mismatch')
    require(all(str(capture_data[k]) == v for k, v in layernorm_capture.META.items())
            and np.array_equal(capture_data['fills'], FILLS), 'provenance')
    for key in ('x', 'gain', 'bias'):
        require(capture_data[key].dtype == expected[key].dtype
                and capture_data[key].shape == expected[key].shape
                and capture_data[key].tobytes() == expected[key].tobytes(), key)
    pair = capture_data['outputs']
    require(pair.shape == (2, *SHAPE) and pair.dtype == '<f2'
            and pair[0].tobytes() == pair[1].tobytes()
            and np.isfinite(pair).all(), 'invalid dual-fill output')

    actual = pair[0].reshape(32, 768).view('<u2')
    ctrl = expected['control_z'].reshape(32, 768).view('<u2')
    id_err = int(np.count_nonzero(actual[:, :64] != ctrl[:, :64]) +
                 np.count_nonzero(actual[:, 736:] != ctrl[:, 736:]))
    require(id_err == 0, f'identity control mismatch: {id_err} words')

    pred = expected['predicted'].view('<u2')
    names = expected['names'].tolist()
    total_errors = {name: int(np.count_nonzero(pred[i] != actual))
                    for i, name in enumerate(names)}
    by_block = {}
    for bname, start, end in BLOCKS:
        by_block[bname] = {name: int(np.count_nonzero(pred[i, :, start:end] != actual[:, start:end]))
                           for i, name in enumerate(names)}
    return dict(
        split=split,
        family=str(expected['family']),
        plan_sha256=fingerprint(expected),
        output_sha256=sha256(pair[0].tobytes()).hexdigest(),
        words=actual.size,
        identity_control_errors=id_err,
        errors=total_errors,
        by_block=by_block,
        exact=[name for name, errs in total_errors.items() if errs == 0],
    )


def staged_extended_away_poszero(z_fp16, gain, bias):
    """Measured base-M1 GPT-2 LayerNorm affine rule (0 errors on Discovery & Holdout).

    p = round_fp16_away(round_11bit_away(z_fp16 * gain))
    y = round_fp16_away(p + bias)
    y = +0.0 if y == -0.0
    """
    p = round_extended_away(z_fp16.astype('d') * gain.astype('d'))
    out = round_fp16_away(p.astype('d') + bias.astype('d')).view('<u2').copy()
    out[out == 0x8000] = 0x0000
    return out


def export_hex(capture_path, out_path, split):
    """Export (z, gain, bias, actual_m1) FP16 word tuples for Verilator replay."""
    expected = design(split)
    with np.load(capture_path) as cap:
        verify_capture(cap, split=split)
        actual = cap['outputs'][0].reshape(32, 768).view('<u2')
    z = expected['control_z'].reshape(32, 768).view('<u2')
    g = np.broadcast_to(expected['gain'].reshape(1, 768).view('<u2'), (32, 768))
    b = np.broadcast_to(expected['bias'].reshape(1, 768).view('<u2'), (32, 768))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('w') as f:
        for r in range(32):
            for c in range(768):
                f.write(f'{int(z[r, c]):04x}{int(g[r, c]):04x}{int(b[r, c]):04x}{int(actual[r, c]):04x}\n')
    return 32 * 768


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('discovery', 'holdout', 'all'), default='all')
    parser.add_argument('--hex', nargs=2, metavar=('CAPTURE_NPZ', 'OUT_HEX'),
                        help='export verified capture tuples for Verilator replay')
    args = parser.parse_args()
    if args.hex:
        if args.split == 'all':
            parser.error('--hex requires --split discovery or --split holdout')
        count = export_hex(args.hex[0], args.hex[1], args.split)
        print(f'exported {count} affine vectors ({args.split}) to {args.hex[1]}')
    elif args.split == 'all':
        out = {s: report(s) for s in ('discovery', 'holdout')}
        print(json.dumps(out, indent=2))
    else:
        print(json.dumps(report(args.split), indent=2))
