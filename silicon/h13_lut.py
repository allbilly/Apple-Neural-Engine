"""Unified base-M1 H13 33-knot nonlinear LUT model and GPT-2 tanh-GELU replay.

Exact hardware rules verified bitwise against physical base-M1 captures:
  - Standalone sigmoid (65,536/65,536 exact against ``m1_activations.npz``)
  - GPT-2 tanh-GELU    (98,304/98,304 exact against ``m1_gpt2_epilogues.npz``)
  - GPT-2 softmax exp2 (33-knot 2^f table on [0, 1], step 2^-5)

Core H13 LUT arithmetic:
  1. Clamp exp==31 to y_lo (negative) or y_hi (positive); clamp x<=x_lo / x>=x_hi.
  2. Linear tails on (x_lo, x_knot_lo] and [x_knot_hi, x_hi) compute
     round_fp16_ties_away(round_11bit_ties_away(x * slope) + intercept).
  3. Interior intervals index outward from zero (u = |x| * 2^shift), compute
     dy = round_fp16_ties_away(k1 - k0),
     delta = round_11bit_ties_away(frac * dy) (no subnormal truncation),
     y = round_fp16_ties_away(k0 + delta).

Strictly offline; never accesses or submits to hardware.
"""
import argparse
import json
from pathlib import Path
import struct

import numpy as np

from silicon.gpt2_scratch import require
from silicon.layernorm_affine import round_extended_away, round_fp16_away

ROOT = Path(__file__).parent

# Exact 42-halfword H13 LUT payloads from reviewed base-M1 descriptors:
# [0:2]=x_lo,x_hi; [2:4]=y_lo,y_hi; [4:37]=33 knots; [37:41]=s_lo,b_lo,s_hi,b_hi; [41]=shift
SIGMOID_WORDS_U32 = (
    0x4829c8f8, 0x3c000000,
    0x10870d7f, 0x16261377, 0x1c2b1910, 0x21a01eda, 0x2781249b,
    0x2cdb2a12, 0x31d62fa1, 0x360a344e, 0x38fb3800, 0x3a8a39d9,
    0x3b653b0c, 0x3bc43b9f, 0x3be93bdb, 0x3bf83bf2, 0x3bfd3bfb,
    0x3bff3bfe, 0x09ac3bff, 0x163e170c, 0x00013be6,
)
SIGMOID_LUT = np.frombuffer(struct.pack('<21I', *SIGMOID_WORDS_U32), '<u2')

TANH_LUT = np.array([
    0x0000, 0x4400, 0x0000, 0x3c00,
    0x0000, 0x2ff5, 0x33d6, 0x35bc, 0x3765, 0x3870, 0x3915, 0x39a2,
    0x3a18, 0x3a79, 0x3ac9, 0x3b0a, 0x3b3e, 0x3b67, 0x3b88, 0x3ba2,
    0x3bb6, 0x3bc6, 0x3bd3, 0x3bdd, 0x3be5, 0x3beb, 0x3bef, 0x3bf3,
    0x3bf6, 0x3bf8, 0x3bfa, 0x3bfb, 0x3bfc, 0x3bfd, 0x3bfe, 0x3bfe,
    0x3bff, 0x0000, 0x0000, 0x0000, 0x3c00, 0x0003,
], dtype='<u2')

EXP2_LUT = np.array([
    0xce40, 0x4c00, 0x0000, 0x7c00,
    0x3c00, 0x3c16, 0x3c2d, 0x3c45, 0x3c5d, 0x3c75, 0x3c8e, 0x3ca8,
    0x3cc2, 0x3cdc, 0x3cf8, 0x3d14, 0x3d30, 0x3d4d, 0x3d6b, 0x3d89,
    0x3da8, 0x3dc8, 0x3de8, 0x3e09, 0x3e2b, 0x3e4e, 0x3e71, 0x3e95,
    0x3eba, 0x3ee0, 0x3f06, 0x3f2e, 0x3f56, 0x3f7f, 0x3fa9, 0x3fd4,
    0x4000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0005,
], dtype='<u2')


def round_11bit_away(x):
    """Round to 11 significant bits (ties away) without subnormal truncation."""
    x = np.asarray(x, dtype=np.float64)
    ax = np.abs(x)
    _, exp = np.frexp(ax)
    step = np.ldexp(1.0, exp - 11)
    return np.where(ax == 0.0, x, np.copysign(np.floor(ax / step + 0.5) * step, x))


def _mul_ext_away(a, b):
    return round_extended_away(a.astype('d') * b.astype('d'))


def _add_fp16_poszero(a, b):
    out = round_fp16_away(a.astype('d') + b.astype('d')).view('<u2').copy()
    out[out == 0x8000] = 0x0000
    return out.view('<f2')


def h13_sigmoid(words):
    """Exact base-M1 standalone sigmoid over raw uint16 FP16 words."""
    u16 = np.asarray(words, '<u2')
    flat = u16.ravel()
    x_lo, x_hi = SIGMOID_LUT[0:2].view('<f2').astype('d')
    y_lo, y_hi = int(SIGMOID_LUT[2]), int(SIGMOID_LUT[3])
    knots = SIGMOID_LUT[4:37].view('<f2').astype('d')
    s_lo, b_lo, s_hi, b_hi = SIGMOID_LUT[37:41].view('<f2').astype('d')

    sign = (flat >> 15) & 1
    exp31 = (flat & 0x7c00) == 0x7c00
    xv = np.where(exp31, 0, flat).astype('<u2').view('<f2').astype('d')

    out = np.empty_like(flat)
    clamp_lo = exp31 & (sign == 1) | (~exp31 & (xv <= x_lo))
    clamp_hi = exp31 & (sign == 0) | (~exp31 & (xv >= x_hi))
    ltail = ~exp31 & (xv > x_lo) & (xv <= -8.0)
    rtail = ~exp31 & (xv >= 8.0) & (xv < x_hi)
    mid = ~(clamp_lo | clamp_hi | ltail | rtail)

    out[clamp_lo] = y_lo
    out[clamp_hi] = y_hi
    if ltail.any():
        out[ltail] = round_fp16_away(round_11bit_away(xv[ltail] * s_lo) + b_lo).view('<u2')
    if rtail.any():
        out[rtail] = round_fp16_away(round_11bit_away(xv[rtail] * s_hi) + b_hi).view('<u2')
    if mid.any():
        xm = xv[mid]
        u = np.abs(xm) * 2.0
        seg = np.floor(u).astype(np.int32)
        frac = u - seg
        neg = xm < 0.0
        k0 = np.where(neg, knots[16 - seg], knots[16 + seg])
        k1 = np.where(neg, knots[15 - seg], knots[17 + seg])
        dy = round_fp16_away(k1 - k0).astype('d')
        delta = round_11bit_away(frac * dy)
        out[mid] = round_fp16_away(k0 + delta).view('<u2')
    return out.reshape(u16.shape)


def h13_tanh(words):
    """Exact base-M1 odd-symmetric [0, 4] 33-knot tanh LUT over raw uint16 FP16 words."""
    u16 = np.asarray(words, '<u2')
    flat = u16.ravel()
    knots = TANH_LUT[4:37].view('<f2').astype('d')

    sign = (flat & 0x8000).astype('<u2')
    exp31 = (flat & 0x7c00) == 0x7c00
    ax = np.where(exp31, 0, flat & 0x7fff).astype('<u2').view('<f2').astype('d')

    out = np.empty_like(flat)
    sat = exp31 | (ax >= 4.0)
    mid = ~sat
    out[sat] = 0x3c00
    if mid.any():
        u = ax[mid] * 8.0
        seg = np.floor(u).astype(np.int32)
        frac = u - seg
        k0 = knots[seg]
        k1 = knots[seg + 1]
        dy = round_fp16_away(k1 - k0).astype('d')
        delta = round_11bit_away(frac * dy)
        out[mid] = round_fp16_away(k0 + delta).view('<u2')
    out = np.where(out == 0, np.uint16(0), out | sign)
    return out.reshape(u16.shape)


def h13_exp2(words):
    """Base-M1 33-knot 2^x LUT on [-25, 16] over raw uint16 FP16 words."""
    u16 = np.asarray(words, '<u2')
    flat = u16.ravel()
    knots = EXP2_LUT[4:37].view('<f2').astype('d')

    sign = (flat >> 15) & 1
    exp31 = (flat & 0x7c00) == 0x7c00
    xv = np.where(exp31, 0, flat).astype('<u2').view('<f2').astype('d')

    out = np.empty_like(flat)
    clamp_lo = (exp31 & (sign == 1)) | (~exp31 & (xv <= -25.0))
    clamp_hi = (exp31 & (sign == 0)) | (~exp31 & (xv >= 16.0))
    mid = ~(clamp_lo | clamp_hi)
    out[clamp_lo] = 0x0000
    out[clamp_hi] = 0x7c00
    if mid.any():
        xm = xv[mid]
        k = np.floor(xm).astype(np.int32)
        u = (xm - k) * 32.0
        seg = np.minimum(31, np.floor(u).astype(np.int32))
        frac = u - seg
        k0 = knots[seg]
        k1 = knots[seg + 1]
        dy = round_fp16_away(k1 - k0).astype('d')
        delta = round_11bit_away(frac * dy)
        m = round_fp16_away(k0 + delta).astype('d')
        out[mid] = round_fp16_away(np.ldexp(m, k)).view('<u2')
    return out.reshape(u16.shape)


def gpt2_gelu(words):
    """Exact 6-task base-M1 GPT-2 tanh-GELU chain (gelu_32_3072_forward)."""
    x = np.asarray(words, '<u2').view('<f2')
    k4 = np.uint16(0x29b9).view('<f2')
    k6 = np.uint16(0x3a62).view('<f2')
    one = np.uint16(0x3c00).view('<f2')
    half_c = np.uint16(0x3800).view('<f2')

    t2 = _mul_ext_away(x, x)
    t4 = _mul_ext_away(_mul_ext_away(t2, k4), x)
    t6 = _mul_ext_away(_add_fp16_poszero(x, t4), k6)
    t7 = h13_tanh(t6.view('<u2')).view('<f2')
    t8 = _add_fp16_poszero(t7, one)
    t10 = _mul_ext_away(_mul_ext_away(x, half_c), t8).view('<u2').copy()
    t10[t10 == 0x8000] = 0x0000
    return t10


def verify_all():
    """Verify 0/65,536 sigmoid errors and 0/98,304 GPT-2 tanh-GELU errors."""
    with np.load(ROOT / 'm1_activations.npz') as act:
        x_sig = act['x']
        y_sig = act['sigmoid']
        sig_err = int(np.count_nonzero(h13_sigmoid(x_sig) != y_sig))
    with np.load(ROOT / 'm1_gpt2_epilogues.npz') as epi:
        x_gelu = epi['gelu_32_3072_forward_x0']
        y_gelu = epi['gelu_32_3072_forward'][0]
        gelu_err = int(np.count_nonzero(gpt2_gelu(x_gelu) != y_gelu))
    require(sig_err == 0 and gelu_err == 0, f'LUT mismatch: sig={sig_err}, gelu={gelu_err}')
    return dict(
        sigmoid_words=int(y_sig.size),
        sigmoid_errors=sig_err,
        gpt2_gelu_words=int(y_gelu.size),
        gpt2_gelu_errors=gelu_err,
    )


def export_gelu_hex(out_path):
    """Export all 98,304 verified M1 GPT-2 tanh-GELU (x, y) pairs for Verilator."""
    with np.load(ROOT / 'm1_gpt2_epilogues.npz') as epi:
        x = epi['gelu_32_3072_forward_x0'].ravel()
        y = epi['gelu_32_3072_forward'][0].ravel()
        require(np.array_equal(epi['gelu_32_3072_forward'][0], epi['gelu_32_3072_forward'][1]),
                'dual-fill mismatch')
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('w') as f:
        for xv, yv in zip(x, y):
            f.write(f'{int(xv):04x}{int(yv):04x}\n')
    return int(y.size)


def analyze_gpt2_softmax():
    """Replay GPT-2 softmax_12_32_forward with h13_exp2 + sum32 and isolate per-row rcp."""
    from silicon import sum32 as sum32_mod
    with np.load(ROOT / 'm1_gpt2_epilogues.npz') as d:
        x0 = d['softmax_12_32_forward_x0'].view('<f2')
        x1 = d['softmax_12_32_forward_x1'].view('<f2')
        actual = d['softmax_12_32_forward'][0]
        require(np.array_equal(d['softmax_12_32_forward'][0], d['softmax_12_32_forward'][1]),
                'softmax dual-fill mismatch')

    t3 = _add_fp16_poszero(_mul_ext_away(x0, np.uint16(0x3000).view('<f2')), x1)
    mx = t3.max(axis=-1, keepdims=True)
    shifted = _mul_ext_away(_add_fp16_poszero(t3, -mx), np.uint16(0x3dc5).view('<f2'))
    e = h13_exp2(shifted.view('<u2')).view('<f2')

    # Flat rows of 32 elements across all 12 heads * 32 queries = 384 rows.
    e_rows = e.reshape(384, 32)
    a_rows = actual.reshape(384, 32)
    s32 = sum32_mod.predict(e_rows.T)  # (384,) FP16
    inv_exact = round_fp16_away(1.0 / s32.astype('d')).view('<u2')

    exact_rows = 0
    exact_words = 0
    inv_per_row = np.empty(384, dtype='<u2')
    ulp_offsets = {}
    for r in range(384):
        guess = int(inv_exact[r])
        pred_guess = _mul_ext_away(e_rows[r], np.uint16(guess).view('<f2')).view('<u2')
        matches_guess = int(np.count_nonzero(pred_guess == a_rows[r]))
        exact_words += matches_guess
        if matches_guess == 32:
            exact_rows += 1
            inv_per_row[r] = guess
            continue
        found = [
            (delta, guess + delta)
            for delta in range(-4, 5)
            if np.array_equal(_mul_ext_away(e_rows[r], np.uint16(guess + delta).view('<f2')).view('<u2'),
                              a_rows[r])
        ]
        require(len(found) == 1, f'missing or ambiguous reciprocal for softmax row {r}: {found}')
        delta, m1_inv = found[0]
        inv_per_row[r] = m1_inv
        ulp_offsets[r] = delta

    return dict(
        shifted=shifted.view('<u2'),
        inv_per_row=inv_per_row,
        actual=actual,
        total_rows=384,
        exact_rows_with_exact_rcp=exact_rows,
        exact_words_with_exact_rcp=exact_words,
        total_words=int(actual.size),
        rcp_ulp_offset_rows=len(ulp_offsets),
        rcp_ulp_offset_unique=sorted(set(ulp_offsets.values())),
    )


def export_exp2_hex(out_path):
    """Export all 65,536 raw FP16 outputs of h13_exp2 for Verilator replay."""
    x = np.arange(65536, dtype='<u2')
    y = h13_exp2(x)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_path, y, fmt='%04x')
    return int(y.size)


def export_softmax_hex(out_path):
    """Export 12,288 (shifted, m1_inv, actual) GPT-2 softmax tuples for Verilator replay."""
    info = analyze_gpt2_softmax()
    require(info['exact_rows_with_exact_rcp'] == 348
            and info['exact_words_with_exact_rcp'] == 11172,
            f'unexpected softmax baseline: {info["exact_rows_with_exact_rcp"]}/{info["exact_words_with_exact_rcp"]}')
    shifted = info['shifted'].reshape(384, 32)
    inv = info['inv_per_row']
    actual = info['actual'].reshape(384, 32)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('w') as f:
        for r in range(384):
            for c in range(32):
                f.write(f'{int(shifted[r, c]):04x}{int(inv[r]):04x}{int(actual[r, c]):04x}\n')
    return 384 * 32


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gelu-hex', type=Path, help='export M1 GPT-2 GELU vectors for Verilator')
    parser.add_argument('--exp2-hex', type=Path, help='export all 65,536 h13_exp2 outputs for Verilator')
    parser.add_argument('--softmax-hex', type=Path, help='export 12,288 GPT-2 softmax exp2+mul tuples')
    args = parser.parse_args()
    if args.gelu_hex:
        n = export_gelu_hex(args.gelu_hex)
        print(f'exported {n} GPT-2 GELU vectors to {args.gelu_hex}')
    elif args.exp2_hex:
        n = export_exp2_hex(args.exp2_hex)
        print(f'exported {n} H13 exp2 vectors to {args.exp2_hex}')
    elif args.softmax_hex:
        n = export_softmax_hex(args.softmax_hex)
        print(f'exported {n} GPT-2 softmax exp2+mul vectors to {args.softmax_hex}')
    else:
        print(json.dumps(verify_all(), indent=2))
