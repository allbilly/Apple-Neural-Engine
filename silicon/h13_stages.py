"""Batch D input-only replay, isolated stage checks and cross-graph controls."""
from collections import defaultdict

import numpy as np

from silicon.h13_reduction import ROOT, decode, reduce, reduce_values, round_grid
from silicon.layernorm_affine import round_fp16_away, round_extended_away
from silicon.softmax_reciprocal import reciprocal, verify
from silicon.whisper_center import residual


def product(x, gain, direct=True):
    p = round_extended_away(decode(x, direct) * decode(gain)).view('<u2')
    return np.where(p == 0x8000, np.uint16(0), p)


def fused_gain(variance, rom, epsilon):
    # Fused square/mean retains exponent range beyond a stored FP16 tensor.
    arg = round_grid(round_grid(variance) + epsilon * 2.**-24)
    mantissa, exponent = np.frexp(arg)
    exponent -= 1
    idx = ((2*mantissa-1)*1024).astype(int) + (exponent % 2)*1024
    scale = np.ldexp(rom[idx].view('<f2').astype('d'), -(exponent//2))
    return round_fp16_away(np.where(arg >= 2.**32, 0, scale)).view('<u2')


def center(x, folded):
    mean = reduce(x, 'mean', folded=folded)[..., None]
    return round_fp16_away(decode(x) - decode(mean) + 0.).view('<u2')


def fused_norm(x, rom, ln=True, folded=False):
    src = center(x, folded) if ln else x
    squares = round_grid(decode(src)**2)
    variance = reduce_values(squares, 'mean', folded)
    scale = fused_gain(variance, rom, 168 if ln else 17)
    return product(src, scale[..., None], src.shape[-1] > 5)


def predict(kind, x, staged, lut):
    """Return all graph outputs using only x and independently calibrated tables."""
    width = x.shape[-1]
    if kind == 'softmax':
        mx = reduce(x, 'max')[..., None]
        shift = round_fp16_away(decode(x, False) - decode(mx) + 0.).view('<u2')
        e = lut['exp'][shift]
        s = reduce(e, folded=not staged and width in (128, 768, 1024))[..., None]
        if staged:
            return dict(reduce_max=mx, shifted=shift, exp=e, sum_exp=s,
                        softmax=product(e, lut['D_inverse'][s]))
        inv = lut['reciprocal'][s & 1023] - ((s >> 10)-15)*1024
        return dict(softmax=product(e, inv))
    ln = kind == 'layernorm'
    if not staged:
        return {kind: fused_norm(x, lut['gain'], ln, ln)}
    src = center(x, True) if ln else x
    sq = lut['square'][src]
    var = reduce(sq, 'mean')[..., None]
    arg = round_fp16_away(decode(var) + (168 if ln else 17)*2.**-24).view('<u2')
    scale = lut['rsqrt'][arg]
    if ln:
        return dict(centered=src, squared=sq, variance=var, epsilon_arg=arg, rsqrt=scale)
    return dict(square=sq, mean_square=var, epsilon_added=arg, scale=scale,
                rmsnorm=product(x, scale, width > 5))


def audit():
    counts = defaultdict(lambda: [0, 0])

    def check(label, predicted, actual):
        if predicted.shape != actual.shape or predicted.dtype != actual.dtype:
            raise ValueError(label)
        counts[label][0] += int(np.count_nonzero(predicted != actual))
        counts[label][1] += actual.size

    with np.load(ROOT / 'm1_softmax_reciprocal.npz') as old:
        table = verify(old)[:1024, 0].copy()
    with np.load(ROOT / 'm1_activations_batch_c.npz') as acts:
        exp = acts['C_exp_c64__C_exp_c64'].ravel()
    with np.load(ROOT / 'm1_norm_batch_d.npz') as data:
        with np.load(ROOT / 'm1_h13_tree.npz') as probes:
            lut = dict(exp=exp, reciprocal=table, gain=probes['gains_npz_D_rmsnorm_normal768_whole'])
        for op in ('rsqrt', 'rsqrt_eps1e6', 'D_inverse', 'square'):
            for width in (64, 512):
                name = f'{op}_c{width}'
                np.testing.assert_array_equal(data[name+'__x'].ravel(), np.arange(65536))
                y = data[name+'__'+('inverse' if op == 'D_inverse' else name)].ravel()
                if width == 64:
                    lut[op] = y
                else:
                    check(op+' C512', lut[op], y)
        for key in data:
            if not key.startswith('D_') or not key.endswith('__x'):
                continue
            name = key[:-3]
            kind = name.split('_')[1]
            x = data[key]

            def stage(label):
                return data[name+'__'+label]

            if kind in ('rsqrt', 'square'):
                check(kind, lut[kind][x], stage(kind))
            if kind in ('max', 'mean'):
                check(kind, reduce(x, kind)[..., None], stage('reduce_'+kind))
            if kind in ('softmax', 'layernorm', 'rmsnorm'):
                for label, result in predict(kind, x, name.endswith('_staged'), lut).items():
                    check(kind+' input-only', result, stage(label))
            if not name.endswith('_staged'):
                continue
            if kind == 'softmax':
                maximum = stage('reduce_max')
                check('softmax max', reduce(x, 'max')[..., None], maximum)
                shifted = round_fp16_away(decode(x, False) - decode(maximum)).view('<u2')
                shifted[shifted == 0x8000] = 0
                check('shifted', shifted, stage('shifted'))
                e = stage('exp')
                s = stage('sum_exp')
                check('exp transfer', exp[stage('shifted')], e)
                check('inverse product', product(e, lut['D_inverse'][s]), stage('softmax'))
                check('sum exp', reduce(e)[..., None], s)
                valid = (s >= 0x3c00) & (s <= 0x5000)
                inv = reciprocal(s[valid].view('<f2'), table)
                check('GPT2 reciprocal vs inverse', inv.view('<u2'), lut['D_inverse'][s[valid]])
                rows = valid[..., 0]
                pred = round_extended_away(e[rows].view('<f2').astype('d') * inv[:, None])
                check('GPT2 softmax product', pred.view('<u2'), stage('softmax')[rows])
                continue
            ln = kind == 'layernorm'
            src = stage('centered') if ln else x
            sq = stage('squared' if ln else 'square')
            var = stage('variance' if ln else 'mean_square')
            arg = stage('epsilon_arg' if ln else 'epsilon_added')
            scale = stage('rsqrt' if ln else 'scale')
            if ln:
                check('center', center(x, True), src)
            check(kind+' square', lut['square'][src], sq)
            check(kind+' variance', reduce(sq, 'mean')[..., None], var)
            eps = np.float16(1e-5 if ln else 1e-6)
            pred = round_fp16_away(var.view('<f2').astype('d') + eps)
            check(kind+' epsilon', pred.view('<u2'), arg)
            check(kind+' rsqrt', lut['rsqrt'][arg], scale)
            if not ln:
                # The three short graphs materialize x again before multiplication.
                check('rmsnorm product', product(x, scale, x.shape[-1] > 5), stage('rmsnorm'))
        with np.load(ROOT / 'm1_whisper_small_scratch.npz') as scratch:
            prediction = fused_norm(residual(scratch).astype('<f2').view('<u2'), lut['gain'])
            target = scratch['scratch'].reshape(6, 96, 1500, 8)[1]
            target = target.transpose(1, 0, 2).reshape(1500, 768)
            check('Whisper words', prediction, target)
            counts['Whisper rows'] = [int(np.any(prediction != target, axis=1).sum()), len(target)]
    return dict(counts)


if __name__ == '__main__':
    for label, (miss, n) in audit().items():
        prefix = 'Negative control (staged graph): ' if label.startswith('GPT2') else ''
        print(f'{prefix}{label}: {miss}/{n} mismatches')
