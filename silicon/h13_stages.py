"""Batch D stage transfer checks. Each check consumes measured upstream values."""
from collections import defaultdict

import numpy as np

from silicon.h13_reduction import ROOT, decode, reduce
from silicon.layernorm_affine import round_fp16_away, round_extended_away
from silicon.softmax_reciprocal import reciprocal, verify
from silicon.whisper_center import residual


def product(x, gain, direct=True):
    p = round_extended_away(decode(x, direct) * decode(gain)).view('<u2')
    return np.where(p == 0x8000, np.uint16(0), p)


def whisper(data, lut):
    x = residual(data).astype('<f2').view('<u2')
    mean = reduce(x, 'mean', folded=True)[:, None]
    centered = round_fp16_away(decode(x) - decode(mean)).view('<u2')
    variance = reduce(lut['square'][centered], 'mean', folded=True)[:, None]
    arg = round_fp16_away(decode(variance) + np.float16(1e-5))
    return product(centered, lut['rsqrt'][arg.view('<u2')])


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
        lut = {}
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
                mean = reduce(x, 'mean', folded=True)[..., None]
                center = round_fp16_away(x.view('<f2').astype('d') - mean.view('<f2'))
                check('center', center.view('<u2'), src)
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
            prediction = whisper(scratch, lut)
            target = scratch['scratch'].reshape(6, 96, 1500, 8)[1]
            target = target.transpose(1, 0, 2).reshape(1500, 768)
            check('Whisper words', prediction, target)
            counts['Whisper rows'] = [int(np.any(prediction != target, axis=1).sum()), len(target)]
    return dict(counts)


if __name__ == '__main__':
    for label, (miss, n) in audit().items():
        print(f'{label}: {miss}/{n} mismatches')
