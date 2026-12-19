"""Additional Apple-only B–D compile requests. No device access."""
import argparse
from itertools import chain
import json
from pathlib import Path
import struct
import subprocess
import sys

from silicon import norm_probe, reduction, reduction_batch
from silicon.h13_bundle import digest, encoded
from silicon.h13_candidates import compile_case


def program(shape, lines, outputs):
    return '\n'.join(['program(1.3)', '[buildInfo = dict<string, string>({})]', '{',
                      f'  func main<ios18>(tensor<fp16, {shape}> x) {{',
                      *('    '+line for line in lines),
                      '  } -> ('+', '.join(outputs)+');', '}', ''])


def axes(axis):
    return ('tensor<int32, [1]> axes = const()[name = string("axes"), '
            f'val = tensor<int32, [1]>([{axis}])];')


def op(shape, name, expr):
    return f'tensor<fp16, {shape}> {name} = {expr}[name = string("{name}")];'


def reduce(kind, x):
    return f'reduce_{kind}(x = {x}, axes = axes, keep_dims = bool(true))'


def norm_graph(shape, kind, stages):
    row = shape[:-1]+[1]
    lines = [axes(3)]
    if kind == 'softmax':
        if not stages:
            return program(shape, ['int32 ax = const()[name = string("ax"), val = int32(-1)];',
                                   op(shape, 'y', 'softmax(x = x, axis = ax)')], ['y'])
        lines.extend([op(row, 'reduce_max', reduce('max', 'x')),
                      op(shape, 'shifted', 'sub(x = x, y = reduce_max)'),
                      op(shape, 'exp', 'exp(x = shifted)'),
                      op(row, 'sum_exp', reduce('sum', 'exp')),
                      op(shape, 'softmax', 'real_div(x = exp, y = sum_exp)')])
        return program(shape, lines, ['reduce_max', 'shifted', 'exp', 'sum_exp', 'softmax'])
    ln = kind == 'layernorm'
    if ln and not stages:
        lines.append(op(shape, 'y', 'layer_norm(x = x, axes = axes, epsilon = fp32(0.00001))'))
        return program(shape, lines, ['y'])
    if ln:
        lines.extend([op(row, 'mean', reduce('mean', 'x')),
                      op(shape, 'centered', 'sub(x = x, y = mean)')])
    source = 'centered' if ln else 'x'
    sq, mean, arg, inv = (['squared', 'variance', 'epsilon_arg', 'rsqrt'] if ln else
                          ['square', 'mean_square', 'epsilon_added', 'scale'])
    eps = '0.000010013580322265625' if ln else '0.000001'
    lines.extend([op(shape, sq, f'mul(x = {source}, y = {source})'),
                  op(row, mean, reduce('mean', sq)),
                  f'fp16 eps = const()[name = string("eps"), val = fp16({eps})];',
                  op(row, arg, f'add(x = {mean}, y = eps)'),
                  op(row, inv, f'rsqrt(x = {arg}, epsilon = fp32(0.0))')])
    if ln:
        return program(shape, lines, ['centered', sq, mean, arg, inv])
    lines.append(op(shape, 'rmsnorm', 'mul(x = x, y = scale)'))
    return program(shape, lines, [sq, mean, arg, inv, 'rmsnorm'] if stages else ['rmsnorm'])


def requests():
    groups = {}
    for meta, _ in chain(reduction.cases(), reduction_batch.supplemental_cases()):
        shape = [1, *meta['shape']]
        axis = meta['axis']+1
        name = f'B_sum_ax{axis}_'+'x'.join(map(str, shape))
        if name not in groups:
            out = shape.copy()
            out[axis] = 1
            mil = program(shape, [axes(axis), op(out, 'y', reduce('sum', 'x'))], ['y'])
            groups[name] = (mil, [])
        groups[name][1].append(meta)
    for name, (mil, cases) in groups.items():
        yield name, mil, cases
    # erf and softplus, matmul controls and both fused geometries are in h13_candidates.
    for channels in (64, 512):
        shape = [1, channels, 1, 1]
        for kind in ('silu', 'tanh', 'gelu', 'exp', 'inverse'):
            extra = ', mode = string("EXACT")' if kind == 'gelu' else ''
            if kind == 'inverse':
                extra = ', epsilon = fp32(0.0)'
            mil = program(shape, [op(shape, 'y', f'{kind}(x = x{extra})')], ['y'])
            yield f'{"D" if kind == "inverse" else "C"}_{kind}_c{channels}', mil, ['unary']
    for family, x in norm_probe.inputs():
        shape = [1, 1, *x.shape]
        for kind in ('mean', 'max'):
            line = op(shape[:-1]+[1], 'y', reduce(kind, 'x'))
            yield f'D_{kind}_{family}', program(shape, [axes(3), line], ['y']), [family]
        for kind in ('square', 'rsqrt'):
            expr = 'mul(x = x, y = x)' if kind == 'square' else 'rsqrt(x = x, epsilon = fp32(0.0))'
            yield f'D_{kind}_{family}', program(shape, [op(shape, 'y', expr)], ['y']), [family]
        for kind in ('softmax', 'rmsnorm'):
            for mode in ('staged', 'whole'):
                yield f'D_{kind}_{family}_{mode}', norm_graph(shape, kind, mode == 'staged'), [family]
    for mode in ('staged', 'whole'):
        yield (f'D_layernorm_{mode}', norm_graph([1, 1, 32, 768], 'layernorm', mode == 'staged'),
               ['equal_variance', 'witness'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('bridge', type=Path)
    parser.add_argument('reports', type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str((args.reference/'research').resolve()))
    from mint_oracles import parse_hwx
    args.reports.mkdir(parents=True, exist_ok=True)
    failed = []
    for name, mil, cases in requests():
        try:
            result = compile_case(mil, args.bridge.resolve(), True, parse_hwx,
                                  bundle=args.reports/'bundles'/name)
        except (ValueError, KeyError, OSError, struct.error, subprocess.TimeoutExpired) as exc:
            result = dict(status='error', error=str(exc))
        report = dict(case=name, mil=mil, mil_sha256=digest(mil.encode()), inputs=cases,
                      hardware_execution=False, apple=result)
        (args.reports/f'{name}.json').write_bytes(encoded(report))
        print(name, result['status'], flush=True)
        if result['status'] == 'error':
            failed.append(name)
    if failed:
        raise RuntimeError(json.dumps(failed))


if __name__ == '__main__':
    main()
