"""Step 8 targeted compiler-provenance MIL cases.

Channel-axis reductions, softmax fused with reductions, single-source
mul sweeps, and pad-free conv. Compiles with the offline Apple
ANECompiler bridge only; never opens an ANE device. Retains each
HWX plus a JSON manifest for FreeANE's scripts/decode_hwx_all.py /
scripts/h13_common_decode.py. Decoded fields remain candidate-only
pending Asahi hardware proof.

Findings (2026-12-31 local run): channel-axis reduce_mean/reduce_sum
emit 0x0030 = 0x400 (out C-to-W) for all C >= 2; softmax fused
with a channel reduce emits 0x501 (Src1 transpose + C-to-W + Src1
W broadcast) for C >= 4. Bit 9 (0x200, Src2 transpose) never
emits. Single-source mul(x, x) never emits 0x002c = 0x36 (hi
saturates at 2 for H >= 3; hi 3 only at W 32 with lo 5). conv with
any nonzero pad is rejected by ANECCompile (h13 and h13g), so
pad evidence cannot come from HWX exports; pad-free conv compiles.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

from silicon.h13_candidates import weights_for


def _shape(shape):
    return f'tensor<fp16, {shape}>'


def reduce_mean(shape, out_shape, axis):
    return '\n'.join(['program(1.3)', '{',
                      f'  func main<ios18>({_shape(shape)} x) {{',
                      f'    tensor<int32, [1]> axes = const()[name = string("axes"), '
                      f'val = tensor<int32, [1]>([{axis}])];',
                      '    bool keep = const()[name = string("keep"), val = bool(true)];',
                      f'    {_shape(out_shape)} z = reduce_mean(axes = axes, keep_dims = keep, '
                      f'x = x)[name = string("z")];',
                      '  } -> (z);', '}', ''])


def reduce_sum(shape, out_shape, axis):
    return '\n'.join(['program(1.3)', '{',
                      f'  func main<ios18>({_shape(shape)} x) {{',
                      f'    tensor<int32, [1]> axes = const()[name = string("axes"), '
                      f'val = tensor<int32, [1]>([{axis}])];',
                      '    bool keep = const()[name = string("keep"), val = bool(true)];',
                      f'    {_shape(out_shape)} z = reduce_sum(axes = axes, keep_dims = keep, '
                      f'x = x)[name = string("z")];',
                      '  } -> (z);', '}', ''])


def softmax_reduce(shape, out_shape, axis):
    return '\n'.join(['program(1.3)', '{',
                      f'  func main<ios18>({_shape(shape)} x) {{',
                      f'    int32 axis = const()[name = string("axis"), val = int32({axis})];',
                      f'    {_shape(shape)} s = softmax(x = x, axis = axis)[name = string("s")];',
                      f'    tensor<int32, [1]> axes = const()[name = string("axes"), '
                      f'val = tensor<int32, [1]>([{axis}])];',
                      '    bool keep = const()[name = string("keep"), val = bool(true)];',
                      f'    {_shape(out_shape)} z = reduce_mean(axes = axes, keep_dims = keep, '
                      f'x = s)[name = string("z")];',
                      '  } -> (z);', '}', ''])


def mul_self(shape):
    return '\n'.join(['program(1.3)', '{',
                      f'  func main<ios18>({_shape(shape)} x) {{',
                      f'    {_shape(shape)} z = mul(x = x, y = x)[name = string("z")];',
                      '  } -> (z);', '}', ''])


def conv(shape, out_shape, weight_shape, pad):
    return '\n'.join(['program(1.3)', '{',
                      f'  func main<ios18>({_shape(shape)} x, {_shape(weight_shape)} w) {{',
                      f'    {_shape(out_shape)} y = conv(dilations = tensor<int32, [2]>([1, 1]), '
                      f'groups = int32(1), pad = tensor<int32, [4]>({pad}), '
                      f'pad_type = string("custom"), strides = tensor<int32, [2]>([1, 1]), '
                      f'weight = w, x = x)[name = string("y")];',
                      '  } -> (y);', '}', ''])


def requests():
    for c in (2, 4, 8, 16, 32, 64):
        yield f'S8_reduce_mean_C{c}', reduce_mean(f'[1, {c}, 1, 64]', '[1, 1, 1, 64]', 1)
    yield 'S8_reduce_sum_C8', reduce_sum('[1, 8, 1, 64]', '[1, 1, 1, 64]', 1)
    yield 'S8_reduce_mean_3d', reduce_mean('[1, 8, 64]', '[1, 1, 64]', 1)
    for c in (2, 4, 16, 32):
        yield f'S8_softmax_reduce_C{c}', softmax_reduce(f'[1, {c}, 1, 64]', '[1, 1, 1, 64]', 1)
    for h, w in ((8, 32), (8, 64), (16, 48), (8, 128), (32, 64), (4, 48)):
        yield f'S8_mul_self_{h}x{w}', mul_self(f'[1, {h}, {w}]')
    yield 'S8_conv_k1_pad0', conv('[1, 8, 16, 16]', '[1, 4, 16, 16]', '[4, 8, 1, 1]', '[0, 0, 0, 0]')
    yield 'S8_conv_k3_pad0', conv('[1, 8, 16, 16]', '[1, 4, 16, 16]', '[4, 8, 3, 3]', '[0, 0, 0, 0]')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bridge', type=Path)
    parser.add_argument('reports', type=Path)
    args = parser.parse_args()
    args.reports.mkdir(parents=True, exist_ok=True)
    failed = []
    for name, mil in requests():
        weights = weights_for(mil, apple=True)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'model.mil').write_text(mil)
            (root / 'weights.bin').write_bytes(weights)
            out = root / 'out'
            run = subprocess.run([str(args.bridge.resolve()), str(root), str(out), 'h13'],
                                 capture_output=True, text=True, timeout=90)
            images = sorted(out.rglob('*.hwx')) if run.returncode == 0 else []
            report = dict(case=name, mil_sha256=sha256(mil.encode()).hexdigest(),
                          weights_sha256=sha256(weights).hexdigest(),
                          exit_code=run.returncode, hardware_execution=False,
                          log=(run.stdout + run.stderr)[-2000:],
                          hwx=[dict(path=str(p.relative_to(out)),
                                    sha256=sha256(p.read_bytes()).hexdigest(),
                                    bytes=len(p.read_bytes())) for p in images])
            if run.returncode or not images:
                failed.append(name)
                report['status'] = 'error'
            else:
                report['status'] = 'compiled'
                for p in images:
                    (args.reports / f'{name}-{p.name}').write_bytes(p.read_bytes())
            (args.reports / f'{name}.json').write_text(json.dumps(report, indent=2) + '\n')
            print(name, report['status'], flush=True)
    if failed:
        raise RuntimeError(json.dumps(failed))


if __name__ == '__main__':
    main()
