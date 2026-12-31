"""Step 7 targeted compiler-provenance MIL cases.

Transpose MIL, transpose+add sweeps, and the stride-288 cross-swap
pair. Compiles with the offline Apple ANECompiler bridge only; never
opens an ANE device. Retains each HWX plus a JSON manifest for
FreeANE's scripts/decode_hwx_all.py / scripts/h13_common_decode.py.
Decoded fields remain candidate-only pending Asahi hardware proof.

Findings (2026-12-31 local run): transpose MIL compiles but the
compiler never emits 0x0030 transpose bits (transposes are handled
via layout/strides); transpose+add emits 0x002c up to 0x35
(h_exp 3) but never 0x36; plain add at width 144 emits L2 stride
288 bytes, the broadcast variant emits 16 bytes (matching-width
cross-swap pair). Conv MIL syntax was not accepted by the bridge in
five attempted forms, so pads remain 0 in all cases.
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


def _perm_decl(perm):
    return (f'tensor<int32, [{len(perm)}]> perm = const()[name = string("perm"), '
            f'val = tensor<int32, [{len(perm)}]>({perm})];')


def transpose(shape, out_shape, perm):
    return '\n'.join(['program(1.3)', '[buildInfo = dict<string, string>({})]', '{',
                      f'  func main<ios18>({_shape(shape)} x) {{',
                      f'    {_perm_decl(perm)}',
                      f'    {_shape(out_shape)} y = transpose(x = x, perm = perm)[name = string("y")];',
                      '  } -> (y);', '}', ''])


def transpose_add(shape, out_shape, perm):
    return '\n'.join(['program(1.3)', '[buildInfo = dict<string, string>({})]', '{',
                      f'  func main<ios18>({_shape(shape)} x, {_shape(out_shape)} y) {{',
                      f'    {_perm_decl(perm)}',
                      f'    {_shape(out_shape)} t = transpose(x = x, perm = perm)[name = string("t")];',
                      f'    {_shape(out_shape)} z = add(x = t, y = y)[name = string("z")];',
                      '  } -> (z);', '}', ''])


def add(xs, ys):
    return '\n'.join(['program(1.3)', '[buildInfo = dict<string, string>({})]', '{',
                      f'  func main<ios18>({_shape(xs)} x, {_shape(ys)} y) {{',
                      f'    {_shape(xs)} z = add(x = x, y = y)[name = string("z")];',
                      '  } -> (z);', '}', ''])


def requests():
    yield 'S7_transpose_32x768', transpose('[1, 32, 768]', '[1, 768, 32]', [0, 2, 1])
    yield 'S7_transpose_add_32x768', transpose_add('[1, 32, 768]', '[1, 768, 32]', [0, 2, 1])
    yield 'S7_transpose_add_4d', transpose_add('[1, 32, 768, 1]', '[1, 768, 32, 1]', [0, 2, 1, 3])
    yield 'S7_add_transpose_y', '\n'.join([
        'program(1.3)', '[buildInfo = dict<string, string>({})]', '{',
        '  func main<ios18>(tensor<fp16, [1, 768, 32]> x, tensor<fp16, [1, 32, 768]> y) {',
        '    tensor<int32, [3]> perm = const()[name = string("perm"), '
        'val = tensor<int32, [3]>([0, 2, 1])];',
        '    tensor<fp16, [1, 768, 32]> ty = transpose(x = y, perm = perm)[name = string("ty")];',
        '    tensor<fp16, [1, 768, 32]> z = add(x = x, y = ty)[name = string("z")];',
        '  } -> (z);', '}', ''])
    for h, w in ((64, 256), (128, 256), (32, 256), (64, 512), (128, 512),
                 (256, 256), (64, 144), (32, 144)):
        yield f'S7_transpose_add_{h}x{w}', transpose_add(f'[1, {h}, {w}]', f'[1, {w}, {h}]', [0, 2, 1])
    yield 'S7_add_144', add('[1, 1, 1, 144]', '[1, 1, 1, 144]')
    yield 'S7_add_144_bcast', add('[1, 1, 1, 144]', '[1, 1, 1, 1]')
    yield 'S7_add_288', add('[1, 1, 1, 288]', '[1, 1, 1, 288]')
    yield 'S7_add_32x144', add('[1, 32, 144]', '[1, 32, 144]')
    yield 'S7_add_32x144_bcast', add('[1, 32, 144]', '[1, 1, 144]')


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
