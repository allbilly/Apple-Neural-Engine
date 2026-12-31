"""Step 5 compiler-provenance MIL cases: transposes, patch sweep, fused add.

Compiles with the offline Apple ANECompiler bridge only; never opens an
ANE device. Retains each HWX plus a JSON manifest so FreeANE's
scripts/decode_hwx_all.py / scripts/h13_common_decode.py can decode
0x0028, 0x002c, 0x0030 and L2 0x4824 offline. Decoded fields remain
candidate-only pending Asahi hardware proof.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

from silicon.h13_batch import program as _program
from silicon.h13_candidates import weights_for


def matmul_graph(width, transpose_x, transpose_y, fused=False):
    # Transposing x swaps its last two dims, so declare x as [1, width, 64]
    # when transpose_x is set; the product is always [1, 64, width].
    shape = f'tensor<fp16, [1, {width}, 64]>' if transpose_x else f'tensor<fp16, [1, 64, {width}]>'
    result_shape = f'tensor<fp16, [1, 64, {width}]>'
    weight = f'tensor<fp16, [{width}, {width}]>'
    lines = ['program(1.3)', '[buildInfo = dict<string, string>({})]', '{',
             f'  func main<ios18>({shape} x) {{',
             f'    {weight} w = const()[name = string("w"), val = {weight}'
             '(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];',
             f'    bool fx = const()[name = string("fx"), val = bool({str(transpose_x).lower()})];',
             f'    bool fy = const()[name = string("fy"), val = bool({str(transpose_y).lower()})];',
             f'    {result_shape} product = matmul(transpose_x = fx, transpose_y = fy, x = x, y = w)'
             '[name = string("product")];']
    result = 'product'
    if fused:
        lines.append(f'    {result_shape} y = add(x = product, y = product)[name = string("y")];')
        result = 'y'
    return '\n'.join(lines + [f'  }} -> ({result});', '}', ''])


def requests():
    # Transpose sweep: all four matmul transpose flag combinations, two widths.
    for width in (1, 256):
        for tx in (False, True):
            for ty in (False, True):
                yield (f'S5_matmul_w{width}_tx{int(tx)}_ty{int(ty)}',
                       matmul_graph(width, tx, ty))
    # Patch sweep: unary exp over widths straddling patch boundaries.
    for width in (48, 63, 65, 1023, 1024, 1025):
        shape = [1, 1, 1, width]
        yield (f'S5_exp_w{width}',
               _program(shape, [f'tensor<fp16, {shape}> y = exp(x = x)[name = string("y")];'],
                        ['y']))
    # Fused transpose+add: transposed matmul fused with a following add.
    for width, tx, ty in ((1, True, False), (256, True, False), (256, False, True)):
        yield (f'S5_fused_w{width}_tx{int(tx)}_ty{int(ty)}',
               matmul_graph(width, tx, ty, fused=True))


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
