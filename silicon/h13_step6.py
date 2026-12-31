"""Step 6 PE-heavy compiler-provenance MIL cases (two-source graphs).

Extends Step 5 with softmax/layernorm staged graphs and explicit
two-source add(x, y) graphs, which exercise PE tasks that emit
0x002c/0x0030. Compiles with the offline Apple ANECompiler bridge
only; never opens an ANE device. Retains each HWX plus a JSON
manifest for FreeANE's scripts/decode_hwx_all.py /
scripts/h13_common_decode.py. Decoded fields remain candidate-only
pending Asahi hardware proof.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

from silicon.h13_batch import norm_graph
from silicon.h13_candidates import weights_for


def _shape(shape):
    return f'tensor<fp16, {shape}>'


def two_source_add(shape, gelu=False):
    shape_str = _shape(shape)
    lines = ['program(1.3)', '[buildInfo = dict<string, string>({})]', '{',
             f'  func main<ios18>({shape_str} x, {shape_str} y) {{',
             f'    {shape_str} z = add(x = x, y = y)[name = string("z")];']
    result = 'z'
    if gelu:
        lines.append(f'    {shape_str} w = gelu(x = z, mode = string("EXACT"))[name = string("w")];')
        result = 'w'
    return '\n'.join(lines + [f'  }} -> ({result});', '}', ''])


def gelu(shape):
    shape_str = _shape(shape)
    return '\n'.join(['program(1.3)', '[buildInfo = dict<string, string>({})]', '{',
                      f'  func main<ios18>({shape_str} x) {{',
                      f'    {shape_str} y = gelu(x = x, mode = string("EXACT"))[name = string("y")];',
                      '  } -> (y);', '}', ''])


def requests():
    # norm_graph reduces over axis 3, so all softmax shapes are 4-D.
    for name, shape in (('32x768', [1, 1, 32, 768]), ('64x256', [1, 1, 64, 256]),
                       ('1024', [1, 1, 1, 1024])):
        yield f'S6_softmax_staged_{name}', norm_graph(shape, 'softmax', True)
    yield 'S6_layernorm_staged_32x768', norm_graph([1, 1, 32, 768], 'layernorm', True)
    yield 'S6_rmsnorm_staged_32x768', norm_graph([1, 1, 32, 768], 'rmsnorm', True)
    yield 'S6_gelu_64x256', gelu([1, 64, 256])
    yield 'S6_gelu_512', gelu([1, 512, 1, 1])
    for name, shape in (('32x768', [1, 1, 32, 768]), ('64x256', [1, 64, 256]),
                       ('1024', [1, 1, 1, 1024]), ('48', [1, 1, 1, 48]),
                       ('1025', [1, 1, 1, 1025])):
        yield f'S6_add_{name}', two_source_add(shape)
    yield 'S6_add_gelu_64x256', two_source_add([1, 64, 256], gelu=True)
    yield 'S6_add_gelu_32x768', two_source_add([1, 1, 32, 768], gelu=True)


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
