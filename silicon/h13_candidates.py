"""Compile additional P1 MIL graphs offline; never open an ANE device."""
import argparse
from hashlib import sha256
import json
import re
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from silicon.h13_bundle import export


def matmul_graph(width, activation):
    """Identity weights preserve x. The compiler may elide the matmul."""
    shape = f'tensor<fp16, [1, 64, {width}]>'
    weight = f'tensor<fp16, [{width}, {width}]>'
    result = 'product'
    lines = ['program(1.3)', '[buildInfo = dict<string, string>({})]', '{',
             f'  func main<ios18>({shape} x) {{',
             f'    {weight} w = const()[name = string("w"), val = {weight}'
             '(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];',
             '    bool f = const()[name = string("f"), val = bool(false)];',
             '    bool t = const()[name = string("t"), val = bool(true)];',
             f'    {shape} product = matmul(transpose_x = f, transpose_y = t, x = x, y = w)'
             '[name = string("product")];']
    if activation:
        options = ', mode = string("EXACT")' if activation == 'gelu' else ''
        lines.append(f'    {shape} y = {activation}(x = product{options})[name = string("y")];')
        result = 'y'
    return '\n'.join(lines + [f'  }} -> ({result});', '}', ''])


def weights_for(mil, apple=False):
    if 'BLOBFILE' not in mil:
        return b''
    match = re.search(r'tensor<fp16, \[(1|256), \1\]> w = const', mil)
    if not match:
        raise ValueError('unknown weight geometry')
    width = int(match[1])
    blob = bytearray(128 + 2*width*width)
    struct.pack_into('<II', blob, 0, 1, 2)
    if apple:
        # Core ML includes the FP16 type before byte count and payload offset.
        struct.pack_into('<IIQQ', blob, 64, 0xDEADBEEF, 1, len(blob)-128, 128)
    else:
        # The pinned reconstruction uses mint_oracles.blob's compact record.
        struct.pack_into('<IQQ', blob, 64, 0xDEADBEEF, len(blob)-128, 128)
    for i in range(width):
        struct.pack_into('<e', blob, 128 + 2*i*(width+1), 1.)
    return bytes(blob)


def graphs(corpus):
    def mil(case):
        return json.loads((corpus / (case + '.json')).read_text())['mil']

    for width in (1, 256):
        for op in (None, 'silu', 'tanh', 'gelu', 'exp', 'erf', 'softplus'):
            yield f'matmul_k{width}_{op or "control"}', matmul_graph(width, op)
    for channels in (64, 512):
        yield f'rsqrt_eps1e6_c{channels}', mil(f'unary_rsqrt_c{channels}')
        base = mil(f'unary_exp_c{channels}')
        if base.count('exp(x = x)') != 1:
            raise ValueError('unexpected unary MIL')
        for op, expr in [('erf', 'erf(x = x)'), ('softplus', 'softplus(x = x)'),
                         ('square', 'mul(x = x, y = x)'), ('rsqrt', 'rsqrt(x = x, epsilon = fp32(0.0))')]:
            yield f'{op}_c{channels}', base.replace('exp(x = x)', expr)
    for op in ('sum', 'mean', 'max'):
        base = mil(f'reduce_probe_{op}_ax3_1x1x1x64')
        if base.count('[1, 1, 1, 64]') != 1:
            raise ValueError('unexpected reduction MIL')
        for width in (48, 63, 65, 1023, 1024, 1025):
            yield f'{op}_w{width}', base.replace('[1, 1, 1, 64]', f'[1, 1, 1, {width}]')


def compile_case(mil, tool, apple, parse, target='H13G', bundle=None):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root/'model.mil').write_text(mil)
        weights = weights_for(mil, apple)
        (root/'weights.bin').write_bytes(weights)
        out = root/'out'
        cmd = [tool, root, out, 'h13'] if apple else [
            tool, '--mil', root/'model.mil', '--model-root', root, '--target', target, '--output', out]
        if not apple and target == 'H13':
            cmd.extend(['--format', 'hwx'])
        run = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        result = dict(exit_code=run.returncode, log=(run.stdout + run.stderr)[-2000:],
                      weights_sha256=sha256(weights).hexdigest())
        if run.returncode:
            if (apple and run.returncode == 1) or (
                    not apple and run.returncode == 65 and 'unsupported-target' not in run.stderr):
                result['status'] = 'rejected'
            else:
                result['status'] = 'error'
            return result
        images = {}
        retained = []
        for image in sorted(out.rglob('*.hwx')):
            raw = image.read_bytes()
            if struct.unpack_from('<I', raw, 8)[0] != 4:
                raise ValueError('not H13 subtype 4')
            decoded = parse(raw, 'h13')
            if decoded['task_decode_errors'] or not decoded['task_descriptors']:
                raise ValueError('missing or undecodable tasks')
            images[str(image.relative_to(out))] = dict(hwx_sha256=sha256(raw).hexdigest(),
                                                       descriptor=decoded)
            retained.append((str(image.relative_to(out)), raw, decoded))
        if not images:
            raise ValueError('no HWX outputs')
        result.update(status='decoded', images=images)
        if apple and bundle is not None:
            result['manifest_sha256'] = export(bundle, mil, weights, retained, out)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('reference', 'compiler', 'reports'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--apple', type=Path)
    parser.add_argument('--target', choices=['H13G', 'H13'], default='H13G')
    args = parser.parse_args()
    research = args.reference/'research'
    sys.path.insert(0, str(research.resolve()))
    from mint_oracles import parse_hwx
    args.reports.mkdir(parents=True, exist_ok=True)
    errors = []
    for name, mil in graphs(research/'oracles/h13'):
        report = dict(mil=mil, hardware_execution=False, mil_sha256=sha256(mil.encode()).hexdigest(),
                      weight_payload_sha256=sha256(weights_for(mil)[128:]).hexdigest())
        if name.startswith('matmul_'):
            report.update(control=name.rsplit('_', 1)[0] + '_control', fusion_verified=False)
        for backend, tool in [('local', args.compiler), ('apple', args.apple)]:
            if not tool:
                continue
            try:
                result = compile_case(mil, tool.resolve(), backend == 'apple', parse_hwx, args.target,
                                      args.reports/'bundles'/name)
                if 'Invalid file blob properties' in result['log'] or result['status'] == 'error' or (
                        backend == 'apple' and result['status'] != 'decoded'
                        and (name.startswith('rsqrt_eps') or name.endswith('_control'))):
                    errors.append((name, backend))
            except (ValueError, KeyError, OSError, struct.error, subprocess.TimeoutExpired) as exc:
                result = dict(status='error', error=str(exc))
                errors.append((name, backend))
            report[backend] = result
            print(name, backend, result['status'])
        (args.reports/f'{name}.json').write_text(json.dumps(report, indent=2)+'\n')
    if errors:
        raise RuntimeError(errors)


if __name__ == '__main__':
    main()
