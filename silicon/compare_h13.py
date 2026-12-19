"""Compile width-64 MIL offline. Never load an HWX image into a device."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from silicon.audit_h13 import decode, require, sweep
from silicon.h13_bundle import export


def compare(reference, decoded):
    require(decoded['program_count'] == 1 and not decoded['task_decode_errors'],
            'expected one decodable program')
    expected, = reference['task_descriptors']
    actual, = decoded['task_descriptors']
    raw, regs, banks = decode(actual, 0, 1)
    original, baseline, expected_banks = decode(expected, 0, 1)
    program = decoded['program_descriptor']
    return dict(
        hwx_sha256=decoded['hwx_sha256'],
        hwx_identical=decoded['hwx_sha256'] == reference['hwx_sha256'],
        task_sha256=sha256(raw).hexdigest(),
        task_identical=raw == original,
        program_matches=all(program.get(k) == v for k, v in reference['program_descriptor'].items()),
        surfaces_match=decoded['tensor_descriptors'] == reference['tensor_descriptors'],
        constants_match=decoded['constant_section']['sha256'] == reference['constant_section']['sha256'],
        bars_match=banks == expected_banks and raw[32:40] == original[32:40],
        register_changes={hex(k): [baseline[k], v] for k, v in regs.items() if baseline[k] != v})


def probe(reference, compiler, bridge, parse, report, bundle=None):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        mil = root / 'model.mil'
        mil.write_text(reference['mil'])
        (root / 'weights.bin').write_bytes(b'')
        report['mil_sha256'] = sha256(mil.read_bytes()).hexdigest()
        local = subprocess.run([compiler, '--mil', mil, '--model-root', root,
                                '--target', 'H13G', '--output', root / 'local'],
                               capture_output=True, text=True, timeout=120)
        report['local'] = dict(exit_code=local.returncode, log=local.stdout + local.stderr)
        output = root / 'apple'
        apple = subprocess.run([bridge, root, output, 'h13'], capture_output=True,
                               text=True, timeout=90)
        report['apple'] = dict(exit_code=apple.returncode, log=apple.stdout + apple.stderr)
        require(apple.returncode == 0, 'Apple offline H13 compilation failed; see apple.log in this report')
        image = (output / 'model.hwx').read_bytes()
        report['apple']['hwx_sha256'] = sha256(image).hexdigest()
        report['apple']['subtype'] = struct.unpack_from('<I', image, 8)[0]
        require(report['apple']['subtype'] == 4, 'Apple compiler did not emit H13')
        decoded = parse(image, 'h13')
        report['comparison'] = compare(reference, decoded)
        if bundle is not None:
            report['apple']['manifest_sha256'] = export(
                bundle, reference['mil'], b'', [('model.hwx', image, decoded)], output)
        if local.returncode:
            require(local.returncode == 65 and 'h13g.legalize.unsupported-graph' in local.stderr,
                    'unexpected local compiler error')
            report['local']['status'] = 'unsupported graph'
        else:
            hwx, = (root / 'local').rglob('*.hwx')
            report['local']['comparison'] = compare(reference, parse(hwx.read_bytes(), 'h13'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('reference', 'compiler', 'bridge', 'reports'):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    research = args.reference / 'research'
    corpus = research / 'oracles/h13'
    sweep(corpus)
    sys.path.insert(0, str(research.resolve()))
    from mint_oracles import parse_hwx
    args.reports.mkdir(parents=True, exist_ok=True)
    failed = False
    for op in ('sum', 'mean', 'max'):
        case = f'reduce_probe_{op}_ax3_1x1x1x64'
        reference = json.loads((corpus / f'{case}.json').read_bytes())
        report = dict(case=case, requested_target='h13', hardware_execution=False)
        try:
            probe(reference, args.compiler.resolve(), args.bridge.resolve(), parse_hwx, report,
                  args.reports/'bundles'/case)
        except (OSError, ValueError, KeyError, struct.error, subprocess.TimeoutExpired) as exc:
            report['error'] = str(exc)
            failed = True
        text = json.dumps(report, indent=2)
        (args.reports / f'{case}.json').write_text(text + '\n')
        print(text)
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
