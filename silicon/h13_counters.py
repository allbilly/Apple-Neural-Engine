"""Calibrate private M1 counters with known FP16 transfers. Run as a module."""
import argparse
import json
from pathlib import Path
import platform
import shutil
import subprocess

import numpy as np

from silicon.h13_ioreport import CASES, inputs, model, tiles


def measure(binary, directory, mask, expected):
    report = json.loads(subprocess.check_output([binary, directory, str(mask)]))
    actual = np.fromfile(directory / 'result.bin', np.float16)
    np.testing.assert_array_equal(actual, expected.ravel())
    report['last_output_exact'] = True
    (directory / f'mask{mask}.json').write_text(json.dumps(report, indent=2))
    rows = report['samples']
    keys = sorted(rows[0]['counters'])
    assert len(rows) == 10 and all(sorted(r['counters']) == keys for r in rows)
    summary = {k: rows[0][k] for k in ('raw_bytes', 'counter_bytes', 'hw_time')}
    assert all(all(r[k] == v for k, v in summary.items()) for r in rows)
    summary.update(mask=mask, client_mask=report['client_mask'], last_output_exact=True,
                   fields=keys)
    if mask == 2:
        # Preserve signed differences, including anomalies; no wrap correction.
        summary['deltas'] = {
            k: [b['counters'][k] - a['counters'][k] for a, b in zip(rows, rows[1:])]
            for k in keys if k.startswith(('kANE_DMA_', 'kANE_NE_', 'kANE_L2_THROTTLE'))
            and k.endswith(('_BYTES', '_CYCLES'))
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--models', type=Path, help='reuse frozen .mlmodelc exports')
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    results = dict(macos=platform.mac_ver()[0], build=subprocess.check_output(
        ['sw_vers', '-buildVersion'], text=True).strip(), model=platform.machine(),
        controls={}, projections={})
    for width in (64, 128, 256, 1024):
        d = args.output / f'mul{width}'
        d.mkdir()
        tensor = f'tensor<fp16, [1, 1, 1, {width}]>'
        (d / 'model.mil').write_text(f'''program(1.3)
{{
    func main<ios18>({tensor} a, {tensor} b) {{
        {tensor} c = mul(x = a, y = b)[name = string("c")];
    }} -> (c);
}}
''')
        (d / 'weights.bin').write_bytes(bytes(64))
        for i in range(2):
            np.full(width, i + 2, np.float16).tofile(d / f'input{i}.bin')
        masks = (0, 1, 2, 4, 8, 15, 16) if width == 64 else (2,)
        results['controls'][width] = [measure(args.binary, d, m, np.full(width, 6))
                                      for m in masks]
    x, w = inputs()
    for sizes in CASES:
        name = '+'.join(map(str, sizes))
        for i, weight in enumerate(tiles(w, sizes)):
            key = name if len(sizes) == 1 else f'{name}.{i}'
            d = args.output / key
            d.mkdir()
            if args.models:
                src = args.models / f'{key}.mlmodelc'
            else:
                exported = model(weight)
                src = Path(exported.get_compiled_model_path())
            text = (src / 'model.mil').read_text()
            (d / 'model.mil').write_text(text.replace('weights/weight.bin', 'weights.bin'))
            shutil.copyfile(src / 'weights/weight.bin', d / 'weights.bin')
            x.tofile(d / 'input0.bin')
            expected = x.astype('f') @ weight.astype('f').T
            results['projections'][key] = measure(args.binary, d, 2, expected)
    (args.output / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
