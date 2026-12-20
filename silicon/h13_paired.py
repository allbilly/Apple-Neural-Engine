"""Paired M1 synchronous host timing and DMA calibration via service MIL."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import shutil
from statistics import median
import subprocess

import numpy as np

from silicon.h13_ioreport import CASES, model
from silicon.weight_split import vectors


def write_projection(directory, weight, x, expected):
    directory.mkdir()
    exported = model(weight)
    src = Path(exported.get_compiled_model_path())
    mil = (src / 'model.mil').read_text().replace('weights/weight.bin', 'weights.bin')
    if len(x) == 16:
        mil = mil.replace('[1, 32, ', '[1, 16, ')
    (directory / 'model.mil').write_text(mil)
    shutil.copyfile(src / 'weights/weight.bin', directory / 'weights.bin')
    x.tofile(directory / 'input0.bin')
    expected.tofile(directory / 'expected.bin')
    return dict(mib=weight.nbytes >> 20, rows=len(x),
                sha256={k: sha256(v.tobytes()).hexdigest() for k, v in
                        [('weights', weight), ('input', x), ('output', expected)]})


def prepare(root):
    root.mkdir(parents=True)
    meta, groups = {}, {}
    for width in (64, 128):
        name = f'mul{width}'
        d = root / name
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
            np.full(width, i + 2, '<f2').tofile(d / f'input{i}.bin')
        np.full(width, 6, '<f2').tofile(d / 'expected.bin')
        meta[name] = dict(width=width)
    for sizes, rows in [(s, 32) for s in CASES] + [((32,), 32), ((64,), 16)]:
        w, x, y = vectors(sum(sizes) * 128, 4096)
        label = '+'.join(map(str, sizes)) + ('x16' if rows == 16 else '')
        groups[label] = []
        start = 0
        for i, size in enumerate(sizes):
            name = f'{label}.{i}'
            stop = start + size * 128
            meta[name] = write_projection(root / name, w[start:stop], x[:rows].astype('<f2'),
                                          y[:rows, start:stop].astype('<f2'))
            groups[label].append(name)
            start = stop
    calls = []
    for i in range(8):
        for name in ('mul64', 'mul128', 'mul64', 'mul64', 'idle'):
            calls.append(dict(label=name, parts=['mul64' if name == 'idle' else name],
                              idle=name == 'idle', phase='scope', repeat=i))
    labels = list(groups)
    for i in range(-4, 8):
        order = labels[i:] + labels[:i]
        for label in order:
            calls.append(dict(label=label, parts=groups[label], repeat=i,
                              phase='warm' if i < 0 else 'measure'))
    plan = dict(models=list(meta), metadata=meta, calls=calls,
                macos=platform.mac_ver()[0],
                build=subprocess.check_output(['sw_vers', '-buildVersion'], text=True).strip())
    (root / 'plan.json').write_text(json.dumps(plan, indent=2))


def dma(meta):
    if 'width' in meta:
        return meta['width'] // 16, meta['width'] // 32
    return (16384 * meta['mib'] + meta['rows'] * 128,
            meta['rows'] * meta['mib'] * 4)


def analyze(plan, report):
    mask = report['mask']
    previous = None
    timings, events, misses = {}, {}, []
    samples = iter(report['samples'])
    checked = 0
    last_end = 0
    for i, call in enumerate(plan['calls']):
        key = call['label']
        parts = call['parts']
        for n, part in enumerate(parts):
            row = next(samples, None)
            if (not row or (row['name'], row['call']) != (part, i)
                    or not last_end <= row['start_ns'] < row['end_ns']):
                raise ValueError(f'invalid sample at {i}:{part}')
            last_end = row['end_ns']
            if n == 0:
                start = row['start_ns']
            counters = row['counters']
            if mask == 2 and previous is not None:
                delta = {k: counters[k] - previous[k] for k in counters}
                rd, wr = dma(plan['metadata'][part])
                actual = [delta['kANE_DMA_READ_BYTES'], delta['kANE_DMA_READWRITE_BYTES']]
                checked += 1
                if actual != [rd, rd + wr]:
                    misses.append(dict(call=i, part=part, actual=actual, expected=[rd, rd + wr]))
                elif len(parts) == 1 and (call['phase'] == 'measure' or key == 'idle'
                                          or (call['phase'] == 'scope' and i % 5 == 3)):
                    for k, v in delta.items():
                        if k.endswith('_CYCLES'):
                            events.setdefault(key, {}).setdefault(k, []).append(v)
            previous = counters
        if call['phase'] == 'measure':
            timings.setdefault(key, []).append(row['end_ns'] - start)
    if next(samples, None) is not None:
        raise ValueError('extra samples')
    return dict(mask=mask, verified_outputs=len(report['samples']), dma_checked=checked,
                dma_misses=misses, host_ns=timings,
                cycle_medians={key: {k: median(v) for k, v in fields.items()}
                               for key, fields in events.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('--analyze', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    if not args.analyze:
        prepare(root)
    plan = json.loads((root / 'plan.json').read_text())
    results, reports = [], []
    for mask in (0, 2):
        path = root / f'mask{mask}.json'
        if not args.analyze:
            with path.open('xb') as stream:
                subprocess.run([args.binary, root, str(mask), root / 'plan.json'],
                               stdout=stream, check=True)
        report = json.loads(path.read_text())
        if report['mask'] != mask:
            raise ValueError(f'incorrect mask in {path}')
        results.append(analyze(plan, report))
        reports.append(report)
    summary = dict(metadata=plan['metadata'], results=results)
    (root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    # Keep raw timestamps and counters in dispatch order for independent replay.
    with (root / 'archive.json').open('w') as out:
        out.write('{"plan":' + json.dumps(plan, indent=2) + ',\n"reports":[\n')
        for i, report in enumerate(reports):
            if i:
                out.write(',\n')
            out.write('{"mask":%d,"samples":[\n' % report['mask'])
            out.write(',\n'.join(json.dumps(row, sort_keys=True) for row in report['samples']))
            out.write('\n]}')
        out.write('\n]}\n')


if __name__ == '__main__':
    main()
