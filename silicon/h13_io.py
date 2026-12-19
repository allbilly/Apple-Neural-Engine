"""Offline logical FP16 batch I/O for audited H13 images. No device or receipt path."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import chain
import json
from math import prod
from pathlib import Path

import numpy as np

from silicon import anec_reduction, h13_loader, norm_probe, norm_stages, reduction, reduction_batch
from silicon.h13_surfaces import check, pack, unpack

FILLS = (0x55, 0xaa)
INPUT_SHA256 = '2bb53a8eb3b452edf419164bd3e7fc099aded246bc7633b5d2623e45f7a57010'
LAYOUT_SHA256 = '48a783f31b64531120c30c69c12d2bf5ed1e99b593af3d59063640a971c1fc45'
STAGED = {
    'layernorm': tuple(name for name, _ in norm_stages.STAGES),
    'softmax': ('reduce_max', 'shifted', 'exp', 'sum_exp', 'softmax'),
    'rmsnorm': ('square', 'mean_square', 'epsilon_added', 'scale', 'rmsnorm'),
}


def stages(case, layout):
    """Return logical stage -> HWX symbol; never infer stage order from BAR order."""
    names = layout['mil_order'][1:]
    if case.startswith('D_') and case.endswith('_staged'):
        expected = STAGED[case.split('_')[1]]
        check(len(names) == len(expected) and set(names) == set(expected), 'stage names')
        return {name: name for name in expected}
    check(len(names) == 1, 'unexpected output count')
    op = case.split('_')[1] if case.startswith('D_') else case
    return {dict(mean='reduce_mean', max='reduce_max').get(op, op): names[0]}


def raw_words(value):
    check(value.dtype in ('<u2', '<f2') and value.flags.c_contiguous, 'raw FP16 tensor')
    return value.view('<u2')


def prepare(image, x, fill):
    """Build full port buffers. The input, including padding, is identical across fills."""
    check(fill in FILLS, 'destination fill')
    surfaces = image['layout']['surfaces']
    src = surfaces['x']
    check(list(x.shape) == src['shape'], 'input shape')
    logical = raw_words(x).tobytes()
    result = {}
    for name, port in surfaces.items():
        bank = port['bank']
        size = image['buffers'][bank]
        check(bank not in result and size >= port['total_bytes'], 'port bounds or alias')
        check(port['binding'] == (1 if name == 'x' else 2), 'binding')
        if name == 'x':
            surface = pack(port['shape'], logical, FILLS[0])
            check(len(surface) == port['total_bytes'], 'input size')
            result[bank] = surface.ljust(size, bytes([FILLS[0]]))
        else:
            result[bank] = bytes([fill])*size
    return result


def extract(case, image, x, snapshots):
    """Check port snapshots including padding and return raw words in logical order."""
    check(set(snapshots) == set(FILLS), 'both fills required')
    layout = image['layout']
    surfaces = layout['surfaces']
    names = stages(case, layout)
    check(set(names.values()) | {'x'} == set(surfaces), 'port inventory')
    result = {}
    for fill in FILLS:
        expected = prepare(image, x, fill)
        banks = snapshots[fill]
        check(set(banks) == set(expected), 'bank inventory')
        src = surfaces['x']['bank']
        check(banks[src] == expected[src], 'input changed')
        for stage, name in names.items():
            port = surfaces[name]
            bank, size = port['bank'], port['total_bytes']
            data = banks[bank]
            check(len(data) == len(expected[bank]) and data[size:] == expected[bank][size:],
                  'output allocation or tail')
            logical = unpack(port['shape'], data[:size], fill)
            words = np.frombuffer(logical, '<u2').reshape(port['shape'])
            if stage in result:
                check(np.array_equal(result[stage], words), f'dual fill mismatch: {stage}')
            result[stage] = words
    return result


def inputs(case, shape, groups, norm):
    if case.startswith('B_'):
        for name, x in groups[case]:
            yield name, x.reshape(shape)
    elif case.startswith('reduce_probe_'):
        if case == 'reduce_probe_sum_ax3_1x1x1x64':
            for i, (raw, fill) in enumerate(anec_reduction.minimal_sequence()):
                if fill == FILLS[0]:
                    yield f'admission-{i//2}', np.frombuffer(raw, '<u2').reshape(shape)
        for i, row in enumerate(anec_reduction.inputs()):
            yield f'followup-{i}', row.reshape(shape)
    elif case.startswith('D_layernorm_'):
        for split in ('discovery', 'holdout'):
            x, *_ = norm_stages._load_layout(split)
            yield split, x
    elif case.startswith('D_') and not case.startswith('D_inverse_'):
        key = case.split('_')[2]
        yield key, norm[key].reshape(shape)
    elif case.startswith(('sum_w', 'mean_w', 'max_w')):
        width = shape[-1]
        for name, row in reduction.vectors():
            if len(row) == width:
                yield name, np.asarray(row, '<f2').reshape(shape)
    else:
        # Standalone and identity matmul, including K=1 and K=256 controls.
        check(65536 % prod(shape) == 0, 'partial raw input tile')
        for i, tile in enumerate(np.arange(65536, dtype='<u2').reshape(-1, *shape)):
            yield f'raw-{i*tile.size}', tile


def simulate(case, image, x):
    """Write distinct markers by physical symbol, then verify every logical stage."""
    layout = image['layout']
    snapshots = {fill: prepare(image, x, fill) for fill in FILLS}
    src = layout['surfaces']['x']
    for banks in snapshots.values():
        view = np.ndarray(src['shape'], dtype='<u2', buffer=banks[src['bank']], strides=src['strides'])
        check(np.array_equal(view, raw_words(x)), 'input packing')
    markers = {}
    for name in layout['descriptor_order']:
        if name == 'x':
            continue
        port = layout['surfaces'][name]
        bank = port['bank']
        marker = (np.arange(prod(port['shape']), dtype='<u2')+np.uint16(bank*1024))
        markers[name] = marker.reshape(port['shape'])
        for fill, banks in snapshots.items():
            # Independently emulate strided writes rather than reuse the extraction codec.
            buf = bytearray(banks[bank])
            view = np.ndarray(port['shape'], dtype='<u2', buffer=buf, strides=port['strides'])
            view[...] = markers[name]
            banks[bank] = bytes(buf)
    outputs = extract(case, image, x, snapshots)
    for stage, symbol in stages(case, layout).items():
        check(np.array_equal(outputs[stage], markers[symbol]), 'stage mapping')
    return sum(v.size for v in outputs.values())


def review(root, reader_path):
    inventory = h13_loader.batch(root, h13_loader.reader(reader_path))
    check(not inventory['failed'] and inventory['decoded'] == 318, 'incomplete batch')
    layouts = {k: v['images'][0]['layout'] for k, v in inventory['reports'].items()}
    check(sha256(json.dumps(layouts, sort_keys=True).encode()).hexdigest() == LAYOUT_SHA256,
          'changed layout plan')
    groups = defaultdict(list)
    for meta, x in chain(reduction.cases(), reduction_batch.supplemental_cases()):
        case = f"B_sum_ax{meta['axis']+1}_1x"+'x'.join(map(str, meta['shape']))
        check(sha256(x.tobytes()).hexdigest() == meta['input_sha256'], 'reduction input')
        groups[case].append((meta['name'], x))
    norm = dict(norm_probe.inputs())
    summary = Counter()
    plan = sha256()
    for path, report in sorted(inventory['reports'].items()):
        case = report['case']
        image, = report['images']
        summary['metadata_ports'] += len(image['ports'])
        shape = image['layout']['surfaces']['x']['shape']
        count = 0
        if case.startswith('B_'):
            requested = json.loads((root/path).read_bytes())['inputs']
            check([(m['name'], m['input_sha256']) for m in requested] ==
                  [(n, sha256(x.tobytes()).hexdigest()) for n, x in groups[case]], 'case list')
        for key, x in inputs(case, shape, groups, norm):
            plan.update(f'{case}\0{key}\0'.encode()+x.tobytes())
            summary['synthetic_words'] += simulate(case, image, x)
            count += 1
        check(count > 0, f'no inputs: {case}')
        summary['images'] += 1
        summary['input_tiles'] += count
        if case.startswith('B_'):
            summary['reduction_cases'] += count
        if case.endswith('_staged'):
            summary['five_output_tiles'] += count
    check(summary['reduction_cases'] == 429, 'reduction inventory')
    check(plan.hexdigest() == INPUT_SHA256, 'changed input plan')
    return dict(**summary, input_sha256=plan.hexdigest(), layout_sha256=LAYOUT_SHA256,
                hardware_execution=False, qualified=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--reader', type=Path, default=Path.home()/'ane/gpt2/hwx.py')
    args = parser.parse_args()
    print(json.dumps(review(args.root, args.reader), indent=2))
