"""Offline structural comparison with the pinned GPT-2 training loader. No ioctl."""
import argparse
from collections import Counter
import json
from math import prod
from pathlib import Path
import plistlib
import struct
from types import ModuleType

from silicon.h13_bundle import digest, verify
from silicon.h13_surfaces import exercise, validate

READER = '122a3d28810ff76dbf33e4f9a219591fb8bfa5daeee0a9dbe39662bfec2cc22d'


def reader(path):
    source = path.read_bytes()
    if digest(source) != READER:
        raise ValueError('unreviewed HWX parser')
    module = ModuleType('hwx')
    exec(compile(source, str(path), 'exec'), module.__dict__)
    return module


def inspect(h, data, status, count, tensors=None):
    c = h.parse_container(data)
    t = c['thread']
    bars = t['bars']
    text, = [s for s in c['segments'] if s['name'] == '__TEXT']
    const, = [s for s in c['sections'] if (s['segment'], s['name']) == ('__TEXT', '__const')]
    h.require(bars[0] == t['entry'] == text['vmaddr'] and bars[1] == const['addr']
              and not bars[2] and 0 < const['size'] <= len(data)-const['offset'], 'command/constant BARs')
    raw = data[text['fileoff']:text['fileoff']+text['filesize']]
    h.require(len(raw) % 16 == 0 and count == t['td_count'], 'alignment or task count')
    tasks = h.parse_tasks(raw, t['td_size'], count)
    banks = {i: i for i, addr in enumerate(bars) if addr}
    banks[1] = 2
    coeff = [s for s in c['segments'] if s['name'].startswith('__KERN')]
    h.require(len(coeff) <= 1, 'multiple coefficient banks')
    if coeff:
        bank = bars.index(coeff[0]['vmaddr'])
        h.require(bank >= 4, 'coefficient BAR')
        banks[bank] = 1
    program = h.relocate(raw, tasks, banks)
    sizes = {}
    for bank, mapped in banks.items():
        if mapped < 3:
            continue
        segment, = [s for s in c['segments'] if s['vmaddr'] == bars[bank]]
        h.require(segment['filesize'] == 0 and segment['vmsize'] > 0, 'invalid buffer')
        sizes[bank] = segment['vmsize']
    issues, ports = [], []
    if tensors is not None:
        if [q['binding'] for q in tensors] != [1, 2]:
            issues.append('not one input and one output')
        if any(q['element_code'] != 5 or q['total_bytes'] != 2*prod(q['shape'])
               or q['strides'] != [2*prod(q['shape'][i+1:]) for i in range(4)] for q in tensors):
            issues.append('noncompact or non-FP16 surface')
    symbols = {name: bars.index(sym['addr']) for name, sym in c['symbols'].items()
               if sym['addr'] in bars and bars.index(sym['addr']) in sizes}
    if status is None:
        issues.append('missing compiler status plist')
    else:
        p = plistlib.loads(status)
        h.require(not p['ErrorList'], 'compiler errors')
        network, = p['NetworkStatusList']
        h.require(network['LiveInputList'] and network['LiveOutputList'], 'empty port list')
        if len(network['LiveOutputList']) != 1:
            issues.append('training loader needs inputs and one output')
        for role in ('LiveInputList', 'LiveOutputList'):
            for item in network[role]:
                name = item['Symbol'].removesuffix('@output')
                shape = [item[k] for k in ('Batches', 'Channels', 'Height', 'Width')]
                bank = bars.index(c['symbols'][name]['addr'])
                h.require(min(shape) > 0 and bank in sizes and 2*prod(shape) <= sizes[bank],
                          'port bounds')
                stride = [item[k] for k in ('RowStride', 'PlaneStride', 'BatchStride')]
                h.require(item['Type'] == 'Float16' and item['Depth'] == 1 and item['Interleave'] == 1,
                          'unsupported compiler port type')
                if stride != [2*prod(shape[-i:]) for i in (1, 2, 3)]:
                    issues.append(f'unsupported type or layout: {name}')
                ports.append(dict(name=name, role=role, shape=shape, bank=bank, strides=stride))
    return dict(task_sizes=[q['size'] for q in tasks], command_bytes=len(program),
                symbol_banks=symbols, pe_8800=[q['registers'].get(0x8800) for q in tasks],
                relocated_sha256=digest(program), constants_bytes=const['size'],
                coefficient_bytes=coeff[0]['filesize'] if coeff else 0,
                buffers=sizes, ports=ports, issues=issues)


def audit(folder, pin, h):
    report = verify(folder, pin)
    report.update(qualified=False, images=[])
    for i, count in enumerate(report['tasks_per_image']):
        status = folder/f'{i}.status.plist'
        callback = folder/f'{i}.callback.plist'
        try:
            desc = json.loads((folder/f'{i}.json').read_bytes())
            keys = []
            if callback.exists():
                keys = sorted(plistlib.loads(callback.read_bytes()))
                if not status.exists() and {'ErrorList', 'NetworkStatusList'} <= set(keys):
                    status = callback
            data = (folder/f'{i}.hwx').read_bytes()
            result = inspect(h, data,
                             status.read_bytes() if status.exists() else None, count,
                             desc['tensor_descriptors'])
            result['layout'] = validate(data, h.parse_container(data), (folder/'model.mil').read_text(),
                                        desc['tensor_descriptors'], result['buffers'], result['ports'])
            result['callback_keys'] = keys
            result['port_metadata'] = status.name if status.exists() else None
        except (ValueError, KeyError, IndexError, TypeError, struct.error, plistlib.InvalidFileException) as exc:
            result = dict(issues=[f'loader rejected: {exc}'])
        report['images'].append(result)
    return report


def batch(root, h, roundtrip=False):
    """Inventory an extracted artifact after independently checking the ZIP digest."""
    results, issues, failures, layouts = {}, Counter(), {}, Counter()
    for scope in ('', 'candidates', 'batch'):
        for path in sorted((root/scope).glob('*.json')):
            report = json.loads(path.read_bytes())
            apple = report['apple']
            key = str(path.relative_to(root))
            if 'manifest_sha256' not in apple:
                failures[key] = apple.get('status', 'missing manifest')
                continue
            folder = path.parent/'bundles'/path.stem
            result = audit(folder, apple['manifest_sha256'], h)
            h.require(digest((folder/'model.mil').read_bytes()) == report['mil_sha256'], 'MIL mismatch')
            results[key] = result
            for image in result['images']:
                issues.update(image['issues'])
                if 'layout' in image:
                    layout = image['layout']
                    if roundtrip:
                        exercise(layout)
                        layouts['simulated_roundtrips'] += 2*len(layout['surfaces'])
                    layouts['validated_images'] += 1
                    layouts['ports'] += len(layout['surfaces'])
                    layouts['reordered'] += layout['mil_order'] != layout['descriptor_order']
                    layouts['padded_ports'] += sum(t['strides'][2] != t['shape'][3]*2
                                                   for t in layout['surfaces'].values())
    h.require(results, 'no bundles')
    return dict(decoded=len(results), issues=dict(issues), failed=failures, layouts=dict(layouts),
                qualified=False, reports=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('reviewed_sha256', nargs='?')
    parser.add_argument('--inventory', action='store_true')
    parser.add_argument('--roundtrip', action='store_true')
    parser.add_argument('--reader', type=Path, default=Path.home()/'ane/gpt2/hwx.py')
    args = parser.parse_args()
    if args.inventory == bool(args.reviewed_sha256):
        parser.error('choose either --inventory or a reviewed manifest SHA-256')
    h = reader(args.reader)
    if args.roundtrip and not args.inventory:
        parser.error('--roundtrip requires --inventory')
    result = batch(args.folder, h, args.roundtrip) if args.inventory else audit(args.folder, args.reviewed_sha256, h)
    print(json.dumps(result, indent=2))
