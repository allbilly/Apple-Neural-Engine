"""Audit GPT-2 task chains and inspect mapped sum intermediates after completion."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import plistlib
import sys

import numpy as np

from silicon.sum32 import MODULE, PROGRAMS, REV, predict, replay_module


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(root):
    """Parse the original HWX bytes without opening a device."""
    gpt = root/'gpt2'
    training = gpt/'training'
    manifest = (training/'kernel-manifest.json').read_bytes()
    require(sha256(manifest).hexdigest() ==
            '9e42b9146e6ab1e618dbd870119efb601928e5e18099eedfa352e139f5cfc3ff',
            'unexpected kernel manifest')
    require(sha256((gpt/'hwx.py').read_bytes()).hexdigest() ==
            '122a3d28810ff76dbf33e4f9a219591fb8bfa5daeee0a9dbe39662bfec2cc22d',
            'unexpected decoder')
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(gpt))
    import hwx
    results = {}
    for record in json.loads(manifest):
        name = record['backend'] + '/' + record['name']
        mil = (training/record['backend']/record['mil']).read_text()
        if not any(op in mil for op in ('reduce_', 'softmax(', 'rsqrt(')):
            continue
        path = training/record['hwx']
        raw = path.read_bytes()
        require(sha256(raw).hexdigest() == record['hwx_sha256'], name)
        container = hwx.parse_container(raw)
        thread = container['thread']
        bars = thread['bars']
        text, = [s for s in container['segments'] if s['name'] == '__TEXT']
        program = raw[text['fileoff']:text['fileoff']+text['filesize']]
        require(sha256(program).hexdigest() == record['task_descriptors_sha256'], name)
        tasks = hwx.parse_tasks(program, thread['td_size'], thread['td_count'])
        require(len(tasks) == record['task_count'], name)
        status = plistlib.loads(path.with_name('model.hwx.status.plist').read_bytes())
        network, = status['NetworkStatusList']
        ports = {}
        for role in ('LiveInputList', 'LiveOutputList'):
            ports[role] = [bars.index(container['symbols'][item['Symbol'].removesuffix('@output')]['addr'])
                           for item in network[role]]
        scratch = {}
        for bank, addr in enumerate(bars):
            if not addr or bank < 3 or any(bank in group for group in ports.values()):
                continue
            seg, = [s for s in container['segments'] if s['vmaddr'] == addr]
            if not seg['name'].startswith('__KERN'):
                require(seg['filesize'] == 0, name)
                scratch[bank] = seg['vmsize']
        selectors = [[(word >> shift) & 31 for word in task['header'][8:]
                      for shift in range(0, 24, 6) if word & (32 << shift)]
                     for task in tasks]
        destinations = [(task['registers'][0x17800], task['registers'][0x17810])
                        for task in tasks]
        require(all(config == 0xc0 for config, _ in destinations[:-1]) and
                destinations[-1][0] & 1 and
                destinations[-1][1] == 2 * np.prod(record['output']), name)
        if scratch:
            width = record['inputs'][0][-1]
            require(scratch == {3: width*64} and selectors == [[4, 3, 0], [3, 5]], name)
            first, last = (task['registers'] for task in tasks)
            require(first[0x1780c] == last[0x13810] == 64 and
                    first[0x17810] == last[0x13814] == width*64, name)
        else:
            require(all(size == 0 for _, size in destinations[:-1]), name)
        results[name] = dict(ports=ports, scratch=scratch, selectors=selectors, destinations=destinations,
                             tasks_sha256=record['task_descriptors_sha256'])
    require(len(results) == 18, 'incomplete kernel audit')
    return results


def markers(width):
    # Each pair of marker words identifies one unique (row, column).
    rows, cols = np.indices((32, width), dtype='<u2')
    yield 'row', rows + 0x3000
    yield 'col', cols + 0x3000
    # Include signed zeros, subnormals and every finite normal encoding at 3072.
    bits = np.arange(0x7c00, dtype='<u2')
    yield 'finite', np.resize(np.stack((bits, bits | 0x8000), axis=1), (32, width))


def capture(root, path):
    import fcntl
    require(not path.exists(), 'choose a new capture path')
    report = audit(root)
    a = replay_module(root)
    saved = dict(module=MODULE, revision=REV, fills=[85, 170])
    with (Path.home()/'ane.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with closing(a.Backend()) as backend:
            for width, (name, digest) in PROGRAMS.items():
                require(backend.records[name]['hwx_sha256'] == digest and
                        report['aneforge/'+name]['scratch'] == {3: width*64}, name)
                k = backend.program(name)
                require(k.scratch == [3] and k.inputs[0]['bank'] == 4 and
                        k.output['bank'] == 5 and k.buffers[3].size == width*64, name)
                saved[f'hwx{width}'] = digest
                def command_hash():
                    return sha256(k.buffers[0].map[:k.tsk_size] + k.bootstrap.map[:k.td_size]).hexdigest()
                initial = command_hash()
                saved[f'command{width}'] = initial
                with np.load(a.ROOT/'aneforge/kernels'/name/'fixture.npz') as fixture:
                    actual = k(fixture['input00']).astype('<f2')
                    require(actual.tobytes() == fixture['output'].tobytes(), 'fixture mismatch')
                for label, x in markers(width):
                    key = f'{width}_{label}'
                    saved[key+'_x'] = x
                    for fill in saved['fills']:
                        k.buffers[4].write(x.tobytes())
                        for bank in (3, 5):
                            buf = k.buffers[bank]
                            buf.write(bytes([fill])*buf.size)
                        a.ioctl(backend.fd, a.SUBMIT, k.request)
                        require(command_hash() == initial, 'command changed')
                        for bank, count in ((3, width*32), (5, width)):
                            saved[f'{key}_{fill}_{bank}'] = np.frombuffer(
                                k.buffers[bank].map, '<u2', count=count).copy()
                    if not np.array_equal(saved[f'{key}_85_5'], saved[f'{key}_170_5']):
                        with path.open('xb') as stream:
                            np.savez_compressed(stream, **saved)
                        raise ValueError(f'{key} output fill disagreement; saved partial archive')
    with path.open('xb') as stream:
        np.savez_compressed(stream, **saved)


def classify(first, second):
    require(first.dtype == second.dtype == '<u2' and first.shape == second.shape,
            'invalid scratch layout')
    stable = first == second
    untouched = (first == 0x5555) & (second == 0xaaaa)
    require((stable | untouched).all(), 'unexpected fill-dependent scratch data')
    return stable


def verify(data):
    require(str(data['module']) == MODULE and str(data['revision']) == REV and
            np.array_equal(data['fills'], [85, 170]), 'unexpected capture')
    for width, (_, digest) in PROGRAMS.items():
        require(str(data[f'hwx{width}']) == digest, 'unexpected HWX')
        for label, x in markers(width):
            key = f'{width}_{label}'
            require(np.array_equal(x, data[key+'_x']), 'markers changed')
            expected = predict(x.view('<f2')).view('<u2')
            for fill in (85, 170):
                raw = data[f'{key}_{fill}_5']
                require(raw.dtype == '<u2' and np.array_equal(raw, expected),
                        f'{key} output fill {fill} mismatch')
            first, second = data[f'{key}_85_3'], data[f'{key}_170_3']
            require(first.shape == (x.size,), 'wrong scratch length')
            stable = classify(first, second)
            yield key, dict(untouched=int((~stable).sum()), stable=int(stable.sum()),
                            transpose_matches=int((stable & (first == x.T.ravel())).sum()),
                            exact_outputs=width)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--hex', type=Path, help='export measured outputs for RTL')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--audit', action='store_true', help='path is the ane checkout')
    mode.add_argument('--capture', type=Path, metavar='ANE_REPO')
    args = parser.parse_args()
    if args.audit:
        print(json.dumps(audit(args.path.resolve()), indent=2))
    else:
        if args.capture:
            capture(args.capture.resolve(), args.path)
        with np.load(args.path) as data:
            rows = []
            for key, result in verify(data):
                print(key, result)
                if args.hex:
                    rows.append(np.column_stack((data[key+'_x'][::-1].T, data[key+'_85_5'])))
            if args.hex:
                np.savetxt(args.hex, np.vstack(rows), fmt='%04x', delimiter='')
