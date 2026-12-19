"""Static audit of the decoded H13 reduction sweep. Never opens a device."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import struct


CORPUS = '67780897d431e437b54f908949e0d59bd04ac482ef05cb43a9b64b9802936205'
PACKETS = ((0x1f800, 18), (0x1f8c8, 12), (0, 16), (0x13800, 28),
           (0x4800, 18), (0x8800, 4), (0xc800, 5), (0x17800, 7))


def require(ok, label):
    if not ok:
        raise ValueError(label)


def surface(shape, binding):
    n, c, h, w = shape
    row = max(64, 2*w)
    plane = row*h
    return dict(binding=binding, element_code=5, shape=shape,
                strides=[plane*c, plane, row, 2], total_bytes=n*c*plane)


def decode(task, index, count):
    header = [int(w, 16) for w in task['header_words']]
    last = index == count-1
    require(len(header) == 10 and header[0] & 0xffff == index
            and bool(header[0] & (1 << 25)) == last and not header[6] & (1 << 24),
            'task identity or termination')
    require(header[7] == (0 if last else (index+1)*512)
            and (header[1] >> 16) == (0 if last else 125), 'task chain')
    banks = sorted({(w >> s) & 31 for w in header[8:] for s in range(0, 24, 6)
                    if w & (32 << s)})
    regs = {}
    for base, block in task['blocks'].items():
        for address, word in block['words'].items():
            a = int(address, 16)
            require(a not in regs and a & ~0x7ff == int(base, 16), 'register block')
            regs[a] = int(word, 16)
    words = header.copy()
    for record, (base, size) in zip(task['records'], PACKETS, strict=True):
        tag = ((size-1) << 26) | base
        require(int(record['address'], 16) == base and record['count'] == size
                and int(record['header'], 16) == tag, 'packet header')
        words.append(tag)
        for a in range(base, base+4*size, 4):
            require(a in regs, 'missing register')
            words.append(regs[a])
    require(len(regs) == sum(n for _, n in PACKETS)
            and task['size_bytes'] == 4*len(words) == 504, 'packet coverage')
    return struct.pack('<126I', *words), regs, banks


def audit(d):
    require(d['target'] == 'h13' and d['family'] == 'reduction' and d['error'] is None
            and d['weights'] == {'storage': 'none'}, 'compiler target or weights')
    p = d['parameters']
    op, axes, shape = p['operation'], p['axes'], p['shape']
    require(op in ('reduce_sum', 'reduce_mean', 'reduce_max')
            and axes and sorted(set(axes)) == axes and set(axes) <= {1, 2, 3}
            and len(shape) == 4 and shape[0] == 1 and min(shape) > 0, 'parameters')
    extent = math.prod(shape[i] for i in axes)
    logical = [1 if i in axes else n for i, n in enumerate(shape)
               if p['keep_dims'] or i not in axes]
    mil = d['mil']
    require(f'(tensor<fp16, {shape}> x)' in mil and f'>({axes})' in mil
            and f'tensor<fp16, {logical}> y = {op}(x = x, axes = axes, keep_dims = '
            f'bool({str(p["keep_dims"]).lower()}))' in mil, 'MIL signature')
    ports = [surface(shape, 1), surface([1]*(4-len(logical))+logical, 2)]
    require(d['tensor_descriptors'] == ports, 'FP16 surface layout')
    constants = d['constant_section']
    require(constants['size'] == 16384 and constants['nonzero_bytes'] == 0
            and constants['sha256'] == sha256(bytes(16384)).hexdigest(), 'constant section')
    prog = d['program_descriptor']
    count = len(d['task_descriptors'])
    require(prog['code'] == 538 and prog['kind'] == 1 and prog['command_size'] == 2176
            and prog['task_count'] == count and 1 <= count <= 3
            and prog['task_words_minus_one'] == 125, 'program descriptor')
    text = int(prog['text_address'], 16)
    require(int(prog['constant_address'], 16) == text+512*count, 'text extent')
    addresses = [int(a, 16) for a in prog['resource_addresses']]
    tasks = [decode(t, i, count) for i, t in enumerate(d['task_descriptors'])]
    banks = [b for _, _, b in tasks]
    scratch = 16384 if any(3 in b for b in banks) else 0
    require(addresses[2:] == [0]*3 and addresses[0] == 0x30000000+scratch
            and addresses[0]+ports[0]['total_bytes'] <= addresses[1]
            and addresses[1]+ports[1]['total_bytes'] <= text, 'resource layout')
    require(4 in banks[0] and 5 in banks[-1], 'external BAR selectors')
    if op == 'reduce_mean' and extent > 1:
        scale, = struct.unpack('<I', struct.pack('<f', 1/extent))
        require(any(r[0x880c] == scale for _, r, _ in tasks), 'mean divisor')
    direct = True
    for port, (_, regs, _), base in zip(ports, [tasks[0], tasks[-1]], [0x1380c, 0x17808]):
        batch, plane, row, _ = port['strides']
        direct &= [regs[base+i*4] for i in range(4)] == [row, plane, batch, batch]
    if extent == 1:
        category = 'singleton'
    elif count > 1:
        category = 'multi_task'
    elif not direct:
        category = 'noncanonical_dma'
    else:
        require(banks == [[4, 5]], 'unexpected single-task BARs')
        category = 'direct_stride_candidate'
    return dict(case=d['case'], operation=op, axes=axes, extent=extent, ports=ports,
                category=category, banks=banks, scratch_bytes=scratch, tasks=count,
                hwx_sha256=d['hwx_sha256'],
                task_sha256=sha256(b''.join(t[0] for t in tasks)).hexdigest())


def sweep(root):
    digest = sha256()
    rows = []
    for path in sorted(root.glob('reduce_probe_*.json')):
        raw = path.read_bytes()
        digest.update(sha256(raw).digest())
        d = json.loads(raw)
        require(path.stem == d['case'], 'case name')
        try:
            rows.append(audit(d))
        except ValueError as exc:
            raise ValueError(f'{path.name}: {exc}') from exc
    require(len(rows) == 108 and digest.hexdigest() == CORPUS, 'incomplete or changed H13 corpus')
    return dict(source='decoded compiler records', corpus_sha256=CORPUS,
                runtime_placement_verified=False, replay_approved=[],
                categories=Counter(r['category'] for r in rows),
                task_count=sum(r['tasks'] for r in rows), cases=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    print(json.dumps(sweep(parser.parse_args().root), indent=2))
