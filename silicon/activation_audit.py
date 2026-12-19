"""Offline cross-check of Apple H13 activation reports and local unary ANECs."""
from hashlib import sha256
import json
from pathlib import Path
import struct
from zipfile import ZipFile

from silicon.activation_probe import OPS
from silicon.anec_activation import PACKAGES, validate
from silicon.anec_compat import QUALIFIED
from silicon.audit_h13 import PACKETS, require


ARCHIVES = {
    15: '7c939ef06afe5dae18f6c842711dfcddf7d363a13ca5ad1bb7dffb2d574e0320',
    26: '15f8c9f468fabb908d6a122e6c2e870f24d2f047eafe519e86366bfd760fb967',
}


def decode(raw, constants):
    """Decode a single task, including kernel DMA ranges and enabled BARs."""
    require(len(raw) in (504, 628), 'task size')
    w = struct.unpack(f'<{len(raw)//4}I', raw)
    pos, regs = 10, {}
    packets = PACKETS if len(raw) == 504 else ((0x1f800, 62), *PACKETS[2:])
    for packet in packets:
        base, count = w[pos] & 0x3ffffff, (w[pos] >> 26)+1
        pos += 1
        require((base, count) == packet and pos+count <= len(w), 'packet extent')
        for i in range(count):
            require(base+4*i not in regs, 'duplicate register')
            regs[base+4*i] = w[pos+i]
        pos += count
    ranges = []
    if len(raw) == 628:
        for i in range(16):
            start, size = regs[0x1f848+4*i], regs[0x1f888+4*i]
            require(start+size <= constants, 'constant bounds')
            if size:
                ranges.append([i, start, size])
    return dict(size=len(raw), sha256=sha256(raw).hexdigest(),
                bars=[(v >> s) & 31 for v in w[8:10] for s in range(0, 24, 6)
                      if v & (32 << s)], kernel_ranges=ranges,
                arithmetic=[regs[k] for k in range(0xc800, 0xc814, 4)],
                reduction=[regs[k] for k in (0x4800, 0x8800, 0x880c)],
                destination=[regs[0x17800], regs[0x17810]])


def task_bytes(task):
    words = [int(v, 16) for v in task['header_words']]
    require(len(words) == 10, 'header size')
    block = {k: v for b in task['blocks'].values() for k, v in b['words'].items()}
    for packet in task['records']:
        base, count = int(packet['address'], 16), packet['count']
        tag = int(packet['header'], 16)
        require(tag == ((count-1) << 26 | base), 'packet tag')
        words.append(tag)
        words.extend(int(block[f'0x{base+4*i:05x}'], 16) for i in range(count))
    require(len(words)*4 == task['size_bytes'], 'decoded task length')
    return struct.pack(f'<{len(words)}I', *words)


def chain(raws, constants, extent):
    result, offset = [], 0
    for i, raw in enumerate(raws):
        header = struct.unpack_from('<10I', raw)
        last = i == len(raws)-1
        require(header[0] & 0xffff == i and bool(header[0] & (1 << 25)) == last,
                'task ID or termination')
        end = offset+len(raw)
        if last:
            require(header[7] == 0 and end == extent, 'task extent')
        else:
            require(end <= header[7] < extent and not header[7] % 16 and
                    (((header[1] >> 16) & 511)+1)*4 == len(raws[i+1]), 'next task')
        result.append(dict(offset=offset, **decode(raw, constants)))
        offset = header[7]
    return result


def apple(report, shape):
    require(report['hardware_execution'] is False and report['apple']['status'] == 'decoded',
            'expected offline compiler report')
    image, = report['apple']['images'].values()
    d = image['descriptor']
    p, c = d['program_descriptor'], d['constant_section']
    tasks = d['task_descriptors']
    require(d['program_count'] == 1 and not d['task_decode_errors'] and
            len(tasks) == p['task_count'] and
            tasks[0]['size_bytes'] == 4*(p['task_words_minus_one']+1), 'program')
    row = (shape[-1]*2+63) & ~63
    plane = row*shape[-2]
    span = plane*shape[1]
    require(d['tensor_descriptors'] == [
        dict(binding=i, element_code=5, shape=shape, strides=[span, plane, row, 2],
             total_bytes=span) for i in (1, 2)], 'tensor layout')
    decoded = chain([task_bytes(t) for t in tasks], c['size'], p['task_section']['size'])
    require(decoded[-1]['destination'] == [0x40000c1, span] and
            all(t['destination'][0] == 0xc0 for t in decoded[:-1]), 'destination DMA')
    return dict(shape=shape, strides=[span, plane, row, 2], constants=c['size'],
                constant_sha256=c['sha256'], prefix=c['prefix_128_sha256'],
                tasks=decoded)


def audit(root):
    local, hosted, prefixes = {}, {}, {}
    for case, digest in PACKAGES.items():
        raw = (root/f'activation-packages/unary_{case}.anec').read_bytes()
        dims, allocation = validate(case, raw)
        constants = raw[4096+640:]
        require(not any(constants[128:]), 'unexpected unary constants')
        op = case.split('_')[0]
        prefix = sha256(constants[:128]).hexdigest()
        require(prefixes.setdefault(op, prefix) == prefix, 'unary prefix')
        local[case] = dict(package=digest, layout=dims, allocation=allocation, prefix=prefix,
                           qualified=any(entry[-1] == digest for entry in QUALIFIED),
                           tasks=chain([raw[4096:4096+628]], len(constants), 628))
    for version, digest in ARCHIVES.items():
        path = root/f'h13-50500212939-{version}.zip'
        require(sha256(path.read_bytes()).hexdigest() == digest, 'compiler archive digest')
        graphs = hosted[version] = {}
        with ZipFile(path) as z:
            for width in (64, 512):
                for op in ('erf', 'softplus', 'rsqrt', 'rsqrt_eps1e6'):
                    name = f'{op}_c{width}'
                    graphs[name] = apple(json.loads(z.read(f'candidates/{name}.json')),
                                         [1, width, 1, 1])
            for k in (1, 256):
                for op in ('control', *OPS):
                    name = f'matmul_k{k}_{op}'
                    graphs[name] = apple(json.loads(z.read(f'candidates/{name}.json')),
                                         [1, 1, 64, k])
    prefixes['erf'] = hosted[26]['erf_c64']['prefix']
    for graphs in hosted.values():
        for name, graph in graphs.items():
            op = name.split('_')[-1] if name.startswith('matmul') else name.split('_')[0]
            if op == 'control':
                continue
            expected = prefixes['exp' if op == 'softplus' else op]
            require(graph['prefix'] == expected, f'lookup prefix: {name}')
    status = {op: dict(standalone_packages=[n for n in local if n.startswith(op+'_')],
                       qualified_packages=[n for n, item in local.items()
                                           if n.startswith(op+'_') and item['qualified']],
                       matmul='multi-task composition' if op == 'softplus' else 'lookup candidate',
                       matmul_packages=[]) for op in OPS}
    return dict(hardware_execution=False, local=local, apple=hosted, prefixes=prefixes,
                inventory=status)


if __name__ == '__main__':
    print(json.dumps(audit(Path('build')), indent=2))
