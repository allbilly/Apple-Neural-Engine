"""Offline FP16 layout checks for the single-input H13 batch. No device I/O."""
from math import prod
import re
import struct


def check(ok, message):
    if not ok:
        raise ValueError(message)


def layout(shape):
    check(len(shape) == 4 and all(type(n) is int and n > 0 for n in shape), 'invalid shape')
    b, c, h, w = shape
    row = (w*2+63)//64*64
    return [c*h*row, h*row, row, 2], b*c*h*row


def pack(shape, logical, fill):
    strides, size = layout(shape)
    check(fill in (0x55, 0xaa) and len(logical) == 2*prod(shape), 'invalid input or fill')
    width = shape[-1]*2
    result = bytearray([fill])*size
    for n, pos in enumerate(range(0, size, strides[2])):
        result[pos:pos+width] = logical[n*width:(n+1)*width]
    return bytes(result)


def unpack(shape, surface, fill):
    strides, size = layout(shape)
    check(fill in (0x55, 0xaa) and len(surface) == size, 'invalid surface')
    width, pitch = shape[-1]*2, strides[2]
    padding = bytes([fill])*(pitch-width)
    result = bytearray()
    for pos in range(0, size, pitch):
        check(surface[pos+width:pos+pitch] == padding, 'modified row padding')
        result.extend(surface[pos:pos+width])
    return bytes(result)


def records(data):
    """Read the names omitted by the JSON decoder, cross-checking the duplicate symbol."""
    count, length = struct.unpack_from('<II', data, 16)
    pos, end = 32, 32+length
    check(end <= len(data), 'truncated commands')
    for _ in range(count):
        check(pos+8 <= end, 'truncated command')
        cmd, size = struct.unpack_from('<II', data, pos)
        check(size >= 8 and pos+size <= end, 'command length')
        raw = data[pos:pos+size]
        pos += size
        if cmd != 4 or struct.unpack_from('<I', raw, 8)[0] != 3:
            continue
        start, label = struct.unpack_from('<QI', raw, 24)
        check(120 <= start < label < size and raw[start:label] == b'main\0', 'entry name')
        symbol, name, tail = raw[label:].split(b'\0', 2)
        binding = struct.unpack_from('<I', raw, 20)[0]
        check(binding in (1, 2) and name and not any(tail) and
              symbol == name+(b'@output' if binding == 2 else b''), 'tensor symbol')
        yield name.decode('ascii'), dict(binding=binding, element_code=struct.unpack_from('<I', raw, 36)[0],
            shape=list(struct.unpack_from('<4I', raw, 40)),
            strides=list(struct.unpack_from('<4Q', raw, 80)),
            total_bytes=struct.unpack_from('<Q', raw, 112)[0])
    check(pos == end, 'command table length')


def validate(data, container, mil, tensors, sizes, ports):
    shapes = {name: list(map(int, dims.split(','))) for dims, name in
              re.findall(r'tensor<fp16, \[([\d, ]+)\]> (\w+)', mil)}
    returns, = re.findall(r'->\s*\(([^)]+)\)', mil)
    names = ['x']+[s.strip() for s in returns.split(',')]
    check(len(names) == len(set(names)) == len(tensors) and len(names) in (2, 6), 'port count')
    found = {}
    bars = container['thread']['bars']
    intervals = []
    for (name, t), decoded in zip(records(data), tensors, strict=True):
        check(t == decoded and t['element_code'] == 5, 'tensor decode')
        check(name in names and name not in found and (name == 'x') == (t['binding'] == 1),
              'port name or role')
        shape = t['shape']
        check(shape == [1]*(4-len(shapes[name]))+shapes[name], 'MIL shape')
        strides, size = layout(shape)
        check(t['strides'] == strides and t['total_bytes'] == size, 'padded layout')
        sym = container['symbols'][name]
        addr = sym['addr']
        check(sym['section'] > 0 and addr and bars.count(addr) == 1, 'ambiguous port BAR')
        bank = bars.index(addr)
        section = container['sections'][sym['section']-1]
        kind = '__const' if name == 'x' else '__data'
        check(section['segment'] == '__FVMLIB' and section['name'] == kind and
              section['addr'] == addr and section['size'] == size and
              bank in sizes and size <= sizes[bank], 'port allocation')
        check(all(addr+sizes[bank] <= lo or addr >= hi for lo, hi in intervals), 'port overlap')
        intervals.append((addr, addr+sizes[bank]))
        found[name] = dict(bank=bank, **t)
    check(set(found) == set(names), 'missing port')
    if ports:
        check(len(ports) == len(found) and {p['name'] for p in ports} == set(found), 'status names')
        for p in ports:
            t = found[p['name']]
            check((p['role'] == 'LiveInputList') == (t['binding'] == 1) and p['bank'] == t['bank']
                  and p['shape'] == t['shape'] and p['strides'] == t['strides'][2::-1],
                  'status layout')
    return dict(mil_order=names, descriptor_order=list(found), surfaces=found)


def exercise(layout):
    """Round-trip distinct byte patterns in MIL order through simulated BARs."""
    surfaces = layout['surfaces']
    for fill in (0x55, 0xaa):
        buffers = {}
        for index, name in enumerate(layout['descriptor_order']):
            t = surfaces[name]
            size = 2*prod(t['shape'])
            pattern = bytes(range(256))
            offset = 31*index
            raw = (pattern*((size+offset+255)//256))[offset:offset+size]
            buffers[t['bank']] = pack(t['shape'], raw, fill)
        for name in layout['mil_order']:
            t = surfaces[name]
            raw = unpack(t['shape'], buffers[t['bank']], fill)
            offset = 31*layout['descriptor_order'].index(name)
            check(raw == bytes((i+offset) & 255 for i in range(len(raw))), 'surface round trip')
