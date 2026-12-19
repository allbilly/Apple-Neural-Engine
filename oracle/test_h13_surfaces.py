"""Synthetic H13 surfaces, independent of downloaded compiler artifacts."""
import struct

import pytest

from silicon.h13_surfaces import exercise, pack, unpack, validate


@pytest.mark.parametrize('width', [1, 31, 32, 33, 48, 64, 65, 1025])
@pytest.mark.parametrize('fill', [85, 170])
def test_padded_words(width, fill):
    shape = [2, 3, 4, width]
    row = (b'\x00\x80\x01\x7c'*width)[:2*width]
    logical = row*24
    surface = pack(shape, logical, fill)
    padding = (-len(row)) % 64
    assert surface == (row+bytes([fill])*padding)*24
    assert unpack(shape, surface, fill) == logical
    if padding:
        with pytest.raises(ValueError, match='padding'):
            unpack(shape, surface[:-1]+b'\0', fill)
    with pytest.raises(ValueError, match='surface'):
        unpack(shape, surface[:-2], fill)


def fixture():
    names = ['x', 'a', 'b', 'c', 'd', 'e']
    shape = [1, 1, 2, 3]
    bars = [0]*4
    symbols, sections, tensors, commands = {}, [], [], []
    for i, name in enumerate(names):
        binding = 1 if i == 0 else 2
        addr = 16384*(i+1)
        bars.append(addr)
        symbols[name] = dict(addr=addr, section=i+1)
        sections.append(dict(name='__const' if i == 0 else '__data', segment='__FVMLIB',
                             addr=addr, size=128))
        desc = dict(binding=binding, element_code=5, shape=shape, strides=[128, 128, 64, 2],
                    total_bytes=128)
        tensors.append(desc)
        label = name if binding == 1 else name+'@output'
        text = ('main\0'+label+'\0'+name+'\0').encode()
        raw = bytearray(120)+text
        struct.pack_into('<III', raw, 0, 4, len(raw), 3)
        struct.pack_into('<IQII4I', raw, 20, binding, 120, 125, 5, *shape)
        struct.pack_into('<5Q', raw, 80, *desc['strides'], 128)
        commands.append(raw)
    data = bytearray(32)+b''.join(commands)
    struct.pack_into('<II', data, 16, len(names), len(data)-32)
    mil = '\n'.join(f'tensor<fp16, {shape}> {n}' for n in names)+' -> (c, a, b, e, d)'
    container = dict(thread=dict(bars=bars), symbols=symbols, sections=sections)
    return data, container, mil, tensors, {i: 16384 for i in range(4, 10)}, []


def test_reordered_outputs():
    layout = validate(*fixture())
    assert layout['mil_order'] != layout['descriptor_order']
    assert [layout['surfaces'][n]['bank'] for n in layout['mil_order']] == [4, 7, 5, 6, 9, 8]
    exercise(layout)


@pytest.mark.parametrize('damage', ['stride', 'name', 'section', 'duplicate', 'overlap', 'status', 'size'])
def test_reject_bad_surface(damage):
    data, c, mil, tensors, sizes, ports = fixture()
    if damage == 'stride':
        struct.pack_into('<Q', data, 32+96, 6)
        tensors[0]['strides'][2] = 6
    elif damage == 'name':
        data[32+125] = ord('z')
    elif damage == 'section':
        c['sections'][1]['size'] = 12
    elif damage == 'duplicate':
        mil = mil.replace('e, d', 'd, d')
    elif damage == 'overlap':
        sizes[4] += 1
    elif damage == 'size':
        sizes[8] = 127
    else:
        ports.append(dict(name='x'))
    with pytest.raises(ValueError):
        validate(data, c, mil, tensors, sizes, ports)
