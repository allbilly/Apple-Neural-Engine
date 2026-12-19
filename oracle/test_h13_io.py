import numpy as np
import pytest

from silicon import h13_io as io
from silicon.h13_surfaces import layout


def sample(kind='layernorm'):
    names = io.STAGED[kind]
    order = ['x', *sorted(names)]
    surfaces, sizes = {}, {}
    for bank, name in enumerate(order, 4):
        shape = [1, 1, 2, 3 if name in ('x', 'centered', 'squared') else 1]
        strides, size = layout(shape)
        surfaces[name] = dict(binding=1 if name == 'x' else 2, bank=bank, shape=shape,
                              strides=strides, total_bytes=size)
        sizes[bank] = size+64
    image = dict(layout=dict(surfaces=surfaces, mil_order=['x', *names], descriptor_order=order),
                 buffers=sizes)
    x = np.array([0, 0x8000, 0x7c01, 0xfc00, 1, 0xffff], '<u2').reshape(1, 1, 2, 3)
    snapshots = {fill: io.prepare(image, x, fill) for fill in io.FILLS}
    for banks in snapshots.values():
        for name in names:
            t = surfaces[name]
            bank = t['bank']
            data = bytearray(banks[bank])
            for start in (0, 64):
                for i in range(t['shape'][-1]):
                    data[start+2*i:start+2*i+2] = bytes([bank, 0x7c])
            banks[bank] = bytes(data)
    return f'D_{kind}_staged', image, x, snapshots


@pytest.mark.parametrize('kind', list(io.STAGED))
def test_stage_order_and_raw_bits(kind):
    case, image, x, snapshots = sample(kind)
    assert snapshots[85][4] == snapshots[170][4]
    assert snapshots[85][4][64:70] == x.tobytes()[6:]
    result = io.extract(case, image, x, snapshots)
    assert tuple(result) == io.STAGED[kind]
    for name, words in result.items():
        assert words.dtype == '<u2'
        assert np.all(words == 0x7c00+image['layout']['surfaces'][name]['bank'])
    assert io.simulate(case, image, x) == sum(v.size for v in result.values())


@pytest.mark.parametrize('damage', ['missing_fill', 'missing_bank', 'unwritten', 'swapped',
                                    'input', 'tail', 'padding', 'one_bit', 'short', 'alias',
                                    'stage_name', 'wrong_shape', 'wrong_type'])
def test_fail_closed(damage):
    case, image, x, snapshots = sample()
    banks = snapshots[170]
    if damage == 'missing_fill':
        del snapshots[85]
    elif damage == 'missing_bank':
        del banks[5]
    elif damage == 'unwritten':
        for fill in io.FILLS:
            snapshots[fill][5] = bytes([fill])*192
    elif damage == 'swapped':
        banks[6], banks[7] = banks[7], banks[6]
    elif damage == 'short':
        banks[5] = banks[5][:-1]
    elif damage == 'alias':
        image['layout']['surfaces']['centered']['bank'] = 4
    elif damage == 'stage_name':
        image['layout']['mil_order'][2] = 'unknown'
    elif damage == 'wrong_shape':
        x = x.reshape(6)
    elif damage == 'wrong_type':
        x = x.astype('f4')
    else:
        bank = 4 if damage == 'input' else 5
        pos = dict(input=0, tail=128, padding=63, one_bit=0)[damage]
        buf = bytearray(banks[bank])
        buf[pos] ^= 1
        banks[bank] = bytes(buf)
    with pytest.raises(ValueError):
        io.extract(case, image, x, snapshots)


def test_exhaustive_unary_and_matmul_tiles():
    for case, shape in [('C_exp_c64', [1, 64, 1, 1]), ('matmul_k256_control', [1, 1, 64, 256])]:
        words = np.concatenate([x.ravel() for _, x in io.inputs(case, shape, {}, {})])
        assert np.array_equal(words, np.arange(65536, dtype='<u2'))
