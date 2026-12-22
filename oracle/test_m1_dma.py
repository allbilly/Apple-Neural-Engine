import struct

import numpy as np
import pytest

from silicon.m1_dma import encode


def test_resident_weights_and_physical_output():
    batch = encode(np.ones((2, 4096), '<f2'), np.ones((3, 4096), '<f2'))
    assert len(batch.commands) == 6*64
    assert len(batch.weights) == 3*8192
    assert list(struct.iter_unpack('<5IHHI36x', batch.commands)) == [
        (0x31454e41, 0x1000000 + 8192*i, 0x2000000 + 8192*j,
         0x3000040 + 64*i + 2*j, 128, 0x3c00, 0, 0 if (i,j)==(1,2) else 2)
        for i in range(2) for j in range(3)]
    expected = np.full((2, 3), 4096, '<f2').view('<u2')
    data = bytearray(batch.initial)
    data[64:70] = data[128:134] = b'\x00\x6c'*3
    batch.compare(data, expected)
    for offset in (0, 64, 70, 127, 129, 255):
        bad = data.copy()
        bad[offset] ^= 1
        with pytest.raises(ValueError, match=f'byte {offset}$'):
            batch.compare(bad, expected)
    with pytest.raises(ValueError, match='length'):
        batch.compare(expected.tobytes(), expected)


def test_encoder_rejects_invalid_epilogue_and_shapes():
    x = np.ones((1, 32), '<f2')
    w = np.ones((1, 32), '<f2')
    for kwargs in (dict(gain=-1), dict(gain=0x10000), dict(bias=True),
                   dict(relu=1)):
        with pytest.raises(ValueError, match='invalid epilogue'):
            encode(x, w, **kwargs)
    with pytest.raises(ValueError, match='matrix shape'):
        encode(x, np.ones((1, 16), '<f2'))
    with pytest.raises(ValueError, match='fp16 matrices'):
        encode(x.astype('<f4'), w)
    batch = encode(np.ones((2, 32), '<f2'), np.ones((2, 32), '<f2'))
    with pytest.raises(ValueError, match='expected little-endian'):
        batch.compare(batch.initial, np.zeros((2, 2), '<f4'))
    with pytest.raises(ValueError, match='expected little-endian'):
        batch.compare(batch.initial, np.zeros((1, 2), '<u2'))
