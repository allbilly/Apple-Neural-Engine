"""The host image must preserve the original cocotb bank ordering and raw bits."""
import hashlib
import struct

import numpy as np
import pytest

from silicon.bulk_replay import corpus, encode, verify


def test_capture_image():
    image = b''.join(encode(*args) for _, *args in corpus())
    assert hashlib.sha256(image).hexdigest() == (
        '9a6798ceca236cfe8b0926bd3b72add88e746bf72d2829713afef2896263f106')


def test_word_order_and_failure():
    x = np.arange(8, dtype='e').reshape(2, 4)
    w = np.arange(16, dtype='e').reshape(4, 4)
    y = np.array([[1, 2, 3, 4], [-1, -2, -3, -4]], dtype='e')
    packet = encode(w, x, y, True)
    assert struct.unpack_from('<III', packet) == (2, 4, 768)
    rows = np.frombuffer(packet, '<f2', count=6*768, offset=12).reshape(6, 768)
    np.testing.assert_array_equal(rows[:, :4], np.vstack([x, w[[0, 2, 1, 3]]]))
    assert not rows[:, 4:].any()
    got = bytearray(packet[-16:])
    got[8] ^= 1
    status = (1542, 7, 1, 4, 0xbc00, 0xbc01)
    assert verify(packet, status, got)['first_index'] == 4
    with pytest.raises(RuntimeError, match='disagrees'):
        verify(packet, (1542, 8, 0, 0xffffffff, 0, 0), got)
    with pytest.raises(ValueError, match='invalid matrix'):
        encode(w[:3], x, y[:, :3], True)
