"""Intercept every request using a temporary file instead of an ANE node."""
from hashlib import sha256
import os
from pathlib import Path
import struct

import numpy as np
import pytest

from silicon import anec_activation as a


def package(case, monkeypatch):
    path = Path('build/activation-packages')/f'unary_{case}.anec'
    if path.exists():
        return path.read_bytes()
    # CI has no external compiler. Pin a synthetic layout in this test only.
    dims, size = a.layout(case)
    _, c, h, w, plane, row = dims
    span = c*plane
    k = 2048 if c > 1 else 128
    data = bytearray(4096+640+k)
    struct.pack_into('<QIIQQII6I', data, 0, 640+k, 628, 1, 628, k, 1, 1,
                     1, 0, 0, 0, size//16384, size//16384)
    for ch in (4, 5):
        struct.pack_into('<6Q', data, 168+48*ch, *dims)
    selector = 0x05024025 if c > 1 else 0x01024025
    struct.pack_into('<10I', data, 4096, 0x02400000, *([0]*7), selector, 0x21)
    pos = 4096+40
    for addr, count in [(0x1f800, 62), (0, 16), (0x13800, 28), (0x4800, 18),
                        (0x8800, 4), (0xc800, 5), (0x17800, 7)]:
        struct.pack_into('<I', data, pos, (count-1) << 26 | addr)
        if addr == 0x13800:
            struct.pack_into('<6I', data, pos+8, 0x8880, 0, row, plane, span, span)
        if addr == 0x17800:
            struct.pack_into('<5I', data, pos+8, 0, row, plane, span, span)
        pos += 4+4*count
    monkeypatch.setitem(a.PACKAGES, case, sha256(data).hexdigest())
    return bytes(data)


@pytest.mark.parametrize('case', list(a.PACKAGES))
def test_dual_fill_transport(case, tmp_path, monkeypatch):
    raw = package(case, monkeypatch)
    dims, alloc = a.validate(case, raw)
    _, channels, height, width, _, _ = dims
    capacity = channels*height*width
    rows = channels*height
    pitch = ((width+31)//32)*32
    offsets = {}
    batches = (65536+capacity-1)//capacity
    calls = 0

    def intercept(fd, op, buf):
        nonlocal calls
        if op == 0xc0186441:
            _, _, size, _ = struct.unpack('<IIQQ', buf)
            offset = os.fstat(fd).st_size
            os.ftruncate(fd, offset+size)
            handle = len(offsets)+1
            offsets[handle] = offset
            struct.pack_into('<IIQQ', buf, 0, handle, 0, size, offset)
            return 0
        assert op == 0xc0986443
        assert struct.unpack('<QII34I', buf) == (628, 1, 628, 1, 0, 0, 0, 3, 4, *([0]*26), 2, 0)
        assert os.pread(fd, 628, offsets[2]) == raw[4096:4096+628]
        assert os.pread(fd, len(raw)-4096, offsets[1]) == raw[4096:]
        fill = a.FILLS[calls//batches]
        assert os.pread(fd, alloc, offsets[3]) == bytes([fill])*alloc
        start = (calls % batches)*capacity
        words = a.X[start:start+capacity]
        expected = np.zeros(alloc//2, '<u2')
        matrix = expected[:rows*pitch].reshape(rows, pitch)
        matrix[:, :width].flat[:len(words)] = words
        assert os.pread(fd, alloc, offsets[4]) == expected.tobytes()
        matrix[:, :width] ^= 0x8000
        # Leave one word untouched to prove the two poisons survive extraction.
        expected[0] = fill*257
        os.pwrite(fd, expected.tobytes(), offsets[3])
        calls += 1
        return 0

    monkeypatch.setattr(a.fcntl, 'ioctl', intercept)
    with (tmp_path/'buffers').open('w+b') as f:
        with pytest.raises(RuntimeError, match='base M1'):
            a.capture_pair(case, raw, f.fileno())
        monkeypatch.setattr(a.anec_compat, 'require_compatible', lambda fd, package: None)
        pair = a.capture_pair(case, raw, f.fileno())
    assert calls == 2*batches
    data = dict(x=a.X, case=case, source='apple,t8103/standalone', fills=a.FILLS,
                standalone=pair, anec_sha256=a.PACKAGES[case])
    assert a.compare(data)['fills']['count'] == batches
    for i, fill in enumerate(a.FILLS):
        expected = a.X ^ 0x8000
        expected[::capacity] = fill*257
        np.testing.assert_array_equal(pair[i], expected)
    pair[1] = pair[0]
    assert not a.compare(data)['fills']['count']


def test_reject_before_allocation(monkeypatch):
    case = 'silu_c64'
    raw = package(case, monkeypatch)
    monkeypatch.setattr(a.fcntl, 'ioctl', lambda *args: pytest.fail('unexpected ioctl'))
    for bad in (raw[:-1], raw+b'\0', bytes(len(raw))):
        with pytest.raises(ValueError, match='digest'):
            a.capture_pair(case, bad, -1)
    with pytest.raises(ValueError, match='digest'):
        a.capture_pair('exp_c64', raw, -1)
    for offset in (8, 168+4*48, 4096+32, 4096+40, 4096+44+18*4):
        bad = bytearray(raw)
        bad[offset+3] ^= 0x80
        # Force structural checks even for an incorrectly approved digest.
        monkeypatch.setitem(a.PACKAGES, case, sha256(bad).hexdigest())
        with pytest.raises(ValueError):
            a.capture_pair(case, bytes(bad), -1)
