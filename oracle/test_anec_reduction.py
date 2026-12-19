"""Width-64 transport tests: no accelerator or real ioctl."""
from hashlib import sha256
import os
from pathlib import Path
import struct

import numpy as np
import pytest

from silicon import anec_reduction as r
from silicon import anec_compat


def package(op, monkeypatch):
    path = Path('build/reduction-packages')/f'{op}.anec'
    if path.exists():
        return path.read_bytes()
    # Minimal synthetic layout for hosted CI. Digest changes are test-local.
    data = bytearray(20992)
    struct.pack_into('<QIIQQII6I', data, 0, 16896, 504, 1, 504, 16384, 1, 1, 2, 0, 0, 0, 1, 1)
    struct.pack_into('<12Q', data, 360, 1, 1, 1, 1, 64, 64, 1, 1, 1, 64, 128, 128)
    struct.pack_into('<10I', data, 4096, 0x2400000, 0, 0x42a, 0, 0xfff86a, 0,
                     0x30009800, 0, 0x24025, 0)
    regs = {0: 0x10040, 0x24: 0x10001, 0x13800: 0x33881, 0x13804: 0x8880,
            0x17800: 0x40000c1, 0x880c: 0x3c800000 if op == 'mean' else 0x3f800000}
    if op == 'max':
        regs.update({0x4800: 4, 0x8800: 2})
    for i in range(4):
        regs[0x1380c+4*i] = 128
        regs[0x17808+4*i] = 64
    cursor = 4136
    for base, count in r.PACKETS:
        struct.pack_into('<I', data, cursor, (count-1) << 26 | base)
        for i in range(count):
            struct.pack_into('<I', data, cursor+4+4*i, regs.get(base+4*i, 0))
        cursor += 4+4*count
    monkeypatch.setitem(r.PACKAGES, op, sha256(data).hexdigest())
    return bytes(data)


@pytest.mark.parametrize('op', r.PACKAGES)
def test_scalar_capture(tmp_path, monkeypatch, op):
    raw = package(op, monkeypatch)
    x = r.inputs()
    assert x.shape == (1096, 64)
    np.testing.assert_array_equal(x[-1024:].ravel(), np.arange(65536))
    with np.errstate(all='ignore'):
        expected = getattr(np, op)(x.view('<f2').astype('d'), axis=1).astype('<f2').view('<u2')
    expected[-1] = 0xfe37  # preserve a specific NaN sign and payload
    offsets = {}
    calls = 0

    def intercept(fd, request, buf):
        nonlocal calls
        if request == 0xc0186441:
            handle = len(offsets)+1
            size = 32768 if handle == 1 else 16384
            assert struct.unpack('<IIQQ', buf) == (0, 0, size, 0)
            offset = offsets[handle] = os.fstat(fd).st_size
            os.ftruncate(fd, offset+size)
            struct.pack_into('<IIQQ', buf, 0, handle, 0, size, offset)
            return 0
        assert request == 0xc0986443
        assert struct.unpack('<QII34I', buf) == (504, 1, 504, 1, 0, 0, 0, 3, 4, *([0]*26), 2, 0)
        i, j = divmod(calls, len(x))
        assert os.pread(fd, 32768, offsets[1]) == raw[4096:].ljust(32768, b'\0')
        assert os.pread(fd, 16384, offsets[2]) == raw[4096:4600].ljust(16384, b'\0')
        assert os.pread(fd, 16384, offsets[4]) == x[j].tobytes()+bytes(16256)
        assert os.pread(fd, 16384, offsets[3]) == bytes([r.FILLS[i]])*16384
        # Only write the low byte for one lane-control row.
        word = int(expected[j]).to_bytes(2, 'little')
        os.pwrite(fd, word[:1] if j == 17 else word+b'\xcc'*62, offsets[3])
        calls += 1
        return 0

    monkeypatch.setattr(r.fcntl, 'ioctl', intercept)
    with (tmp_path/'buffers').open('w+b') as device:
        with pytest.raises(RuntimeError, match='base M1'):
            r.capture_pair(op, raw, device.fileno(), x)
        monkeypatch.setattr(anec_compat, 'require_compatible', lambda fd, package: None)
        pair = r.capture_pair(op, raw, device.fileno(), x)
    assert calls == 2192
    assert pair[:, -1].tolist() == [0xfe37]*2
    data = dict(x=x, op=op, fills=r.FILLS, source='apple,t8103/standalone',
                anec_sha256=r.PACKAGES[op], standalone=pair)
    assert r.compare(data)['fill_mismatches'] == [17]
    pair[:, 17] = 0
    assert r.compare(data)['control_mismatches'] == [17]
    pair[:, 17] = expected[17]
    np.testing.assert_array_equal(pair, np.stack([expected, expected]))
    report = r.compare(data)
    assert not report['control_mismatches'] and not report['fill_mismatches']
    with pytest.raises(ValueError):
        r.compare(dict(data, source='simulation'))


def test_no_allocation_for_bad_requests(monkeypatch):
    raw = package('mean', monkeypatch)
    monkeypatch.setattr(r.fcntl, 'ioctl', lambda *args: pytest.fail('unexpected device access'))
    x = r.inputs()
    for rows in (x[:, :-1], x[:0], x.view('<f2'), x.ravel()):
        with pytest.raises(ValueError, match='64 raw'):
            r.capture_pair('mean', raw, -1, rows)
    for op, bad in [('max', raw), ('mean', raw[:-1]), ('mean', raw+b'\0')]:
        with pytest.raises(ValueError, match='unreviewed'):
            r.capture_pair(op, bad, -1, x)
    cursor = 4136
    offsets = [8, 360, 4098, 4128, 4136, 4600, len(raw)-1]
    for base, count in r.PACKETS:
        for address in (0x13814, 0x17810, 0x880c):
            if base <= address < base+4*count:
                offsets.append(cursor+4+address-base)
        cursor += 4+4*count
    for offset in offsets:
        bad = bytearray(raw)
        bad[offset] ^= 1
        with pytest.raises(ValueError, match='unreviewed'):
            r.capture_pair('mean', bad, -1, x)
        monkeypatch.setitem(r.PACKAGES, 'mean', sha256(bad).hexdigest())
        with pytest.raises(ValueError):
            r.capture_pair('mean', bad, -1, x)
