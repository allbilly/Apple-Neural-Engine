import struct

import pytest

from silicon.ane_task import TD_SIZE, decode


def stream_header(base, words):
    return ((words - 1) << 26) | base


def put(buf, offset, value):
    struct.pack_into('<I', buf, offset, value)


def descriptor():
    buf = bytearray(TD_SIZE)
    put(buf, 0x00, (0x40 << 16) | (1 << 25))          # tid=0, nid=64, eon=1
    put(buf, 0x20, 6 | (1 << 5) | (5 << 6) | (1 << 11) | (4 << 12) | (1 << 17))
    put(buf, 0x28, stream_header(0x1f800, 62))
    put(buf, 0x124, stream_header(0x00000, 16))
    put(buf, 0x128, (1 << 16) | 3)                      # h=1, w=3
    put(buf, 0x130, 0x2a)                               # in_fmt=2, out_fmt=2
    put(buf, 0x134, 64)
    put(buf, 0x138, 64)
    put(buf, 0x13c, (1 << 16) | 2)
    put(buf, 0x144, 0x5000a021)
    put(buf, 0x168, stream_header(0x13800, 28))
    put(buf, 0x1a4, 0x01002031)
    put(buf, 0x1dc, stream_header(0x04800, 18))
    put(buf, 0x228, stream_header(0x08800, 4))
    put(buf, 0x23c, stream_header(0x0c800, 5))
    put(buf, 0x254, stream_header(0x17800, 7))
    put(buf, 0x270, 0x01302031)
    return bytes(buf)


def test_task_descriptor_fields():
    task = decode(descriptor())
    assert task['problems'] == []
    assert task['task']['w0'] == dict(tid=0, nid=0x40, eon=1)
    assert task['task']['w8'] == dict(rbase0=6, rbe0=1, rbase1=5, rbe1=1,
                                     wbase=4, wbe=1, el0_en=0)
    assert task['streams']['kernel'] == dict(base=0x1f800, words=62, offset=0x28, end=0x124)
    assert task['streams']['common'] == dict(base=0, words=16, offset=0x124, end=0x168)
    assert task['streams']['source']['end'] == 0x1dc
    assert task['streams']['destination']['end'] == TD_SIZE


def test_common_fields():
    task = decode(descriptor())
    assert task['common']['in_dim'] == dict(h=1, w=3)
    assert task['common']['out_dim'] == dict(h=1, w=2)
    assert task['common']['ch_cfg'] == dict(in_fmt=2, pad0=2, out_fmt=2)
    assert task['common']['cin'] == 64 and task['common']['cout'] == 64
    assert task['common']['conv_cfg'] == dict(kw=1, kh=1, sx=5, px=0, ox=1, oy=1)


def test_formats():
    task = decode(descriptor())
    assert task['source']['fmt'] == dict(fmt_mode=1, truncate=3, mem_fmt=2, interleave=1)
    assert task['destination']['fmt'] == dict(fmt_mode=1, truncate=3, mem_fmt=2, interleave=1)


def test_short_buffer_rejected():
    with pytest.raises(ValueError, match='short task descriptor'):
        decode(bytes(TD_SIZE - 1))


def test_inconsistent_header_reported():
    buf = bytearray(descriptor())
    put(buf, 0x124, stream_header(0x12345, 16))
    task = decode(bytes(buf))
    assert task['problems'] == [f'common: base 0x12345, expected 0x0']
