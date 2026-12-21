import json
import struct

import pytest

from silicon import h13_perfcounter as pc


def archive(tmp_path, entries):
    data = bytearray(1024)
    base = 0x1000
    table = base + 0x100
    for index, (name, counter_id, register, stride) in enumerate(entries):
        raw = bytearray(pc.STRIDE)
        raw[:len(name)] = name.encode()
        struct.pack_into('<I', raw, 0x20, counter_id)
        struct.pack_into('<I', raw, 0x28, register)
        struct.pack_into('<I', raw, 0x34, stride)
        start = table - base + index * pc.STRIDE
        data[start:start + pc.STRIDE] = raw
    report = dict(kext='com.apple.driver.AppleH11ANEInterface', kernel_sha256='00' * 32,
                  symbols={pc.TABLE_SYMBOL: hex(table),
                           pc.LIMIT_SYMBOL: hex(table + pc.COUNT * pc.STRIDE)},
                  segments={'__DATA': {'vm': hex(base)}})
    (tmp_path / 'report.json').write_text(json.dumps(report))
    (tmp_path / '__DATA').write_bytes(data)
    return tmp_path


def entries():
    return [(f'COUNTER_{i}', 0x17 + i, 0x190c080 + 8 * i, 0) for i in range(pc.COUNT)]


def test_decode_archive(tmp_path):
    result = pc.decode(archive(tmp_path, entries()))
    assert result['table_vm'] == hex(0x1100)
    assert [e['register'] for e in result['entries']][:2] == [0x190c080, 0x190c088]


def test_activation_requires_h13g_and_exact_image(tmp_path):
    root = archive(tmp_path, entries())
    with pytest.raises(ValueError, match='ane-type'):
        pc.activation(root, 0x20)
    (root / '__TEXT_EXEC').write_bytes(b'other build')
    with pytest.raises(ValueError, match='wrong 25G83 segment'):
        pc.activation(root, 0x40)


def test_rejects_duplicate_ids(tmp_path):
    bad = entries()
    bad[1] = ('DUP', bad[0][1], bad[1][2], 0)
    with pytest.raises(ValueError, match='layout'):
        pc.decode(archive(tmp_path, bad))


def test_rejects_nonzero_stride(tmp_path):
    bad = entries()
    bad[3] = (bad[3][0], bad[3][1], bad[3][2], 8)
    with pytest.raises(ValueError, match='layout'):
        pc.decode(archive(tmp_path, bad))


def test_rejects_misplaced_interior_register(tmp_path):
    bad = entries()
    bad[3] = (bad[3][0], bad[3][1], bad[3][2] + 4, 0)
    with pytest.raises(ValueError, match='layout'):
        pc.decode(archive(tmp_path, bad))
