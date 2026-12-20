import struct

import pytest

from silicon import kernelcache_ane as kc


def image(entries, filetype=kc.MH_FILESET, magic=kc.MH_MAGIC_64):
    """Build a minimal Mach-O with LC_FILESET_ENTRY commands and payloads."""
    commands = b''
    for name, fileoff in entries:
        raw = name.encode() + b'\0'
        size = (32 + len(raw) + 7) & ~7
        commands += struct.pack('<2IQQII', kc.LC_FILESET_ENTRY, size, 0,
                                fileoff, 32, 0)
        commands += raw + b'\0' * (size - 32 - len(raw))
    header = struct.pack('<8I', magic, 0x0100000C, 0, filetype, len(entries),
                         len(commands), 0, 0)
    data = bytearray(header + commands)
    for index, (_, fileoff) in enumerate(entries):
        marker = bytes([0x40 + index]) * 0x20
        if len(data) < fileoff:
            data.extend(b'\0' * (fileoff - len(data)))
        data[fileoff:fileoff + len(marker)] = marker
    return bytes(data)


def test_header_rejects_short_image():
    with pytest.raises(ValueError, match='truncated'):
        kc.header(b'\xcf\xfa\xed')


def test_header_rejects_wrong_magic():
    with pytest.raises(ValueError, match='not a 64-bit'):
        kc.header(image([], magic=0xCAFEF00D))


def test_header_returns_filetype_and_command_count():
    filetype, ncmds = kc.header(image([('a', 0x100), ('b', 0x200)]))
    assert filetype == kc.MH_FILESET
    assert ncmds == 2


def test_fileset_entries_are_sorted_by_offset():
    data = image([('later', 0x300), ('earlier', 0x200)])
    assert kc.fileset_entries(data) == [('earlier', 0x200), ('later', 0x300)]


def test_plain_kernel_has_no_fileset_entries():
    data = image([('ignored', 0x100)], filetype=kc.MH_EXECUTE)
    assert kc.fileset_entries(data) == []


def test_fileset_entries_ignores_other_commands():
    segment = struct.pack('<2I', 0x19, 16) + b'\0' * 8
    raw = b'AppleH11ANEInterface\0'
    size = (32 + len(raw) + 7) & ~7
    entry = struct.pack('<2IQQII', kc.LC_FILESET_ENTRY, size, 0, 0x100, 32, 0)
    entry += raw + b'\0' * (size - 32 - len(raw))
    header = struct.pack('<8I', kc.MH_MAGIC_64, 0x0100000C, 0, kc.MH_FILESET,
                         2, 16 + size, 0, 0)
    assert kc.fileset_entries(header + segment + entry) == [
        ('AppleH11ANEInterface', 0x100)]


def test_bad_command_size_is_rejected():
    header = struct.pack('<8I', kc.MH_MAGIC_64, 0x0100000C, 0, kc.MH_FILESET,
                         1, 8, 0, 0)
    with pytest.raises(ValueError, match='bad load command size'):
        kc.fileset_entries(header + struct.pack('<2I', kc.LC_FILESET_ENTRY, 4))


def test_truncated_load_command_is_rejected():
    header = struct.pack('<8I', kc.MH_MAGIC_64, 0x0100000C, 0, kc.MH_FILESET,
                         1, 8, 0, 0)
    with pytest.raises(ValueError, match='truncated load command'):
        kc.fileset_entries(header + b'\x35\x00')


def test_unterminated_entry_name_is_rejected():
    header = struct.pack('<8I', kc.MH_MAGIC_64, 0x0100000C, 0, kc.MH_FILESET,
                         1, 40, 0, 0)
    command = struct.pack('<2IQQII', kc.LC_FILESET_ENTRY, 40, 0, 0x100, 32, 0)
    with pytest.raises(ValueError, match='unterminated'):
        kc.fileset_entries(header + command + b'abcdefgh')


def test_carve_bounds_entry_by_next_offset():
    data = image([('first', 0x200), ('second', 0x300)])
    name, payload = kc.carve(data, 'first')
    assert name == 'first'
    assert len(payload) == 0x100
    assert payload[:4] == b'@@@@'


def test_carve_last_entry_runs_to_end_of_file():
    data = image([('first', 0x200), ('second', 0x300)])
    name, payload = kc.carve(data, 'second')
    assert name == 'second'
    assert payload == b'A' * 0x20


def test_carve_missing_entry_returns_none():
    assert kc.carve(image([('first', 0x200)]), 'nope') is None


def test_main_reports_plain_kernel(tmp_path, capsys):
    path = tmp_path / 'kernel.release.t6000'
    path.write_bytes(image([], filetype=kc.MH_EXECUTE))
    assert kc.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert 'MH_EXECUTE' in out
    assert 'fileset_entries=0' in out


def test_main_extracts_kext(tmp_path, capsys):
    source = tmp_path / 'kernelcollection'
    source.write_bytes(image([('com.apple.driver.AppleH11ANEInterface',
                               0x200)]))
    out = tmp_path / 'kext' / 'AppleH11ANEInterface'
    assert kc.main([str(source), 'AppleH11ANEInterface', '-o', str(out)]) == 0
    assert out.read_bytes() == b'@' * 0x20
    assert 'carved' in capsys.readouterr().out


def test_main_missing_kext_returns_one(tmp_path, capsys):
    source = tmp_path / 'kernelcollection'
    source.write_bytes(image([('other', 0x200)]))
    assert kc.main([str(source), 'AppleH11ANEInterface']) == 1
    assert 'not found' in capsys.readouterr().out


def test_main_bad_magic_returns_one(tmp_path, capsys):
    source = tmp_path / 'kernel'
    source.write_bytes(image([], magic=0xCAFEF00D))
    assert kc.main([str(source)]) == 1
    assert 'not a 64-bit' in capsys.readouterr().out
