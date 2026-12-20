"""List or carve KEXTs from a macOS kernel collection (MH_FILESET).

Kernel collections and the per-SoC ``kernel.release.*`` files are Mach-O
images, but only a kernel collection is an ``MH_FILESET`` that embeds KEXTs as
``LC_FILESET_ENTRY`` load commands. ``MH_FILESET`` is a file type, not a magic
number: the 64-bit little-endian magic is ``0xfeedfacf`` and the file type
field carries ``0xc``. Reporting the difference honestly keeps the
ane-compiler probe from claiming a parse error on a plain kernel.
"""
import argparse
import struct
import sys
from pathlib import Path

MH_MAGIC_64 = 0xFEEDFACF
MH_EXECUTE = 0x2
MH_FILESET = 0xC
LC_FILESET_ENTRY = 0x80000035
HEADER = struct.Struct('<8I')
FILE_TYPES = {MH_EXECUTE: 'MH_EXECUTE', MH_FILESET: 'MH_FILESET'}


def header(data):
    """Return ``(filetype, ncmds)`` after checking the 64-bit Mach-O magic."""
    if len(data) < HEADER.size:
        raise ValueError(f'truncated Mach-O header ({len(data)} bytes)')
    magic, _, _, filetype, ncmds, _, _, _ = HEADER.unpack_from(data)
    if magic != MH_MAGIC_64:
        raise ValueError(
            f'not a 64-bit little-endian Mach-O (magic 0x{magic:08x})')
    return filetype, ncmds


def fileset_entries(data):
    """Return ``[(name, fileoff)]`` sorted by offset; empty if not a fileset."""
    filetype, ncmds = header(data)
    if filetype != MH_FILESET:
        return []
    cursor = HEADER.size
    entries = []
    for _ in range(ncmds):
        if cursor + 8 > len(data):
            raise ValueError('truncated load command')
        cmd, size = struct.unpack_from('<2I', data, cursor)
        if size < 8 or cursor + size > len(data):
            raise ValueError(f'bad load command size {size} at 0x{cursor:x}')
        if cmd == LC_FILESET_ENTRY:
            if size < 32:
                raise ValueError(f'short LC_FILESET_ENTRY ({size} bytes)')
            _, _, _, fileoff, nameoff, _ = struct.unpack_from(
                '<2IQQII', data, cursor)
            end = data.find(b'\0', cursor + nameoff)
            if end < 0:
                raise ValueError('unterminated fileset entry name')
            name = data[cursor + nameoff:end].decode('ascii', 'replace')
            entries.append((name, fileoff))
        cursor += size
    entries.sort(key=lambda entry: entry[1])
    return entries


def carve(data, wanted):
    """Return ``(name, payload)`` for the first entry containing ``wanted``.

    This returns only the range up to the next header. Kernel collections
    can store code, data and symbols in separate, non-contiguous segments.
    """
    entries = fileset_entries(data)
    for index, (name, fileoff) in enumerate(entries):
        if wanted not in name:
            continue
        end = entries[index + 1][1] if index + 1 < len(entries) else len(data)
        return name, data[fileoff:end]
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kernel', type=Path, help='Mach-O kernel or collection')
    parser.add_argument('kext', nargs='?', help='entry name substring to carve')
    parser.add_argument('-o', '--out', type=Path, help='output file for the kext')
    args = parser.parse_args(argv)
    data = args.kernel.read_bytes()
    try:
        filetype, ncmds = header(data)
        entries = fileset_entries(data)
    except ValueError as exc:
        print(f'{args.kernel}: {exc}')
        return 1
    kind = FILE_TYPES.get(filetype, f'filetype 0x{filetype:x}')
    print(f'{args.kernel}: {kind} ncmds={ncmds} fileset_entries={len(entries)}')
    for index, (name, fileoff) in enumerate(entries):
        end = entries[index + 1][1] if index + 1 < len(entries) else len(data)
        print(f'fileset_entry[{index}] {name} fileoff=0x{fileoff:x}..0x{end:x}')
    if args.kext is None:
        return 0
    found = carve(data, args.kext)
    if found is None:
        print(f'{args.kext} not found in fileset entries')
        return 1
    name, payload = found
    if args.out is None:
        print(f'carved {name} ({len(payload)} bytes); use -o to save')
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(payload)
    print(f'carved {name} -> {args.out} ({len(payload)} bytes)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
