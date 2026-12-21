"""Decode the H13 performance-counter table from an h13_ipsw archive.

The T8103 kernel extension keeps ten 56-byte descriptors between the
ANEH13_PerfCtr and ANEH13_TLimitConfig symbols. Each starts with a 32-byte
name, followed by a counter ID at 0x20, an MMIO register offset at 0x28 and
a per-instance stride at 0x34. Strictly offline; no device registers are
touched.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

STRIDE = 56
COUNT = 10
NAME = 32
TABLE_SYMBOL = '__ZL14ANEH13_PerfCtr'
LIMIT_SYMBOL = '__ZL19ANEH13_TLimitConfig'
CONFIG_SYMBOL = '__ZL20ANEH13_PerfCtrConfig'


def activation(root, ane_type):
    """Verify the specific 25G83 h13g control flow. No hardware operations."""
    if ane_type != 0x40:
        raise ValueError('expected T8103 ADT ane-type 0x40')
    root = Path(root)
    report = json.loads((root / 'report.json').read_text())
    segments = {}
    for name, digest in {
            '__TEXT_EXEC': 'a841d7eb73ba84d97f2d8b18d8f3d50efdc8cfaca2121b3f54a590d54d70e9a8',
            '__TEXT': 'b233b0797ed08b108ed726a3592528d28863e266deaed1ace9530f455d8b758b',
            '__DATA': '7fee17e776e42a51c07b0d2a97378fefe3f1a71307cc70b9130963c7413be7e4',
    }.items():
        blob = (root / name).read_bytes()
        if sha256(blob).hexdigest() != digest:
            raise ValueError(f'wrong 25G83 segment: {name}')
        segments[name] = (int(report['segments'][name]['vm'], 16) & 0xffffffff, blob)

    def at(name, addr, fmt):
        base, blob = segments[name]
        if not 0 <= addr - base <= len(blob) - struct.calcsize(fmt):
            raise ValueError(f'address outside {name}')
        return struct.unpack_from(fmt, blob, addr - base)

    # Check the branch and stores at the cited PCs, including the distinct
    # power-up success and teardown writes to device + 0x3764.
    for addr, words in {
            0x92affa4: (0x7101011f, 0x5400ad40),  # cmp #0x40; b.eq h13g
            0x92b1550: (0xb90002a8,),             # device + 0xe030
            0x92b15cc: (0xd00198a8, 0x91352108, 0xf91b8668),
            0x9276214: (0x5286ec88, 0x8b080018),  # x24 = device + 0x3764
            0x9276bf8: (0x52800028, 0x39000308),  # strb 1, [x24]
            0x9276dec: (0x5286e0c8, 0x8b080298),  # x24 = device + 0x3706
            0x9277420: (0x39017b1f,),             # strb 0, [x24, #94]
            0x92bb1f0: (0x7100fd1f, 0x5400044c),  # cmp #0x3f; b.gt
            0x92baa8c: (0x52800023, 0x94000503),  # Start, w3=1
            0x92bb330: (0x52800023, 0x940002da),  # Stop, w3=1
            0x92bbea8: (0xf8214902, 0x34000083, 0x8b090108, 0xf940011f),
    }.items():
        if at('__TEXT_EXEC', addr, f'<{len(words)}I') != words:
            raise ValueError(f'unexpected instruction at {addr:#x}')
    config = int(report['symbols'][CONFIG_SYMBOL], 16) & 0xffffffff
    table = int(report['symbols'][TABLE_SYMBOL], 16) & 0xffffffff
    if (config != 0xc5c7d48 or table != config + 32 or
            at('__TEXT', 0x748b997, '9s') != (b'ane-type\0',) or
            at('__TEXT', 0x748b9e7, '5s') != (b'h13g\0',) or
            at('__TEXT', 0x7490f88, '<II') != (1, COUNT)):
        raise ValueError('wrong h13g tables')
    register, start, stop, flags = at('__DATA', config, '<4Q')
    if (register, start, stop, flags) != (0x190c000, 0xfff00000fff, 0xfff, 0):
        raise ValueError('unexpected config entry')
    return dict(ane_type=hex(ane_type), family='h13g', register=hex(register),
                start=hex(start), stop=hex(stop), readback_bits=64,
                power_flag=dict(offset='0x3764', set_pc='0x9276bfc', clear_pc='0x9277420'),
                linux_write_verified=False)


def descriptors(data, offset):
    """Decode ten descriptors and check the frozen table invariants."""
    if offset < 0 or offset + COUNT * STRIDE > len(data):
        raise ValueError('descriptor table outside the segment')
    entries = []
    for index in range(COUNT):
        raw = data[offset + index * STRIDE:offset + (index + 1) * STRIDE]
        name = raw[:NAME].split(b'\0')[0].decode('ascii')
        counter_id, _, register, _, _, stride = struct.unpack_from('<6I', raw, NAME)
        entries.append(dict(name=name, id=counter_id, register=register, stride=stride))
    ids = [entry['id'] for entry in entries]
    registers = [entry['register'] for entry in entries]
    if (not all(entry['name'] for entry in entries) or len(set(ids)) != COUNT
            or not all(entry['stride'] == 0 for entry in entries)
            or sorted(ids) != list(range(0x17, 0x17 + COUNT))
            or any(reg != 0x190c080 + (cid - 0x17) * 8
                   for cid, reg in zip(ids, registers))):
        raise ValueError('unexpected H13 descriptor layout')
    return entries


def decode(root):
    """Read ``report.json`` and ``__DATA`` from an h13_ipsw output directory."""
    root = Path(root)
    report = json.loads((root / 'report.json').read_text())
    symbols = report['symbols']
    segment = report['segments']['__DATA']
    base = int(segment['vm'], 16)
    first = int(symbols[TABLE_SYMBOL], 16)
    last = int(symbols[LIMIT_SYMBOL], 16)
    if last - first != COUNT * STRIDE:
        raise ValueError('unexpected H13 table extent')
    data = (root / '__DATA').read_bytes()
    return dict(kext=report['kext'], kernel_sha256=report['kernel_sha256'],
                table_vm=hex(first), entries=descriptors(data, first - base))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='h13_ipsw output directory')
    parser.add_argument('--adt', type=Path, help='also verify 25G83 activation against an extracted T8103 ADT')
    args = parser.parse_args()
    result = decode(args.root)
    if args.adt:
        from silicon.adt_ane import ane_map, parse
        mapping = ane_map(parse(args.adt.read_bytes()))
        if mapping['counter']['config'] != 0x26b90c000:
            raise ValueError('wrong T8103 counter window')
        result['activation'] = activation(args.root, mapping['ane_type'])
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
