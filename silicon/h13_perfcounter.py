"""Decode the H13 performance-counter table from an h13_ipsw archive.

The T8103 kernel extension keeps ten 56-byte descriptors between the
ANEH13_PerfCtr and ANEH13_TLimitConfig symbols. Each starts with a 32-byte
name, followed by a counter ID at 0x20, an MMIO register offset at 0x28 and
a per-instance stride at 0x34. Strictly offline; no device registers are
touched.
"""
import argparse
import json
from pathlib import Path
import struct

STRIDE = 56
COUNT = 10
NAME = 32
TABLE_SYMBOL = '__ZL14ANEH13_PerfCtr'
LIMIT_SYMBOL = '__ZL19ANEH13_TLimitConfig'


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
    args = parser.parse_args()
    print(json.dumps(decode(args.root), indent=2))


if __name__ == '__main__':
    main()
