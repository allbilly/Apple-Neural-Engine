"""Decode the ANE address map from an Apple ADT device tree.

Apple's bootloader passes a flattened ADT tree, not an FDT. The records are::

    node     = u32 property_count, u32 child_count, properties, children
    property = char name[32] (NUL padded), u32 size, value padded to 4

Bit 31 of ``size`` marks a syscfg string reference. Integer cells are stored
little-endian. A ``reg`` property is a list of address/size pairs, each
``#address-cells + #size-cells`` cells wide, in the parent's address space;
the parent's ``ranges`` property translates it.

The 25G83 T8103 ``DeviceTree.mac13g`` member is an IM4P payload with an
LZFSE body. No Apple binary is checked in: extract the ADT payload and pass
it here. This decodes only the ANE node; it performs no device access.
"""
import argparse
import json
import struct
import sys
from pathlib import Path

# H13 counter register offsets inside the ANE register aperture, from the
# T8103 25G83 __DATA descriptor table (ane_driver/docs/freeane-driver-scope.md).
COUNTER_CONFIG = 0x190c000
COUNTER_OFFSETS = (0x190c080, 0x190c088, 0x190c098, 0x190c0a0, 0x190c0a8,
                   0x190c0b0, 0x190c090, 0x190c0b8, 0x190c0c0, 0x190c0c8)


def _cells(value):
    """Little-endian u32 cells."""
    if len(value) % 4:
        raise ValueError('property is not a whole number of cells')
    return list(struct.unpack(f'<{len(value) // 4}I', value))


def _node(data, pos, parent, tree):
    if pos + 8 > len(data):
        raise ValueError(f'truncated node header at {pos:#x}')
    prop_count, child_count = struct.unpack_from('<II', data, pos)
    pos += 8
    props = {}
    for _ in range(prop_count):
        if pos + 36 > len(data):
            raise ValueError(f'truncated property at {pos:#x}')
        name = data[pos:pos + 32].split(b'\0')[0].decode('ascii', 'replace')
        size = struct.unpack_from('<I', data, pos + 32)[0]
        pos += 36
        size &= 0x7FFFFFFF
        if not name or pos + size > len(data):
            raise ValueError(f'invalid property {name!r} at {pos:#x}')
        props[name] = data[pos:pos + size]
        pos += (size + 3) & ~3
    name = props.get('name', b'').split(b'\0')[0].decode('ascii', 'replace')
    path = f'{parent}/{name}' if name else parent
    if path in tree:
        raise ValueError(f'duplicate node {path}')
    tree[path] = props
    for _ in range(child_count):
        pos = _node(data, pos, path, tree)
    return pos


def parse(data):
    """Return ``{path: {property: value}}`` for a complete ADT payload."""
    tree = {}
    end = _node(data, 0, '', tree)
    if end != len(data):
        raise ValueError(f'{len(data) - end} trailing bytes after {len(tree)} nodes')
    return tree


def reg_entries(value, address_cells=2, size_cells=2):
    """Decode a ``reg`` property into ``[(address, size)]``."""
    if (address_cells, size_cells) != (2, 2):
        raise ValueError(f'unsupported cell counts {address_cells}/{size_cells}')
    if len(value) % 16:
        raise ValueError('reg is not a whole number of address/size pairs')
    return [struct.unpack_from('<QQ', value, offset)
            for offset in range(0, len(value), 16)]


def ranges_entries(value):
    """Decode a ``ranges`` property into ``[(child, parent, size)]``."""
    if len(value) % 24:
        raise ValueError('ranges is not a whole number of triples')
    return [struct.unpack_from('<QQQ', value, offset)
            for offset in range(0, len(value), 24)]


def translate(address, ranges):
    """Map an address from a child space into its parent space."""
    for child, parent, size in ranges:
        if child <= address < child + size:
            return address - child + parent
    raise ValueError(f'address {address:#x} is outside the parent ranges')


def ane_map(tree):
    """Return the ANE aperture, counter addresses and clock/power gate IDs."""
    paths = [path for path in tree if path.rsplit('/', 1)[-1] == 'ane']
    if len(paths) != 1:
        raise ValueError(f'expected one ANE node, found {paths}')
    path = paths[0]
    props = tree[path]
    parent = tree[path.rsplit('/', 1)[0]]
    address_cells = _cells(parent.get('#address-cells', b'\0\0\0\2'))[0]
    size_cells = _cells(parent.get('#size-cells', b'\0\0\0\2'))[0]
    ranges = ranges_entries(parent.get('ranges', b''))
    regions = [(translate(address, ranges), size)
               for address, size in reg_entries(props['reg'], address_cells,
                                               size_cells)]
    needed = max([COUNTER_CONFIG] + [offset + 8 for offset in COUNTER_OFFSETS])
    aperture = next((region for region in regions if region[1] >= needed), None)
    if aperture is None:
        raise ValueError('no ANE register region covers the H13 counters')
    base = aperture[0]
    gates = {name: _cells(props[name])[0]
             for name in ('clock-gates', 'power-gates') if name in props}
    return dict(
        node=path,
        ane_type=_cells(props['ane-type'])[0] if 'ane-type' in props else None,
        aperture=dict(base=base, size=aperture[1]),
        regions=[dict(base=address, size=size) for address, size in regions],
        counter=dict(config=base + COUNTER_CONFIG,
                     descriptors=[base + offset for offset in COUNTER_OFFSETS]),
        clock_ids=_cells(props.get('clock-ids', b'')),
        clock_gates=gates.get('clock-gates'),
        power_gates=gates.get('power-gates'),
    )


def t8103_pmgr(tree):
    """Resolve the virtual ANE gate and candidate clock records, never live state.

    Layouts: m1n1 proxyclient/m1n1/adt.py PMGRDevices (u16 IDs),
    PMGRPSRegs and PMGRClocks. Clock perf selectors are distinct from device IDs.
    """
    mapping = ane_map(tree)
    parent = mapping['node'].rsplit('/', 1)[0]
    pmgr = tree[parent + '/pmgr']
    gate = mapping['clock_gates']
    if gate != 0x12e or gate != mapping['power_gates']:
        raise ValueError('unexpected T8103 gate')
    devices = {}
    for row, in struct.iter_unpack('<48s', pmgr['devices']):
        key, = struct.unpack_from('<H', row, 26)
        if key in (gate, 0x68):
            if key in devices:
                raise ValueError('duplicate PMGR device')
            devices[key] = row
    virtual, system = devices.get(gate), devices.get(0x68)
    if (not virtual or not system or virtual[32:].rstrip(b'\0') != b'ANE-SYS-V'
            or virtual[4:8] != struct.pack('<HH', 0x68, 0)
            or system[32:].rstrip(b'\0') != b'ANE_SYS'):
        raise ValueError('unexpected ANE gate parent')
    index, bank = system[10:12]
    groups = list(struct.iter_unpack('<III', pmgr['ps-regs']))
    if bank >= len(groups):
        raise ValueError('missing PMGR group')
    reg, offset, _ = groups[bank]
    regions = reg_entries(pmgr['reg'])
    offset += 8 * index
    if reg >= len(regions) or offset + 4 > regions[reg][1]:
        raise ValueError('PMGR register outside region')
    address = translate(regions[reg][0] + offset, ranges_entries(tree[parent]['ranges']))
    candidates = []
    for idx, block, _, clock_id, _, name in struct.iter_unpack('<BBBBI16s', pmgr['clocks']):
        selector = block << 8 | idx
        if selector in mapping['clock_ids']:
            candidates.append(dict(selector=selector, clock_id=clock_id,
                                   name=name.rstrip(b'\0').decode('ascii')))
    return dict(gate=gate, parent=0x68, parent_ps=address,
                clock_candidates=candidates)


def _hex(value):
    if isinstance(value, dict):
        return {key: _hex(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_hex(item) for item in value]
    return f'{value:#x}' if isinstance(value, int) else value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('adt', type=Path, help='extracted ADT payload')
    parser.add_argument('--json', type=Path, help='write the decoded map here')
    parser.add_argument('--t8103-pmgr', action='store_true', help='include PMGR gate and clock candidates')
    args = parser.parse_args(argv)
    tree = parse(args.adt.read_bytes())
    mapping = ane_map(tree)
    if args.t8103_pmgr:
        mapping['pmgr'] = t8103_pmgr(tree)
    text = json.dumps(_hex(mapping), indent=2) + '\n'
    if args.json:
        args.json.write_text(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
