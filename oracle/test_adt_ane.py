import struct

import pytest

from silicon import adt_ane


def prop(name, value):
    return (name.encode().ljust(32, b'\0') + struct.pack('<I', len(value)) +
            value + b'\0' * (-len(value) % 4))


def node(props, children=()):
    return (struct.pack('<II', len(props), len(children)) +
            b''.join(prop(key, value) for key, value in props) +
            b''.join(children))


def u32(*values):
    return struct.pack(f'<{len(values)}I', *values)


def tree(reg=None, ranges=None):
    ane = node([('name', b'ane\0'),
                ('ane-type', u32(0x40)),
                ('reg', reg if reg is not None else
                 struct.pack('<QQQQ', 0x6a000000, 0x2000000, 0x3b700000, 0x8c000)),
                ('clock-ids', u32(0x140, 0x141, 0x142)),
                ('clock-gates', u32(0x12e)),
                ('power-gates', u32(0x12e))])
    arm = node([('name', b'arm-io\0'), ('#address-cells', u32(2)),
                ('#size-cells', u32(2)),
                ('ranges', ranges if ranges is not None else
                 struct.pack('<QQQ', 0, 0x200000000, 0x100000000))], [ane])
    return node([('name', b'device-tree\0')], [arm])


def test_parse_paths_and_translation():
    parsed = adt_ane.parse(tree())
    assert set(parsed) == {'/device-tree', '/device-tree/arm-io',
                           '/device-tree/arm-io/ane'}
    mapping = adt_ane.ane_map(parsed)
    assert mapping['ane_type'] == 0x40
    assert mapping['aperture'] == dict(base=0x26A000000, size=0x2000000)
    assert mapping['counter']['config'] == 0x26B90C000
    assert mapping['counter']['descriptors'][0] == 0x26B90C080
    assert mapping['counter']['descriptors'][-1] == 0x26B90C0C8
    assert mapping['clock_ids'] == [0x140, 0x141, 0x142]
    assert mapping['clock_gates'] == mapping['power_gates'] == 0x12E
    assert dict(base=0x23B700000, size=0x8C000) in mapping['regions']


def test_pmgr_gate_and_clock_namespaces():
    parsed = adt_ane.parse(tree())
    def device(key, parent, name, index=0):
        return struct.pack('<4xH4xBB14xH4x16s', parent, index, 0, key, name)

    virtual = device(0x12e, 0x68, b'ANE-SYS-V')
    system = device(0x68, 0, b'ANE_SYS', 14)
    pmgr = parsed['/device-tree/arm-io/pmgr'] = dict(
        devices=virtual + system + device(0x141, 0, b'OTHER'),
        clocks=struct.pack('<BBBBI16s', 0x41, 1, 3, 12, 0, b'PLL2'),
        reg=struct.pack('<QQ', 0x3b700000, 0x8c000))
    pmgr['ps-regs'] = u32(0, 0x400, 0x7fff)
    result = adt_ane.t8103_pmgr(parsed)
    assert result['parent_ps'] == 0x23b700470
    assert result['clock_candidates'] == [dict(selector=0x141, clock_id=12, name='PLL2')]
    pmgr['devices'] = virtual + system + system
    with pytest.raises(ValueError, match='duplicate'):
        adt_ane.t8103_pmgr(parsed)
    pmgr['devices'] = device(0x12e, 0x141, b'ANE-SYS-V') + system
    with pytest.raises(ValueError, match='parent'):
        adt_ane.t8103_pmgr(parsed)


def test_parse_rejects_truncation_and_trailing_bytes():
    with pytest.raises(ValueError, match='truncated'):
        adt_ane.parse(b'\x01\x00')
    with pytest.raises(ValueError, match='trailing'):
        adt_ane.parse(tree() + b'\0')


def test_reg_decoding_rejects_bad_shapes():
    with pytest.raises(ValueError, match='whole number'):
        adt_ane.reg_entries(b'\0' * 12)
    with pytest.raises(ValueError, match='cell counts'):
        adt_ane.reg_entries(b'\0' * 16, address_cells=1)
    with pytest.raises(ValueError, match='triples'):
        adt_ane.ranges_entries(b'\0' * 8)


def test_address_outside_parent_ranges_is_rejected():
    parsed = adt_ane.parse(tree(ranges=struct.pack('<QQQ', 0, 0, 0x1000)))
    with pytest.raises(ValueError, match='outside'):
        adt_ane.ane_map(parsed)


def test_ane_needs_an_aperture_covering_the_counters():
    parsed = adt_ane.parse(tree(reg=struct.pack('<QQ', 0x6a000000, 0x1000)))
    with pytest.raises(ValueError, match='covers'):
        adt_ane.ane_map(parsed)


def test_ane_map_requires_exactly_one_ane_node():
    root = node([('name', b'device-tree\0')])
    with pytest.raises(ValueError, match='one ANE'):
        adt_ane.ane_map(adt_ane.parse(root))
