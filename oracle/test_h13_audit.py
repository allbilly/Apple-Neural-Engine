"""Static checks only; the compiler checkout is optional in hosted CI."""
import json
from pathlib import Path
import struct

import pytest

from silicon.audit_h13 import PACKETS, audit, decode, surface, sweep
from silicon.compare_h13 import compare, probe
from silicon.reconstruct_h13 import check_task, mutations, direct_layout


def test_asymmetric_direct_layout():
    desc = dict(case='channel', ports=[surface([1, 1024, 1, 1], 1), surface([1]*4, 2)])
    prog = {}
    raw = bytearray(20992)
    for key, bar, c, tiles in [('inputs', 5, 1024, 4), ('outputs', 4, 1, 1)]:
        layout = [1, c, 1, 1, 64, 64]
        struct.pack_into('<6Q', raw, 168+48*bar, *layout)
        struct.pack_into('<I', raw, 40+4*bar, tiles)
        prog[key] = [dict(index=bar, nchw=layout, dtype='float16',
                          logicalBytes=c*2, allocationBytes=tiles*16384)]
    assert direct_layout(desc, prog, raw) == ([65536, 64], [65536, 16384])
    for offset in (56, 60, 360, 408):
        bad = raw.copy()
        bad[offset] ^= 1
        with pytest.raises(ValueError, match='binding'):
            direct_layout(desc, prog, bad)


def test_selector_mode_preserved():
    original = bytearray(504)
    original[3] = 2
    struct.pack_into('<I', original, 32, 0x1025024)
    emitted = original.copy()
    emitted[2] = 64
    struct.pack_into('<I', emitted, 32, 0x1024025)
    check_task(original, emitted)
    emitted[35] = 0
    with pytest.raises(ValueError, match='rewrite'):
        check_task(original, emitted)


@pytest.mark.parametrize('unary', [False, True])
def test_anec_negative_controls(unary):
    size, allocation = (628, 32768) if unary else (504, 16384)
    payload = bytearray(4096+(2688 if unary else 16896))
    struct.pack_into('<I', payload, 4096, 0x02400000)
    struct.pack_into('<I', payload, 4096+32, 0x24025)
    cursor = 4096+40
    offsets = [4096+32, 4096]
    packets = ((0x1f800, 62), *PACKETS[2:]) if unary else PACKETS
    for base, count in packets:
        struct.pack_into('<I', payload, cursor, (count-1) << 26 | base)
        if unary and base == 0x1f800:
            offsets.append(cursor+4+18*4)
        for reg in (0x13814, 0x17810):
            if base <= reg < base+count*4:
                offsets.append(cursor+4+reg-base)
        cursor += 4+count*4
    assert cursor == 4096+size
    values = [0x25024, 0x02000000] + ([2048] if unary else []) + [allocation+1]*2
    for (bad, _), offset, value in zip(mutations(payload, size, allocation), offsets,
                                      values, strict=True):
        expected = payload.copy()
        struct.pack_into('<I', expected, offset, value)
        assert bad == expected


def test_parity_rebinding_and_bootstrap():
    original = bytearray(504)
    original[3] = 2
    original[32:36] = (0x25024).to_bytes(4, 'little')
    emitted = original.copy()
    emitted[2] = 0x40
    emitted[32:36] = (0x24025).to_bytes(4, 'little')
    bootstrap = check_task(original, emitted)
    assert bootstrap[2] == 0x40 and bootstrap[3:] == original[3:]
    assert original[2] == 0
    for offset in (2, 32, 503):
        altered = emitted.copy()
        altered[offset] ^= 1
        with pytest.raises(ValueError, match='rewrite'):
            check_task(original, altered)


def test_surfaces():
    assert surface([1, 1, 1, 64], 1)['strides'] == [128, 128, 128, 2]
    assert surface([1, 64, 1, 1], 2)['total_bytes'] == 4096
    assert surface([1, 1, 1, 1], 2)['total_bytes'] == 64


def example_task():
    task = dict(header_words=['02000000'] + ['0']*7 + ['25024', '0'],
                blocks={}, records=[], size_bytes=504)
    for addr, n in PACKETS:
        task['records'].append(dict(address=hex(addr), count=n, header=hex((n-1) << 26 | addr)))
        block = task['blocks'].setdefault(hex(addr & ~0x7ff), {'words': {}})
        block['words'].update({hex(addr+4*i): '0' for i in range(n)})
    return task


def test_packet_checks():
    task = example_task()
    blob, regs, banks = decode(task, 0, 1)
    assert len(blob) == 504 and len(regs) == 108 and banks == [4, 5]
    task['header_words'][7] = '200'
    with pytest.raises(ValueError, match='chain'):
        decode(task, 0, 1)
    task['header_words'][7] = '0'
    task['records'][0]['count'] += 1
    with pytest.raises(ValueError, match='packet'):
        decode(task, 0, 1)


def test_h13_comparison():
    ref = dict(task_descriptors=[example_task()], hwx_sha256='a'*64, program_descriptor={},
               constant_section={'sha256': 'b'*64}, tensor_descriptors=[surface([1]*4, 2)])
    actual = dict(json.loads(json.dumps(ref)), program_count=1, task_decode_errors=0)
    assert compare(ref, actual)['task_identical']
    actual['hwx_sha256'] = 'c'*64
    actual['task_descriptors'][0]['header_words'][8] = '24025'
    diff = compare(ref, actual)
    assert not diff['bars_match'] and not diff['task_identical'] and not diff['hwx_identical']
    assert not diff['register_changes'] and diff['surfaces_match']
    actual['task_descriptors'][0]['blocks']['0x8800']['words']['0x880c'] = '3f800000'
    actual['tensor_descriptors'][0]['strides'][2] = 2
    diff = compare(ref, actual)
    assert diff['register_changes'] == {'0x880c': [0, 0x3f800000]}
    assert not diff['surfaces_match']


def test_compiler_rejects_non_h13_output(monkeypatch):
    import subprocess

    def fake_run(args, **kwargs):
        if args[0] == 'apple':
            assert args[3] == 'h13'
            args[2].mkdir()
            (args[2]/'model.hwx').write_bytes(struct.pack('<III', 0xbeefface, 128, 7))
        return subprocess.CompletedProcess(args, 0, '', '')

    monkeypatch.setattr(subprocess, 'run', fake_run)
    report = {}
    with pytest.raises(ValueError, match='did not emit H13'):
        probe({'mil': 'fixture'}, 'local', 'apple', None, report)
    assert report['apple']['subtype'] == 7 and 'comparison' not in report


def test_incomplete_sweep(tmp_path):
    with pytest.raises(ValueError, match='incomplete'):
        sweep(tmp_path)


def test_local_compiler_sweep():
    root = Path.home()/'joshuaswarren_mil-hwx-compiler/research/oracles/h13'
    if not root.exists():
        pytest.skip('optional H13 compiler corpus unavailable')
    report = sweep(root)
    assert report['categories'] == dict(singleton=9, multi_task=21, noncanonical_dma=27,
                                        direct_stride_candidate=51)
    assert report['task_count'] == 138 and not report['replay_approved']
    assert not report['runtime_placement_verified']
    d = json.loads((root/'reduce_probe_mean_ax3_1x1x1x64.json').read_text())
    d['task_descriptors'][0]['blocks']['0x08800']['words']['0x0880c'] = '0x3f800000'
    with pytest.raises(ValueError, match='divisor'):
        audit(d)
    d['tensor_descriptors'][1]['strides'][2] = 2
    with pytest.raises(ValueError, match='layout'):
        audit(d)
