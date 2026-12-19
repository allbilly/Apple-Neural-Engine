from pathlib import Path
import struct

import pytest

from silicon.activation_audit import ARCHIVES, PACKETS, audit, chain


def task(index, lookup, next_offset=0):
    words = [index if next_offset else index | 1 << 25, 125 << 16, 0, 0, 0, 0, 0,
             next_offset, 0x05025024, 0x21]
    for base, size in (((0x1f800, 62), *PACKETS[2:]) if lookup else PACKETS):
        words.append((size-1) << 26 | base)
        words.extend({0x1f888: 128, 0xc804: 0x121c0c}.get(base+4*i, 0) for i in range(size))
    return struct.pack(f'<{len(words)}I', *words)


def test_chain_guards():
    first, last = task(0, True, 768), task(1, False)
    a, b = chain([first, last], 128, 1272)
    assert a['bars'] == [4, 5, 1] and a['kernel_ranges'] == [[0, 0, 128]]
    assert a['arithmetic'][1] == 0x121c0c and b['offset'] == 768
    with pytest.raises(ValueError, match='constant bounds'):
        chain([first, last], 127, 1272)
    for offset in (3, 6, 28, 40):
        corrupt = bytearray(first)
        corrupt[offset] ^= 2
        with pytest.raises(ValueError):
            chain([corrupt, last], 128, 1272)
    with pytest.raises(ValueError, match='termination'):
        chain([first], 128, 628)
    with pytest.raises(ValueError, match='extent'):
        chain([first, last], 128, 1273)


def test_pinned_activation_reports():
    root = Path('build')
    if not all((root/f'h13-50500212939-{v}.zip').exists() for v in ARCHIVES) or not (
            root/'activation-packages').exists():
        pytest.skip('requires local Apple reports and reconstructed ANECs')
    report = audit(root)
    assert not report['hardware_execution'] and len(report['local']) == 12
    assert len(set(report['prefixes'].values())) == 6
    assert not any(item['qualified'] for item in report['local'].values())
    for version, graphs in report['apple'].items():
        assert len(graphs) == 22
        assert sum(len(g['tasks']) for g in graphs.values()) == (45 if version == 15 else 44)
        for c in (64, 512):
            plain, eps = (graphs[f'{name}_c{c}'] for name in ('rsqrt', 'rsqrt_eps1e6'))
            assert plain['constant_sha256'] == eps['constant_sha256']
            assert plain['tasks'][0]['arithmetic'] == [0x82, 0x121c0c, 0, 0, 0x3c00]
            assert eps['tasks'][0]['arithmetic'] == [0x82, 0x121c08, 0, 17, 0x3c00]
            assert eps['tasks'][0]['arithmetic'] == report['local'][f'rsqrt_c{c}']['tasks'][0]['arithmetic']
            tasks = graphs[f'softplus_c{c}']['tasks']
            assert [t['size'] for t in tasks] == [628, 628, 504]
            assert tasks[1]['kernel_ranges'][0] == [0, 2048, 128]
            assert tasks[1]['arithmetic'][3] == 0x3c00
        for k, size in [(1, 64), (256, 8192)]:
            for op in ('control', *report['inventory']):
                tasks = graphs[f'matmul_k{k}_{op}']['tasks']
                assert len(tasks) == (4+int(k == 1 and version == 15) if op == 'softplus' else 2)
                assert tasks[1]['kernel_ranges'][0] == [0, 0, size+128*(op != 'control')]
                assert tasks[1]['arithmetic'][1] == (0x101c00 if op == 'control' else 0x121c00)
                assert tasks[1]['arithmetic'][4] == (0x3dc5 if op in ('exp', 'softplus') else 0x3c00)
                if op == 'softplus':
                    assert tasks[2]['kernel_ranges'][0] == [0, 192 if k == 1 else 133120, 128]
                    assert tasks[2]['arithmetic'][3] == 0x3c00
