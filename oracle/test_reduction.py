"""Offline only. No test here executes an accelerator descriptor."""
from copy import deepcopy

import numpy as np
import pytest

from silicon.reduction import FILLS, cases, check_receipt, compare, request, simulate


@pytest.fixture(scope='module')
def paper():
    return simulate('paper-mac')


def test_axes_and_boundaries():
    layouts = {}
    for meta, x in cases():
        name, axis = meta['name'], meta['axis']
        assert x.flags.c_contiguous
        layout = np.moveaxis(x, axis, -1)
        assert layout.shape[:2] == (2, 2)
        layouts.setdefault(name, {})[axis] = layout
        for fill in FILLS:
            payload = request(meta, x, fill)
            assert bytes.fromhex(payload['destination_hex']) == bytes([fill])*8
            assert bytes.fromhex(payload['input_hex']) == x.tobytes()
            assert payload['inputs'] == 1
    for axes in layouts.values():
        assert set(axes) == {0, 1, 2}
        for axis in (0, 1):
            np.testing.assert_array_equal(axes[axis], axes[2])
    for width in (4, 8, 16, 32, 64, 128, 256, 512, 1024):
        for length in range(width-1, width+2):
            assert layouts[f'length-{length}'][0].shape[-1] == length
        for offset in (-2, -1, 0):
            row = layouts[f'cross-{width}-{offset}'][0][0, 0]
            assert row[width+offset:].tolist() == [4096, 1, -4096]


def test_offline_hypotheses(paper):
    wide = simulate('wide-sum')
    for bundle, model, expected in [(paper, 'paper-mac', [5116, 4, 4]),
                                     (wide, 'wide-sum', [5120, 16, 16])]:
        report = compare(bundle)
        assert report['source']['kind'] == 'simulation'
        assert report['cases'] == 240 and report['outputs'] == 960
        assert not report['fill_mismatches'] and not report['control_mismatches']
        assert not report['model_mismatches'][model]
        assert sum(map(len, report['model_mismatches'].values())) == 402
        for rec in bundle['records']:
            case = rec['case']['name']
            words = np.frombuffer(bytes.fromhex(rec['runs'][0]['output_hex']), '<f2')
            assert words[2:].tolist() == [3, -7]
            values = {'issue2-ones': expected[0], 'issue2-cancel-first': expected[1],
                      'issue2-cancel-last': expected[2], 'tie-even': 2048, 'tie-odd': 2052,
                      'above-half': 2048 if model == 'paper-mac' else 2050,
                      'ceiling-below': 32752, 'overflow': np.inf,
                      'ceiling': np.inf if model == 'paper-mac' else 32768,
                      'overflow-recover': np.inf if model == 'paper-mac' else 65504}
            if case in values:
                assert words[:2].tolist() == [values[case], -values[case]]


def test_unwritten_or_stale_destinations(paper):
    bad = deepcopy(paper)
    runs = bad['records'][0]['runs']
    for run in runs:
        run['output_hex'] = run['output_hex'][:-2] + f"{run['fill']:02x}"
    report = compare(bad)
    assert report['fill_mismatches'] == [dict(case='issue2-ones/axis0', index=3,
                                               fill55='5500', fillaa='aa00')]
    for run in runs:
        run['output_hex'] = '00'*8
    report = compare(bad)
    assert not report['fill_mismatches'] and len(report['control_mismatches']) == 1


def test_capture_integrity(paper):
    with pytest.raises(ValueError, match='simulated fixtures'):
        compare(paper, require_hardware=True)
    for field in ('axis', 'shape', 'strides_bytes', 'input_sha256'):
        bad = deepcopy(paper)
        bad['records'][0]['case'][field] = None
        with pytest.raises(ValueError, match='layout'):
            compare(bad)
    bad = deepcopy(paper)
    bad['records'][0]['runs'].pop()
    with pytest.raises(ValueError, match='both destination fills'):
        compare(bad)
    with pytest.raises(ValueError):
        compare(dict(paper, records=paper['records'][:-1]))
    fake = dict(paper, source=dict(kind='hardware', device='apple,t8103', adapter_sha256='a'*64))
    with pytest.raises(ValueError, match='receipt'):
        compare(fake, require_hardware=True)


def test_receipt_contract():
    meta, x = next(cases())
    receipt = dict(request(meta, x, FILLS[0]), device='apple,t8103', placement='ANE',
                   submissions=1, descriptor_sha256='a'*64, placement_sha256='b'*64,
                   output_hex='00'*8)
    check_receipt(receipt, meta, FILLS[0])
    for key, value in [('op', 'matmul'), ('op', 'add'), ('inputs', 2), ('placement', 'CPU'),
                       ('submissions', 0), ('device', 'apple,t8112'), ('descriptor_sha256', ''),
                       ('placement_sha256', None), ('output_hex', '0000')]:
        with pytest.raises(ValueError):
            check_receipt({**receipt, key: value}, meta, FILLS[0])
