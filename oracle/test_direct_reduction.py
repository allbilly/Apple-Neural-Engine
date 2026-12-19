import copy
from pathlib import Path

import numpy as np
import pytest

from silicon import direct_reduction as host, reduction


@pytest.mark.parametrize('desc', host.catalog().values(), ids=host.catalog().keys())
def test_physical_bytes(desc):
    a, b = desc['ports']
    x = np.arange(np.prod(a['shape']), dtype='<u2').reshape(a['shape']) ^ 0xfe37
    y = np.arange(np.prod(b['shape']), dtype='<u2').reshape(b['shape']) ^ 0x8000

    def packed(arr, byte):
        width = arr.shape[-1]
        pitch = max(64, 2*width)
        raw = b''.join(row.tobytes().ljust(pitch, bytes([byte]))
                       for row in arr.reshape(-1, width))
        return raw.ljust((len(raw)+16383)//16384*16384, bytes([byte]))

    for fill in reduction.FILLS:
        def intercept(src, dst):
            assert src == packed(x, 0)
            assert dst == bytes([fill])*len(packed(y, fill))
            dst[:] = packed(y, fill)

        np.testing.assert_array_equal(host.capture(desc, x, fill, intercept), y)
        missing = host.capture(desc, x, fill, lambda *_: None)
        assert np.all(missing == fill*257)
        values = (x % 17).astype('<f2')
        expected = getattr(np, desc['operation'][7:])(values.astype('d'), axis=tuple(desc['axes']))
        actual = host.simulate(desc, values.view('<u2'), fill)
        np.testing.assert_array_equal(actual, expected.astype('<f2').reshape(y.shape).view('<u2'))

    for path in [('axes', 0), ('ports', 0, 'strides', 2), ('ports', 1, 'total_bytes'),
                 ('banks', 0, 0), ('tasks',), ('task_sha256',), ('operation',)]:
        bad = copy.deepcopy(desc)
        target = bad
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = None
        with pytest.raises(ValueError, match='descriptor'):
            host.capture(bad, x, 85, lambda *_: pytest.fail('unexpected execution'))


def test_direct_protocol():
    assert len(host.catalog()) == 51
    root = Path.home()/'joshuaswarren_mil-hwx-compiler/research/oracles/h13'
    if root.is_dir():
        host.verify_corpus(root)
    bundle = host.protocol()
    report = reduction.compare(bundle)
    assert (report['cases'], report['outputs']) == (240, 960)
    assert not report['fill_mismatches'] and not report['control_mismatches']
    assert not report['model_mismatches']['wide-sum']
    assert len(report['model_mismatches']['paper-mac']) == 402
    runs = [r['runs'][0] for r in bundle['records']]
    assert sum(bool(r['padding']) for r in runs) == 222
    assert {tuple(host.catalog()[r['descriptor']]['axes']) for r in runs} == {(1,), (3,), (2, 3)}
    with pytest.raises(ValueError, match='simulated'):
        reduction.compare(bundle, require_hardware=True)
