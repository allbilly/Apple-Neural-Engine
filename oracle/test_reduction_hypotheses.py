from hashlib import sha256
import json

import numpy as np
import pytest

from silicon.reduction_hypotheses import predictions, report, select


def test_width64_controls():
    assert set(predictions(np.ones(64, '<f2')).values()) == {0x5400}
    row = np.array([4096]+[1]*63, '<f2')
    assert predictions(row) == {
        'paper-mac': 0x6c0f, 'wide-sum': 0x6c10, 'linear': 0x6c10,
        'serial16': 0x6c00, 'serial32': 0x6c10, 'pairwise16': 0x6c0f,
        'groups8': 0x6c0e, 'lanes8': 0x6c0e, 'two-sum32': 0x6c10,
    }
    for bad in (row[:-1], row.astype('f'), row.reshape(8, 8), np.full(64, np.inf, '<f2')):
        with pytest.raises(ValueError):
            predictions(bad)


def test_discovery_and_held_out_predictions():
    data = report()
    assert data['source'] == 'simulation' and data['candidates'] == 179
    chosen = data['selected']
    assert [r['name'] for r in chosen] == ['seed64-102', 'cancel-first-4090', 'seed64-16']
    assert not data['unresolved']
    assert len(set(zip(*(r['words'].values() for r in chosen)))) == 9
    held = data['validation']
    assert len({r['sha256'] for r in held}) == 32
    assert sha256(json.dumps(held, sort_keys=True).encode()).hexdigest() == (
        'e23c41635714bdb6fd74c1dd33e120e69300200ad984421aba7350faa296feff')
    assert data['validation_unresolved'] == [('wide-sum', 'serial32')]
    extra = data['supplemental']
    assert extra['words']['wide-sum'] == '0c00'
    assert extra['words']['serial32'] == '0000'
    assert not select(held+[extra])[1]
    for item in chosen+held+[extra]:
        raw = bytes.fromhex(item['input_hex'])
        assert len(raw) == 128 and sha256(raw).hexdigest() == item['sha256']
