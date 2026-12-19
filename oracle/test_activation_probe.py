"""Offline protocol tests; no hardware submissions."""
import numpy as np
import pytest

from silicon.activation_probe import FILLS, MODES, OPS, X, compare, offline, reference


def test_archived_activations():
    report = offline()
    assert report['mac_changes']['count'] == 20479
    rows = report['operations']
    assert [rows[op]['fused_vs_raw']['count'] for op in OPS] == [
        15066, 16378, 16276, 83, 16096, 1058]
    assert all(row['fused_vs_mac']['count'] == 0 for row in rows.values())
    for op in ('relu', 'sigmoid'):
        assert rows[op]['archived_m1_vs_m2']['count'] == 0


@pytest.mark.parametrize('op', OPS)
def test_dual_fill_protocol(op):
    # Synthetic transport fixture made from archived M2 tables.
    data = dict(x=X, op=op, device='apple,t8103', fills=FILLS, adapter_sha256='a'*64)
    for mode, table in reference(op).items():
        data[mode] = np.stack([table, table])
    report = compare(data)
    assert report['passed'] and all(report[m]['vs_m2']['count'] == 0 for m in MODES)
    with pytest.raises(ValueError, match='reordered'):
        compare(dict(data, x=X[::-1]))
    with pytest.raises(ValueError, match='fills'):
        compare(dict(data, fills=FILLS[::-1]))
    for mode in MODES:
        with pytest.raises(ValueError, match='both destination'):
            compare({**data, mode: data[mode][:1]})
        data[mode][1, 0xffff] ^= 1
        report = compare(data)
        assert not report['passed']
        assert report[mode]['fill_mismatches']['examples'][0]['input'] == 'ffff'
        data[mode][1, 0xffff] ^= 1
