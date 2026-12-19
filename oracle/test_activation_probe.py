"""Offline protocol tests; no hardware submissions."""
import numpy as np
import pytest

from silicon import activation_probe as probe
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


def test_separate_acquisition(tmp_path, monkeypatch, capsys):
    from pathlib import Path
    from types import SimpleNamespace
    import json

    refs = reference('silu')
    calls = []
    read = Path.read_bytes
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    monkeypatch.setattr(Path, 'read_bytes', lambda p: b'apple,t8103\0'
                        if str(p) == '/proc/device-tree/compatible' else read(p))

    def simulate(cmd, **kwargs):
        adapter, op, mode, fill = cmd
        assert op == 'silu' and kwargs['input'] == X.tobytes()
        calls.append((adapter.name, mode, int(fill)))
        return SimpleNamespace(stdout=refs[mode].tobytes())

    monkeypatch.setattr(probe.subprocess, 'run', simulate)
    paths = []
    for mode in MODES:
        adapter = tmp_path/mode
        adapter.write_bytes(mode.encode())
        digest = probe.hashlib.sha256(adapter.read_bytes()).hexdigest()
        path = tmp_path/(mode+'.npz')
        paths.append(str(path))
        monkeypatch.setattr(probe.sys, 'argv', ['probe', 'capture', 'silu', str(path),
                            '--adapter', str(adapter), '--sha256', digest, '--mode', mode])
        probe.main()
        result = json.loads(capsys.readouterr().out)
        assert result['passed'] and not result['paired'] and 'fused_vs_raw' not in result
        assert result[mode]['adapter_sha256'] == digest
        with np.load(path) as archive:
            assert set(archive.files).intersection(MODES) == {mode}
            assert compare(archive)['passed']
    assert calls == [(m, m, f) for m in MODES for f in FILLS]
    for order in (paths, paths[::-1]):
        monkeypatch.setattr(probe.sys, 'argv', ['probe', 'compare', *order])
        probe.main()
        result = json.loads(capsys.readouterr().out)
        assert result['passed'] and result['paired']
        assert result['fused_vs_raw']['count'] == 15066
        assert len({result[m]['adapter_sha256'] for m in MODES}) == 2
    calls.clear()
    paired = probe.acquire('silu', adapter, digest, None)
    assert compare(paired)['fused_vs_raw'] == result['fused_vs_raw']
    assert len(calls) == 4
    with pytest.raises(ValueError, match='matching SHA256'):
        probe.acquire('silu', adapter, '0'*64, None, 'standalone')
    with pytest.raises(ValueError, match='unsupported'):
        probe.acquire('relu', adapter, digest, None, MODES[1])
    assert len(calls) == 4


def test_incompatible_archives():
    def single(mode):
        return dict(x=X, op='exp', device='apple,t8103', fills=FILLS,
                    adapter_sha256='a'*64, modes=[mode], geometry=[probe.GEOMETRY[mode]],
                    **{mode: np.stack([X, X])})

    stand, fused = map(single, MODES)
    for bad in [stand, dict(fused, op='erf'), dict(fused, device='apple,t8112'),
                dict(fused, geometry=['k256']), dict(fused, modes=MODES),
                dict(fused, adapter_sha256='invalid'), dict(fused, x=X[::-1]),
                dict(fused, fills=FILLS[::-1]), dict(fused, fused_after_matmul=X)]:
        with pytest.raises(ValueError):
            compare(stand, bad)
    legacy = {k: v for k, v in stand.items() if k not in ('modes', 'geometry')}
    with pytest.raises(ValueError, match='incomplete legacy'):
        compare(legacy)
    fused[MODES[1]][1, 0x7e01] ^= 1
    result = compare(stand, fused)
    assert not result['passed'] and 'fused_vs_raw' not in result
    assert result[MODES[1]]['fill_mismatches']['examples'][0]['input'] == '7e01'
