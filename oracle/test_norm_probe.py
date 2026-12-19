import hashlib
import json
import math

import numpy as np
import pytest

from silicon.norm_probe import hardware_report, inputs, main, partial_report, tensors, trace, verify


def test_unary_fp16():
    bits = np.arange(65536, dtype='<u2')
    t = trace(bits.view('<f2'), True)
    np.testing.assert_array_equal(t['input'], bits)
    assert t['rsqrt'][[0, 0x8000, 1, 0x400, 0x7c00]].tolist() == [
        0x7c00, 0xfc00, 0x6c00, 0x5800, 0]
    assert np.isnan(t['rsqrt'].view('e')[0xbc00])
    assert t['square'][[0x8000, 1, 0x5bff, 0x5c00]].tolist() == [0, 0, 0x7bfe, 0x7c00]


@pytest.mark.parametrize('rounded', [False, True])
def test_scalar_stages(rounded):
    def store(v):
        return float(np.float16(v)) if rounded else v

    x = [-3., 0., 1., 2., 2.]
    t = trace(np.array([x], '<f2'), rounded)
    square = [store(v*v) for v in x]
    mean = store(math.fsum(square)/len(x))
    denom = store(mean+1e-6)
    scale = store(1/math.sqrt(denom))
    shift = [store(v-max(x)) for v in x]
    exp = [store(math.exp(v)) for v in shift]
    total = store(math.fsum(exp))
    expected = dict(square=square, reduce_mean=[sum(x)/len(x)], mean_square=[mean],
                    epsilon_added=[denom], scale=[scale], rmsnorm=[v*scale for v in x],
                    reduce_max=[max(x)], shifted=shift, exp=exp, sum_exp=[total],
                    softmax=[v/total for v in exp])
    for name, values in expected.items():
        np.testing.assert_array_equal(t[name], np.array([values], '<f2').view('<u2'))


def test_boundaries_and_trace_integrity():
    data = dict(tensors())
    assert len(data) == 396
    for name, x in inputs():
        if name.startswith('edge'):
            assert data[f'half/{name}/reduce_max'].view('e')[5, 0] == 0
            assert data[f'half/{name}/softmax'].view('e')[5, -1] == 1
            assert data[f'half/{name}/scale'].view('e')[0, 0] == 993.5
            assert data[f'wide/{name}/scale'].view('e')[0, 0] == 1000
            assert data[f'half/{name}/scale'][3, 0] == 0
            assert data[f'wide/{name}/scale'][3, 0] != 0
            assert np.isnan(data[f'half/{name}/softmax'].view('e')[8:]).all()
    verify(data)
    key = 'half/normal192/mean_square'
    data[key][0, 0] ^= 1
    with pytest.raises(ValueError, match=key):
        verify(data)
    del data[key]
    with pytest.raises(ValueError, match='missing'):
        verify(data)


def fixture_tables():
    # Synthetic protocol tests only. Never publish these as device results.
    return {fill+'/'+key[5:]: value.copy()
            for key, value in tensors() if key.startswith('half/')
            for fill in ('55', 'aa')}


def fixture_files(tmp_path, data, **changes):
    path, manifest = tmp_path/'test.npz', tmp_path/'test.json'
    np.savez(path, **data)
    receipt = dict(schema='freeane-norm-v1', source='hardware', device='apple,t8103',
                   placement='ANE', axis=-1, fills=[85, 170], epsilon=1e-6,
                   archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   descriptor_set_sha256='a'*64, placement_sha256='b'*64)
    receipt.update(changes)
    manifest.write_text(json.dumps(receipt))
    return path, manifest, hashlib.sha256(manifest.read_bytes()).hexdigest()


def test_compare_capture(tmp_path):
    data = fixture_tables()
    for fill in ('55', 'aa'):
        data[fill+'/edge4/scale'][0, 0] = 0x3c00
    files = fixture_files(tmp_path, data)
    rows = hardware_report(*files)['stages']
    assert len(rows) == 198
    assert all(set(row) == {'wide', 'half'} for row in rows.values())
    assert sum(row['half']['differences'] for row in rows.values()) == 1
    for model in ('wide', 'half'):
        assert rows['edge4/scale'][model]['observed_hex'] == '3c00'
    assert rows['normal192/softmax']['wide']['differences'] == 3825
    path, manifest, digest = files
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match='digest'):
        hardware_report(*files)
    manifest.write_text('{}')
    with pytest.raises(ValueError, match='unreviewed'):
        hardware_report(path, manifest, digest)


@pytest.mark.parametrize('changes', [
    {'source': 'simulation'}, {'source': 'offline'}, {'device': 'apple,t8112'},
    {'placement': 'CPU'}, {'placement_sha256': ''}, {'fills': [85]},
    {'axis': 0}, {'epsilon': 1e-5}, {'simulated': True},
])
def test_invalid_provenance(tmp_path, changes):
    with pytest.raises(ValueError, match='provenance'):
        hardware_report(*fixture_files(tmp_path, {}, **changes))


def test_invalid_captures(tmp_path):
    with pytest.raises(ValueError, match='unexpected'):
        hardware_report(*fixture_files(tmp_path, dict(tensors())))
    data = fixture_tables()
    key = 'aa/edge1023/input'
    for fill in ('55', 'aa'):
        data[fill+'/edge1023/input'][0, 0] ^= 1
    with pytest.raises(ValueError, match='wrong input'):
        hardware_report(*fixture_files(tmp_path, data))
    data[key][0, 0] ^= 1
    with pytest.raises(ValueError, match='fill mismatch'):
        hardware_report(*fixture_files(tmp_path, data))
    data[key] = data[key].ravel()
    with pytest.raises(ValueError, match='layout'):
        hardware_report(*fixture_files(tmp_path, data))
    del data[key]
    with pytest.raises(ValueError, match='missing'):
        hardware_report(*fixture_files(tmp_path, data))


def shard(folder, stage='scale', mutate=None, **changes):
    folder.mkdir(exist_ok=True)
    ref = trace(dict(inputs())['edge4'], True)
    arrays = {f'{fill}/edge4/{name}': ref[name].copy()
              for fill in ('55', 'aa') for name in ('input', stage)}
    if mutate:
        mutate(arrays)
    meta = dict(schema='freeane-norm-partial-v1', graph_kind='staged', stages=['edge4/'+stage])
    return fixture_files(folder, arrays, **{**meta, **changes})


def test_partial_merge(tmp_path, monkeypatch, capsys):
    import sys

    def change(arrays):
        for fill in ('55', 'aa'):
            arrays[fill+'/edge4/scale'][0, 0] = 0x3c00

    first = shard(tmp_path/'one', mutate=change)
    second = shard(tmp_path/'two', 'mean_square')
    report = partial_report([first])
    assert len(report['missing_stages']) == 196
    assert 'edge4/mean_square' in report['missing_stages']
    assert report['stages']['edge4/scale']['half']['observed_hex'] == '3c00'
    monkeypatch.setattr(sys, 'argv', ['norm_probe', str(first[0]), '--partial-manifest',
                        str(first[1]), '--reviewed-sha256', first[2], '--also', *map(str, second)])
    main()
    merged = json.loads(capsys.readouterr().out)
    assert not merged['full_capture_verified']
    assert set(merged['stages']) == {'edge4/input', 'edge4/scale', 'edge4/mean_square'}
    assert len(merged['missing_stages']) == 195
    assert [r['reviewed_sha256'] for r in merged['receipts']] == [first[2], second[2]]
    with pytest.raises(ValueError, match='duplicate measured'):
        partial_report([first, first])
    with pytest.raises(ValueError, match='provenance'):
        hardware_report(*first)
    with pytest.raises(ValueError, match='unreviewed'):
        partial_report([first, (*second[:2], first[2])])


@pytest.mark.parametrize('changes', [
    dict(graph_kind='primitive'), dict(placement_sha256='c'*64), dict(descriptor_set_sha256='d'*64),
    dict(epsilon=0), dict(device='apple,t8112'), dict(source='simulation'), dict(axis=0),
    dict(schema='freeane-norm-v1'), dict(stages=[]), dict(stages=['edge4/input']),
    dict(stages=['edge4/unknown']), dict(stages=['edge4/square']*2),
])
def test_incompatible_shards(tmp_path, changes):
    with pytest.raises(ValueError, match='incompatible|provenance|declaration'):
        partial_report([shard(tmp_path/'one'), shard(tmp_path/'two', 'square', **changes)])


@pytest.mark.parametrize('fault', ['missing input', 'missing fill', 'wrong input', 'fill mismatch',
                                   'layout', 'extra', 'dtype'])
def test_partial_arrays(tmp_path, fault):
    def corrupt(arrays):
        key = 'aa/edge4/scale'
        if fault == 'missing input':
            del arrays['55/edge4/input']
        elif fault == 'missing fill':
            del arrays[key]
        elif fault == 'wrong input':
            for fill in ('55', 'aa'):
                arrays[fill+'/edge4/input'][0, 0] ^= 0x8000
        elif fault == 'fill mismatch':
            arrays[key][0, 0] ^= 1
        elif fault == 'layout':
            arrays[key] = arrays[key].ravel()
        elif fault == 'extra':
            arrays['55/edge4/square'] = arrays[key]
        else:
            arrays[key] = arrays[key].view('<f2')

    with pytest.raises(ValueError, match='missing|wrong input|fill mismatch|layout'):
        partial_report([shard(tmp_path, mutate=corrupt)])


def test_partial_coverage_is_not_full_verification(tmp_path):
    arrays = fixture_tables()
    stages = [k[3:] for k in arrays if k.startswith('55/') and not k.endswith('/input')]
    files = fixture_files(tmp_path, arrays, schema='freeane-norm-partial-v1',
                          graph_kind='staged', stages=stages)
    report = partial_report([files])
    assert not report['missing_stages'] and not report['full_capture_verified']
    with pytest.raises(ValueError, match='provenance'):
        hardware_report(*files)
