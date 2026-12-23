import numpy as np
import pytest

from silicon import batch_e as be
from silicon import tm_calibrate as tm
from silicon.weight_split import vectors


@pytest.fixture(scope='module')
def arrays():
    cache = {}

    def get(name):
        if name not in cache:
            cache[name] = (be.w_family()[name] if name in ('B', 'T', 'W')
                           else be.case_arrays(name))
        return cache[name]
    return get


def test_case_vectors_matches_vectors_at_32():
    for n in (7680, 8064, 8192, 8320, 9216):
        w1, x1, e1 = vectors(n, 4096)
        w2, x2, e2 = be.case_vectors(32, n, 4096)
        assert w1.tobytes() == w2.tobytes(), n
        assert x1.tobytes() == x2.tobytes(), n
        assert e1.tobytes() == e2.tobytes(), n


def test_identity_reproduces_frozen_hashes(arrays):
    for name in ('B', 'T', 'W', 'C', 'F', 'D', 'P63', 'P65'):
        w, x, e = arrays(name)
        be.validate_hashes(name, w, x, e)
    s = be.case_arrays('S')
    be.validate_split(s['parts'], s['expected'])


def test_identity_rejects_tampering(arrays):
    w, x, e = arrays('B')
    for weights, inp, out in ((w[:-1], x, e), (w, x[:-1], e), (w, x, e[:-1])):
        with pytest.raises(ValueError):
            be.validate_hashes('B', weights, inp, out)
    s = be.case_arrays('S')
    w0, x0 = s['parts'][0]
    with pytest.raises(ValueError):
        be.validate_split(((w0[:-1], x0), s['parts'][1]), s['expected'])
    with pytest.raises(ValueError):
        be.validate_split(s['parts'], s['expected'][:-1])


def test_shared_identity_and_slices(arrays):
    fam = be.w_family()
    W_w, W_x, W_e = fam['W']
    B_w, B_x, B_e = fam['B']
    T_w, T_x, T_e = fam['T']
    assert B_x is W_x and T_x is W_x
    assert np.array_equal(np.concatenate([B_w, T_w]), W_w)
    assert np.array_equal(np.concatenate([B_e, T_e], axis=1), W_e)
    # §5 shared hashes: one input across B/T/W/S, one weight across W/F/D
    assert be.IDENTITY['B'][1] == be.IDENTITY['T'][1] == be.IDENTITY['W'][1]
    assert be.IDENTITY['S_parts'][0][1] == be.IDENTITY['S_parts'][1][1] == be.IDENTITY['W'][1]
    assert be.IDENTITY['S_exp'] == be.IDENTITY['W'][2]
    assert be.IDENTITY['F'][0] == be.IDENTITY['D'][0] == be.IDENTITY['W'][0]
    # F is W's weight bytes reshaped; C follows the general M rule
    fw, _, _ = arrays('F')
    assert fw.tobytes() == W_w.reshape(12288, 3072).tobytes()
    cw, _, _ = arrays('C')
    v8, _, _ = vectors(8192, 4096)
    assert cw.tobytes() == v8.tobytes()


def test_case_geometry():
    for name, spec in be.CASES.items():
        assert spec['n'] * spec['k'] * 2 / 2**20 == spec['padded_MiB'], name
    assert be.CASES['C']['M'] == 36 != be.CASES['W']['M']
    assert be.CASES['S']['submissions'] == be.CASES['C']['submissions'] == 2
    macs = {name: be.CASES[name]['M'] * be.CASES[name]['n'] * be.CASES[name]['k']
            for name in ('W', 'C', 'F')}
    assert len(set(macs.values())) == 1
    assert be.CASES['W']['padded_MiB'] == be.CASES['F']['padded_MiB'] == 72.0
    assert be.CASES['C']['row_parts'] == (32, 4)
    assert be.CASES['S']['col_parts'] == ((8192, 4096), (1024, 4096))


def test_bands_contain_archived_anchors():
    anchors = {
        'B': (36712, 37061), 'T': (4773, 4780), 'W': (98010, 98115),
        'S': (42006, 42288), 'F': (83165, 89465),
        'P63': (36492, 37204), 'P65': (43048, 43260),
    }
    for name, (lo, hi) in anchors.items():
        band = be.BANDS[name]['total'] if name == 'S' else be.BANDS[name]['spans']
        assert band[0] <= lo and hi <= band[1], name
    assert be.BANDS['B']['spans'] == tm.FROZEN_PREDICTIONS[(8192, 4096)]
    assert be.BANDS['W']['spans'] == tm.FROZEN_PREDICTIONS[(9216, 4096)]
    # S parts inherit the B and T geometry bands
    assert be.BANDS['S']['part0'] == be.BANDS['B']['spans']
    assert be.BANDS['S']['part1'] == be.BANDS['T']['spans']
    # C is the only derived band, marked, and double B
    assert be.BANDS['C']['derived'] is True
    assert be.BANDS['C']['total'] == (2 * be.BANDS['B']['spans'][0],
                                      2 * be.BANDS['B']['spans'][1])
    assert 'ratio' in be.BANDS['D'] and 'spans' not in be.BANDS['D']
    # onset straddle: 63 MiB fast, 65 MiB slow above the 64 MiB band
    assert be.BANDS['P63']['spans'][0] < be.BANDS['B']['spans'][1]
    assert be.BANDS['P65']['spans'][0] > be.BANDS['B']['spans'][1]


def test_onset_recovery_and_misses():
    measured = {'B': [36845], 'T': [4776], 'W': [98180], 'P63': [36848],
                'P65': [43154], 'S': [37370, 4776], 'C': [36845, 36845],
                'F': [86315], 'D': [106527]}
    res = be.check_onset_recovery(measured)
    assert res['predicts_onset_and_recovery'] and not res['misses']
    assert {r['case'] for r in res['onset']} == {'P63', 'P65', 'W'}
    assert {r['case'] for r in res['recovery']} == {'S.part0', 'S.part1', 'S.total'}
    # a holdout miss is reported, not absorbed: P65 landing in the fast band
    res2 = be.check_onset_recovery(dict(measured, P65=[36848]))
    assert not res2['predicts_onset_and_recovery']
    miss = [m for m in res2['misses'] if m['case'] == 'P65']
    assert miss and miss[0]['predicted'] == list(be.BANDS['P65']['spans'])
    assert be.BANDS['P65']['spans'] == (43048, 43260)
    # wrong submission count is rejected, not silently padded
    with pytest.raises(ValueError):
        be.check_spans(dict(measured, C=[36845]))


def test_density_ratio_band():
    assert be.check_density(106107, 106527)['within_bandwidth_band']
    assert not be.check_density(106107, 50000)['within_bandwidth_band']


def test_c_plan_rejection():
    assert be.check_c_plan((32, 4))
    for bad in ((32, 32), (32, 4, 4), (64,)):
        with pytest.raises(ValueError):
            be.check_c_plan(bad)


def test_capacity_fits_ring():
    cap = be.capacity_check()
    assert cap == dict(per_iteration=11, total=22,
                       max_recorded_jobs=tm.MAX_RECORDED_JOBS, fits=True)
    assert cap['total'] <= tm.MAX_RECORDED_JOBS


def test_plan_contract():
    p = be.plan()
    assert p['schema'] == be.SCHEMA == 'freeane-m1-batch-e-plan-v1'
    assert (p['library'], p['library_sha256']) == tm.RUNTIME_LIBRARIES['matched-uncapped']
    assert p['repeats'] == 2 and p['warmups'] == 1
    assert set(p['discovery']) | set(p['holdout']) == set(be.CASES)
    assert not set(p['discovery']) & set(p['holdout'])
    assert set(p['order']) == set(be.CASES) and len(p['order']) == len(be.CASES)
    assert p['measured_submissions_per_iteration'] == 11
    assert len(be.plan_sha256()) == 64
    assert be.plan_sha256() == be.plan_sha256()
    assert len(p['rejections']) >= 4
    assert {'P63', 'P65', 'S', 'C', 'F'} <= set(p['holdout'])
