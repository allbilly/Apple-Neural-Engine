import numpy as np

from silicon.layernorm_pairs import design, regions, study


def test_pair_threshold():
    for generator, units in [(design, 416), (regions, 400)]:
        d = generator()
        x = d['x'].reshape(32, 768).astype('d')
        assert np.all(x.sum(1)*2**24 == units)
        assert np.all(np.count_nonzero(x.reshape(32, 4, 24, 8), axis=(1, 3)) <= 1)
    d = design()
    assert np.unique(d['predictions'].reshape(49, -1), axis=0).shape[0] == 49
    # Starting j is 3 through 18. A two-octet block captures both
    # residuals when j is even. Individual additions lose both.
    for name, expected in [('forward_1_0', [15]*16), ('forward_2_0', [15, 14]*8),
                           ('wide', [14]*16)]:
        y = d['predictions'][d['names'] == name][0]
        assert y[np.arange(16), d['channels'][:16, 2]].tolist() == expected


def test_pair_archives():
    r = study()
    assert r['pairs']['probe'] == [15]*5+[14]*11+[15]*4+[14]*12
    assert r['regions']['probe'] == [14]*11+[15]*2+[14]*16+[15]*3
    for key, minimum in [('pairs', 18), ('regions', 10)]:
        assert min(m['words'] for m in r[key]['mismatches'].values()) == minimum
    assert r['pairs']['mismatches']['forward_1_0']['words'] == 30
    assert r['pairs']['mismatches']['reverse_1_0']['words'] == 34
    fits = [v for v in r['exploratory'] if v['errors']['pairs'] == v['errors']['regions'] == 0]
    assert [v['directions'] for v in fits] == [(1, 1, -1), (1, -1, -1)]
    assert all(v['merge'] == (0, 1, 2) and v['errors']['multiple_bias'] == 1576 for v in fits)
    assert all(sum(v['errors'].values()) > 0 for v in r['exploratory'])
