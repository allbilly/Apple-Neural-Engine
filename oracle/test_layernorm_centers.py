from silicon.layernorm_centers import study


def test_joint_center_constraints():
    report = study()
    power, bias = report['multiple'], report['multiple_bias']
    for r, unique, misses in [(power, 4, 66), (bias, 6, 264)]:
        assert r['gain'] == 0.30615234375
        assert r['direct'] == r['extended']
        assert r['extended']['unique'] == unique
        assert all(1 <= len(s) <= 3 for s in r['extended']['sets'])
        assert all(n == misses for key, n in r['variants'].items() if key.startswith('fp16_'))
    assert power['extended']['forward_rejected'] == [5, 6, 14]
    assert bias['extended']['forward_rejected'] == [1, 2, 3, 4, 9, 13, 17, 18, 19, 20, 25, 29]
    assert bias['extended']['wide_rejected'] == [10, 26]
    assert bias['extended']['sets'][1:5] == [[1], [1], [2, 3], [2, 3]]
    assert bias['forward'][1:5] == [0, 0, 4, 4]
    assert min(bias['variants'].values()) == 242
    blocks = report['grouped']
    assert blocks['tested'] == 1248
    assert blocks['exact'] == len(blocks['fits']) == 48
    assert sum(f['direction'] == 1 for f in blocks['fits']) == 5
    assert all(f['width'] > 1 for f in blocks['fits'])
