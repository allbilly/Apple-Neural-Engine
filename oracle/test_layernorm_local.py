from silicon.layernorm_local import dense, evaluate


def test_local_overlap():
    report = evaluate()
    assert report['four']['best'][:2] == (85, 65110)
    assert report['balanced']['best'][:2] == (18, 13788)
    assert report['split']['best'][:2] == (26, 19916)
    assert report['three']['tested'] == 465
    assert report['three']['exact'] == [(16, 14, 2)]
    assert dense() == {'nonzero': 8, 'swaps': 9}
