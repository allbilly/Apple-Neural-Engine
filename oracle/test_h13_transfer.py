from silicon import h13_reduction, h13_stages, h13_tree


def test_tree_probes():
    h13_tree.verify()


def test_native_reductions():
    assert h13_reduction.verify() == {'w64': 3290, 'widths': 66, 'batch_b': 1716}


def test_stage_transfer():
    counts = h13_stages.audit()
    for op in ('rsqrt', 'rsqrt_eps1e6', 'D_inverse', 'square'):
        assert counts[op+' C512'] == [0, 65536]
    for op in ('rsqrt', 'square', 'shifted', 'exp transfer', 'inverse product', 'rmsnorm product'):
        assert counts[op] == [0, 197432]
    for op in ('epsilon', 'rsqrt'):
        assert counts['layernorm '+op] == [0, 64]
        assert counts['rmsnorm '+op] == [0, 216]
    assert counts['max'] == [0, 216]
    assert counts['GPT2 reciprocal vs inverse'] == [8, 124]
    assert counts['Whisper rows'] == [0, 1500]
    assert counts['Whisper words'] == [0, 1152000]
    for name, (misses, total) in counts.items():
        if not name.startswith('GPT2'):
            assert total and not misses, name
