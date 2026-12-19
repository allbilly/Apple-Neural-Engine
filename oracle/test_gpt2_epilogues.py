from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from silicon.gpt2_epilogues import compare


def test_gpt2_graph_outputs():
    path = Path(__file__).resolve().parents[1]/'silicon/m1_gpt2_epilogues.npz'
    assert sha256(path.read_bytes()).hexdigest() == (
        '46775011238c84ebebd5d26b1ff021fd8d67906eea82fa84aef66e92fb820371')
    with np.load(path) as data:
        reports = dict(compare(data))
        assert sum(r['words'] for r in reports.values()) == 135168
        softmax = reports['softmax_12_32_forward']
        assert softmax['offset_differences'] == 0
        assert softmax['max_sum_error'] < 0.001
        assert (data['softmax_12_32_forward'][0, 0, :, 0].view('<f2') == 1/32).all()
        assert reports['layernorm_32_768_forward']['max_abs'] == 2**-8
        gelu = data['gelu_32_3072_forward'][0].ravel()
        assert np.array_equal(gelu[36866:], gelu[:-36866])
        bad = dict(data)
    bad['softmax_12_32_forward'][1, 0, 0, 0, 0] ^= 1
    with pytest.raises(ValueError, match='invalid capture'):
        list(compare(bad))
