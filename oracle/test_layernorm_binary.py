from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from silicon.layernorm_binary import FAMILIES, SCREEN, screened, evaluate
from silicon.layernorm_centers import UNIT, output
from silicon.layernorm_interleaved import archives
from silicon.layernorm_irregular import invert
from silicon.layernorm_lanes import accumulate
from silicon.whisper_center import half


@pytest.fixture(scope='module')
def binary(tmp_path_factory):
    compiler = shutil.which('c++')
    if not compiler:
        pytest.skip('needs a C++17 compiler')
    exe = tmp_path_factory.mktemp('lanes')/'binary'
    src = Path(__file__).resolve().parents[1]/'silicon/layernorm_binary.cpp'
    subprocess.run([compiler, '-std=c++17', '-O3', str(src), '-o', str(exe)], check=True)
    return exe


def test_screen_membership(binary):
    x, y = archives()
    terms = x.reshape(-1, 4, 24, 8).sum((1, 3))/UNIT
    target = np.ravel(invert(x[:32], y[:32], True)['centers'])
    sample = np.r_[0, 2**23-1, np.random.default_rng(28).integers(2**23, size=8192)]
    for (bits, rule, direction), count in zip(FAMILIES, (68902, 78165, 11, 17)):
        masks, flags = screened(binary, terms, target, bits, rule)
        assert len(masks) == count
        query = np.r_[sample, masks[:128]]
        lanes = (query[:, None] >> np.arange(24)) & 1
        total = accumulate(terms[SCREEN], lanes, bits, rule, direction)
        expected = dict(zip(masks.tolist(), flags.tolist()))
        for k, c in enumerate((half(total*UNIT/768), (total*UNIT/768).astype('<f2').astype('d'))):
            assert np.array_equal((c/UNIT == target[SCREEN]).all(1),
                                  [bool(expected.get(m, 0) & (1 << k)) for m in query])


def test_binary_full_replay(binary):
    result = evaluate(binary)
    assert result['tested'] == 134217728
    assert result['screened'] == 336884 and result['protected'] == 1960
    assert result['irregular'] == result['exact'] == 0
    best = min((v['best'] for v in result['variants'] if v['best']), key=lambda v: v['errors'])
    assert best == dict(mask=4303582, errors=19, misses=[5, 10, 18])


def test_binary_best_integer_replay():
    x, y = archives()
    centers = []
    for row in x.tolist():
        lane = [0, 0]
        for j in range(24):
            k = (4303582 >> j) & 1
            value = lane[k]+sum(int(row[192*g+8*j+t]/UNIT) for g in range(4) for t in range(8))
            step = 1 << max(0, abs(value).bit_length()-24)
            lane[k] = ((value+step//2)//step)*step
        total = sum(lane)
        centers.append((-1 if total < 0 else 1)*((abs(total)+384)//768)*UNIT)
    gain = half(1/np.sqrt(x.var(1, keepdims=True)+1e-5))
    wrong = output(half(x-np.array(centers)[:, None]), gain, True).view('<u2') != y
    assert wrong.sum() == 19 and not wrong[(x == 0) | (abs(x) == 64)].any()
    assert np.flatnonzero(wrong.any(1)).tolist() == [5, 10, 18]
