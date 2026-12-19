from pathlib import Path

import numpy as np

from silicon.m1_elementwise import compare
from silicon.norm_probe import square_effect


def test_square_effect_on_simulated_rmsnorm():
    rows = square_effect()
    assert [rows[f'normal{w}/rmsnorm']['differences'] for w in (192, 768, 4096)] == [0, 0, 8192]
    assert rows['normal4096/mean_square']['differences'] == 2


def test_measured_pe_controls():
    with np.load(Path(__file__).resolve().parents[1]/'silicon/m1_elementwise.npz') as data:
        counts = {k: v['count'] for k, v in compare(data).items()}
        assert counts == dict(sq_vs_model=0, mul_vs_half=2844, sq_vs_half=2844,
                              sq_vs_mul=0, composed_vs_half=16170, composed_vs_m2_silu=36118)
        assert data['sq'][0x09a8] == 1
        assert data['sq'][0x8000] == 0
        assert data['sq'][0x7e00] == 0x7c00
