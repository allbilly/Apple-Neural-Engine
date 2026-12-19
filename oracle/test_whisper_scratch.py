from pathlib import Path

import numpy as np
import pytest

from silicon.whisper_scratch import conditional_pairs, verify
from silicon.whisper_products import verify as verify_products
from silicon.activation_probe import reference


def test_whisper_zero_mel():
    with np.load(Path(__file__).resolve().parents[1]/'silicon/m1_whisper_scratch.npz') as z:
        data = dict(z)
    result = verify(data)
    assert (result['stable_words'], result['untouched_words']) == (4006272, 40576)
    assert result['max_abs_mean'] < 0.0005 and result['max_std_error'] < 0.0014
    assert result['direct_mismatches'] == [657*384+152]
    assert data['output'][657*384+152] == 0x83d4
    assert result['extended_mismatches'] == 0 and result['output_words'] == 576000
    assert result['gelu']['words'] == 2304000 and result['exp']['words'] == 454272
    assert result['gelu']['outside_m2_range'] == result['exp']['outside_m2_range'] == 0
    for field in ('scratch', 'output', 'affine'):
        data[field][0] ^= 1
        with pytest.raises(ValueError):
            verify(data)
        data[field][0] ^= 1


def test_whisper_base_held_out():
    with np.load(Path(__file__).resolve().parents[1]/'silicon/m1_whisper_base_scratch.npz') as z:
        result = verify(z)
    assert (result['stable_words'], result['untouched_words']) == (4784256, 24448)
    assert result['output_words'] == 768000
    assert result['extended_indices'] == result['direct_mismatches'] == []
    assert result['max_abs_mean'] < 0.00028 and result['max_std_error'] < 0.00143
    assert result['gelu']['words'] == 3072000 and result['exp']['words'] == 176256
    assert result['gelu']['outside_m2_range'] == result['exp']['outside_m2_range'] == 0
    assert result['unclassified_words'] == 768000


def test_whisper_small_residual_and_affine():
    path = Path(__file__).resolve().parents[1]/'silicon/m1_whisper_small_scratch.npz'
    with np.load(path) as z:
        result = verify(z)
    assert (result['stable_words'], result['untouched_words']) == (6912000, 2048)
    assert result['output_words'] == 1152000 and result['nonzero_subnormals'] == 41
    assert result['direct_mismatches'] == result['extended_indices'] == []
    err = result['normalization_rmse']
    assert 0.00047 < err['rounded_sum'] < err['exact_sum'] < 0.00051
    assert min(err['left'], err['right']) > 0.37
    assert result['gelu']['words'] == 2304000 and result['gelu']['outside_m2_range'] == 0
    assert 'exp' not in result and result['unclassified_words'] == 1152000


def test_whisper_product_discriminators():
    with np.load(Path(__file__).resolve().parents[1]/'silicon/m1_whisper_products.npz') as z:
        data = dict(z)
    report = verify_products(data)
    assert report['channels'] == 16 and report['negative'] == 33
    assert report['direct_matches'] == 0 and report['extended_matches'] == 64
    # Recheck the product rounding via exact integer ratios on the FP16 grid.
    for left, right, word in zip(data['lhs'], data['rhs'], data['outputs'][0]):
        v = float(left.view('<f2')) * float(right.view('<f2'))
        n, d = (abs(v)*2**24).as_integer_ratio()
        shift = max(0, n.bit_length()-11)
        rounded = ((2*n+(1 << shift)) >> (shift+1)) << shift
        assert int(word) == ((2*rounded+d)//(2*d) | (0x8000 if v < 0 else 0))
    data['outputs'][1, 0] ^= 1
    with pytest.raises(ValueError, match='fills'):
        verify_products(data)


@pytest.mark.parametrize('suffix,expected', [
    ('', [(9076, 56619), (2146, 332949)]),
    ('_base', [(7723, 39908), (2305, 116932)]),
])
def test_conditional_inverse(suffix, expected):
    path = Path(__file__).resolve().parents[1]/f'silicon/m1_whisper{suffix}_scratch.npz'
    with np.load(path) as z:
        report = verify(z)
        for op, counts in zip(('gelu', 'exp'), expected):
            item = report[op]
            start = item['start_word']
            pairs = conditional_pairs(z['scratch'][start:start+item['words']], op)
            assert (len(pairs), pairs[:, 2].sum()) == counts
            for table in reference(op).values():
                assert np.array_equal(table[pairs[:, 0]], pairs[:, 1])
                assert (np.bincount(table)[pairs[:, 1]] == 1).all()
