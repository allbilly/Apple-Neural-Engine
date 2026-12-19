from pathlib import Path

import numpy as np
import pytest

from silicon.whisper_scratch import conditional_pairs, verify
from silicon.whisper_products import verify as verify_products
from silicon.activation_probe import reference
from silicon.whisper_center import fit_rows, reconstruct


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
    assert 'exp' not in result and result['unclassified_words'] == 0
    assert result['block_zero_mismatches'] == 0
    c = result['residual_collisions']
    assert c['inversions'] == c['repeated_sum_conflicts'] == 0
    assert c['away'] == dict(merged=43645, conflicts=0, conflicting_rows=0)
    assert c['even'] == dict(merged=47468, conflicts=12712, conflicting_rows=1492)
    assert [c[k]['conflicts'] for k in ('toward_zero', 'positive', 'negative')] == [
        19075, 1089, 17986]


def test_small_residual_tie_witness():
    path = Path(__file__).resolve().parents[1]/'silicon/m1_whisper_small_scratch.npz'
    with np.load(path) as z:
        raw = z['scratch']
    # Row zero, channel groups of eight. Exact sums straddle the even
    # FP16 word 0x3760 by half a unit in the last place on either side.
    lanes = np.array([617, 69])
    offsets = (lanes//8)*12000 + lanes%8
    left, right = [raw[i*1152000+offsets].view('<f2').astype('d') for i in (4, 5)]
    assert np.array_equal((left+right)*8192, [3775, 3777])
    assert np.array_equal((left+right).astype('<f2').view('<u2'), [0x3760, 0x3760])
    assert np.array_equal(raw[1152000+offsets], [0xadb6, 0xadb4])


def test_small_center_scale():
    path = Path(__file__).resolve().parents[1]/'silicon/m1_whisper_small_scratch.npz'
    with np.load(path) as z:
        result, mu, gain, direct, extended = reconstruct(z)
        measured = z['scratch'][1152000:2304000].reshape(96, 1500, 8)
    assert np.array_equal(extended.reshape(1500, 96, 8).transpose(1, 0, 2), measured)
    assert result['validation_words'] == 1056000 and result['validation_mismatches'] == 0
    assert result['baseline_mismatches'] == 703581
    assert result['unrounded_center_mismatches'] == 179416
    assert result['direct_mismatches'] == [[462, 226], [481, 129], [713, 471]]
    rows, cols = np.array(result['direct_mismatches']).T
    assert np.array_equal(mu[rows, 0].astype('<f2').view('<u2'), [0x3682, 0x3666, 0x3605])
    assert np.array_equal(gain[rows, 0].astype('<f2').view('<u2'), [0x27da, 0x2a69, 0x2845])
    assert np.array_equal(direct[rows, cols], [0x036f, 0x0267, 0x83bc])
    assert np.array_equal(extended[rows, cols], [0x0370, 0x0268, 0x83bd])


def test_center_fit_requires_unique_solution():
    # First 64 lanes coincide with the mean: every gain maps them to zero.
    x = np.array([[1.]*64 + [0., 2.]*32])
    for word in (0, 0x7c00):
        with pytest.raises(ValueError, match='missing or ambiguous'):
            fit_rows(x, np.full((1, 64), word, '<u2'))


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
