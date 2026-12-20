from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from silicon import (
    layernorm_affine,
    layernorm_capture,
    norm_stages,
    oracle_batch,
    reduction,
    reduction_batch,
)


def test_batch_a_affine_design_and_verifier():
    disc = layernorm_affine.design('discovery')
    hold = layernorm_affine.design('holdout')
    assert layernorm_affine.fingerprint(disc) == layernorm_affine.PLANS['discovery']
    assert layernorm_affine.fingerprint(hold) == layernorm_affine.PLANS['holdout']
    assert str(disc['family']) != str(hold['family'])
    assert disc['x'].tobytes() != hold['x'].tobytes()

    for data in (disc, hold):
        sep = layernorm_affine.separation_matrix(data)
        assert sep['pair_count'] == 45
        assert sep['min_pair_differences'] >= 300

    # Synthetic dual-fill capture matching model 0 ('staged_extended_away')
    y = disc['predicted'][0].reshape(layernorm_affine.SHAPE)
    capture = dict(
        **layernorm_capture.META,
        plan_sha256=layernorm_affine.PLANS['discovery'],
        x=disc['x'],
        gain=disc['gain'],
        bias=disc['bias'],
        fills=np.array(layernorm_affine.FILLS),
        outputs=np.stack([y, y.copy()]),
    )
    res = layernorm_affine.verify_capture(capture, 'discovery')
    assert res['identity_control_errors'] == 0
    assert res['exact'] == ['staged_extended_away']
    assert all(res['errors'][m] > 0 for m in layernorm_affine.MODELS if m != 'staged_extended_away')

    # Corrupt one identity control word in both fills -> hard integrity failure
    bad_ctrl = dict(capture, outputs=capture['outputs'].copy())
    bad_ctrl['outputs'].view('<u2')[:, 0, 0, 1, 0] ^= 1
    with pytest.raises(ValueError, match='identity control mismatch'):
        layernorm_affine.verify_capture(bad_ctrl, 'discovery')

    # Corrupt one fill -> dual-fill failure
    bad_fill = dict(capture, outputs=capture['outputs'].copy())
    bad_fill['outputs'].view('<u2')[1, 0, 0, 1, 100] ^= 1
    with pytest.raises(ValueError, match='dual-fill'):
        layernorm_affine.verify_capture(bad_fill, 'discovery')


def test_batch_b_reduction_supplemental_and_split():
    # Original corpus preserved untouched
    orig = list(reduction.cases())
    assert len(orig) == 240

    manifest = reduction_batch.frozen_manifest()
    assert manifest['plan_sha256'] == reduction_batch.PLAN
    assert manifest['preserved_original_cases'] == 240
    assert manifest['supplemental_cases'] == 189
    assert len(manifest['model_separation']) == 28
    assert all(v > 0 for v in manifest['model_separation'].values())

    # Zero family leakage across discovery/holdout
    audit = manifest['split_audit']
    assert not (set(audit['discovery_families']) & set(audit['holdout_families']))

    # Signaling NaN payload bit-exactness preserved in supplemental cases
    snan = {m['name']: x for m, x in reduction_batch.supplemental_cases()
            if m['name'] == 'raw-snan-single-w64' and m['axis'] == 2}
    assert len(snan) == 1
    arr = snan['raw-snan-single-w64']
    assert int(arr[0, 0, 0]) == 0x7c01
    assert int(arr[0, 1, 0]) == 0xfc01


def test_batch_b_manifest_nan_signs(monkeypatch):
    # Simulate different host NaN propagation without changing input words.
    for native in (0x7fff, 0xffff):
        monkeypatch.setattr(reduction_batch, 'predict_raw_row', lambda *_: native)
        pair = np.array([0x7dff, 0xfdff], dtype='<u2')
        assert reduction_batch._manifest_word(pair, 'serial16') == 0x7fff
        assert reduction_batch._manifest_word(pair, 'serial32') == 0xffff
    monkeypatch.setattr(reduction_batch, 'predict_raw_row', lambda *_: 0xfe00)
    infs = np.array([0x7c00, 0xfc00], dtype='<u2')
    assert reduction_batch._manifest_word(infs, 'wide-sum') == 0x7e00
    assert reduction_batch._manifest_word(infs, 'sum32-raw') == 0x7e00


def test_batch_d_layernorm_stages_and_attribution(tmp_path):
    disc = norm_stages.design('discovery')
    hold = norm_stages.design('holdout')
    assert disc['plan_sha256'] == norm_stages.PLANS['discovery']
    assert hold['plan_sha256'] == norm_stages.PLANS['holdout']
    assert disc['family'] != hold['family']
    assert all(v['total'] > 0 for v in disc['model_separation'].values())

    # Partial hardware-format archive supplying only variance & rsqrt from m1_sq_serial192
    preds = disc['predictions']['m1_sq_serial192']
    x_u16 = disc['x'].view('<u2')
    archive = tmp_path / 'partial_stages.npz'
    np.savez(
        archive,
        **{
            '55/input': x_u16,
            'aa/input': x_u16,
            '55/variance': preds['variance'],
            'aa/variance': preds['variance'],
            '55/rsqrt': preds['rsqrt'],
            'aa/rsqrt': preds['rsqrt'],
        },
    )
    meta = dict(
        schema=norm_stages.SCHEMA,
        source='hardware',
        device='apple,t8103',
        placement='ANE',
        split='discovery',
        family=disc['family'],
        epsilon_u16=disc['epsilon_u16'],
        plan_sha256=disc['plan_sha256'],
        fills=[85, 170],
        graph_kind='staged',
        stages=['variance', 'rsqrt'],
        archive_sha256=sha256(archive.read_bytes()).hexdigest(),
        descriptor_set_sha256='a' * 64,
        placement_sha256='b' * 64,
    )
    mpath = tmp_path / 'manifest.json'
    mbytes = json.dumps(meta, sort_keys=True).encode()
    mpath.write_bytes(mbytes)
    reviewed = sha256(mbytes).hexdigest()

    rep = norm_stages.verify_stage_capture(archive, mpath, reviewed, split='discovery')
    assert rep['first_order_sensitive_stage'] == 'variance'
    assert rep['missing_stages'] == ['centered', 'squared', 'epsilon_arg']
    assert rep['complete'] is False
    assert rep['stages']['variance']['model_errors']['m1_sq_serial192'] == 0
    assert rep['stages']['rsqrt']['model_errors']['m1_sq_serial192'] == 0
    assert rep['stages']['rsqrt']['model_errors']['wide'] > 0


def test_batch_a_archived_m1_affine_captures():
    root = Path(__file__).resolve().parents[1] / 'silicon'
    for split, expected_sha, expected_pre_err in (
        ('discovery', '0ec386ea302d4db596317ecff3bebb622009993c0c6018b3a6925b201be78535', 19),
        ('holdout', '0bbf360fecb12d7253e6372cf286958e2007eb081270826c1d30541994e31e9a', 4),
    ):
        with np.load(root / f'm1_layernorm_affine_{split}.npz') as archive:
            data = dict(archive)
        rep = layernorm_capture.verify(data, affine=split)
        assert rep['words'] == 24576
        assert rep['identity_control_errors'] == 0
        if split == 'discovery':
            assert rep['output_sha256'] == expected_sha
        assert rep['errors']['staged_extended_away'] == expected_pre_err
        expected = layernorm_affine.design(split)
        pred = layernorm_affine.staged_extended_away_poszero(
            expected['control_z'].reshape(32, 768),
            expected['gain'].reshape(1, 768),
            expected['bias'].reshape(1, 768),
        )
        assert int(np.count_nonzero(pred != data['outputs'][0].reshape(32, 768).view('<u2'))) == 0

        # Conflicting flags fail cleanly
        with pytest.raises(ValueError, match='conflicting designs'):
            layernorm_capture.verify(data, swaps=True, affine=split)

        # Corrupted second fill fails dual-fill guard
        bad = dict(data, outputs=data['outputs'].copy())
        bad['outputs'].view('<u2')[1, 0, 0, 0, 0] ^= 1
        with pytest.raises(ValueError, match='dual-fill'):
            layernorm_capture.verify(bad, affine=split)


def test_batch_d_negative_paths(tmp_path):
    disc = norm_stages.design('discovery')
    preds = disc['predictions']['m1_sq_serial192']
    x_u16 = disc['x'].view('<u2')

    def make_archive(name, extra=None, drop_var=False, flip_fill=False):
        path = tmp_path / name
        arrays = {
            '55/input': x_u16,
            'aa/input': x_u16,
            '55/variance': preds['variance'],
            'aa/variance': preds['variance'].copy(),
        }
        if flip_fill:
            arrays['aa/variance'] = arrays['aa/variance'] ^ np.uint16(1)
        if drop_var:
            arrays.pop('aa/variance')
        if extra:
            arrays[extra] = preds['rsqrt']
        np.savez(path, **arrays)
        return path

    def base_meta(archive_path):
        return dict(
            schema=norm_stages.SCHEMA,
            source='hardware',
            device='apple,t8103',
            placement='ANE',
            split='discovery',
            family=disc['family'],
            epsilon_u16=disc['epsilon_u16'],
            plan_sha256=disc['plan_sha256'],
            fills=[85, 170],
            graph_kind='staged',
            stages=['variance'],
            archive_sha256=sha256(archive_path.read_bytes()).hexdigest(),
            descriptor_set_sha256='a' * 64,
            placement_sha256='b' * 64,
        )

    arch = make_archive('ok.npz')
    mpath = tmp_path / 'm.json'
    mbytes = json.dumps(base_meta(arch), sort_keys=True).encode()
    mpath.write_bytes(mbytes)
    good_sha = sha256(mbytes).hexdigest()

    # Unreviewed manifest digest
    with pytest.raises(ValueError, match='unreviewed'):
        norm_stages.verify_stage_capture(arch, mpath, '0' * 64, split='discovery')

    # Duplicate JSON key
    dup_bytes = b'{"schema":"x","schema":"y"}'
    dup_path = tmp_path / 'dup.json'
    dup_path.write_bytes(dup_bytes)
    with pytest.raises(ValueError, match='duplicate manifest field'):
        norm_stages.verify_stage_capture(arch, dup_path, sha256(dup_bytes).hexdigest(), split='discovery')

    # Invalid graph_kind
    bad_meta = base_meta(arch)
    bad_meta['graph_kind'] = 'fused-magic'
    bm_bytes = json.dumps(bad_meta, sort_keys=True).encode()
    bm_path = tmp_path / 'bad_kind.json'
    bm_path.write_bytes(bm_bytes)
    with pytest.raises(ValueError, match='graph_kind'):
        norm_stages.verify_stage_capture(arch, bm_path, sha256(bm_bytes).hexdigest(), split='discovery')

    # Missing tensor
    miss_arch = make_archive('miss.npz', drop_var=True)
    mm_bytes = json.dumps(base_meta(miss_arch), sort_keys=True).encode()
    mm_path = tmp_path / 'miss.json'
    mm_path.write_bytes(mm_bytes)
    with pytest.raises(ValueError, match='missing, duplicate or unexpected'):
        norm_stages.verify_stage_capture(miss_arch, mm_path, sha256(mm_bytes).hexdigest(), split='discovery')

    # Extra tensor
    ext_arch = make_archive('ext.npz', extra='55/rsqrt')
    em_bytes = json.dumps(base_meta(ext_arch), sort_keys=True).encode()
    em_path = tmp_path / 'ext.json'
    em_path.write_bytes(em_bytes)
    with pytest.raises(ValueError, match='missing, duplicate or unexpected'):
        norm_stages.verify_stage_capture(ext_arch, em_path, sha256(em_bytes).hexdigest(), split='discovery')

    # Dual-fill mismatch
    flip_arch = make_archive('flip.npz', flip_fill=True)
    fm_bytes = json.dumps(base_meta(flip_arch), sort_keys=True).encode()
    fm_path = tmp_path / 'flip.json'
    fm_path.write_bytes(fm_bytes)
    with pytest.raises(ValueError, match='unstable stage'):
        norm_stages.verify_stage_capture(flip_arch, fm_path, sha256(fm_bytes).hexdigest(), split='discovery')

    # Sanity: good archive still passes
    ok = norm_stages.verify_stage_capture(arch, mpath, good_sha, split='discovery')
    assert ok['stages']['variance']['words'] == 32


def test_unified_oracle_batch_manifest():
    m1 = oracle_batch.manifest()
    m2 = oracle_batch.manifest()
    assert m1['manifest_sha256'] == m2['manifest_sha256']
    assert m1['experimental_qualified_count'] == 0
    assert m1['captured_batches'] == ['A', 'B', 'C', 'D']
    assert m1['ready_batches'] == []
    assert m1['blocked_batches'] == ['E']
    assert m1['archive_inventory']['total_files'] == 76
    assert m1['batches']['A']['discovery']['staged_extended_away_poszero_errors'] == 0
    assert m1['batches']['A']['holdout']['staged_extended_away_poszero_errors'] == 0
    assert m1['batches']['C']['total_target_words'] == 1_572_864
    assert m1['batches']['D']['rmsnorm_softmax_corpus']['total_arrays_both_fills'] == 396
    assert m1['batches']['E']['hardware_submissions'] == 0


def test_oracle_batch_cli_smoke():
    for args in (
        ['-m', 'silicon.layernorm_affine', '--split', 'discovery'],
        ['-m', 'silicon.reduction_batch'],
        ['-m', 'silicon.norm_stages', '--split', 'holdout'],
        ['-m', 'silicon.oracle_batch', '--summary'],
    ):
        proc = subprocess.run([sys.executable, *args], capture_output=True, text=True, check=True)
        parsed = json.loads(proc.stdout)
        assert isinstance(parsed, dict)
