"""Unified offline oracle-batch registry, archive inventory, and freeze verifier.

Implements step 1 of the oracle-first, batch-oriented workflow in
``todo.md#oracle-batches`` across all five batches:
  - Batch A (T5 affine):        locally ready on validated 32x768 GPT-2 forward
  - Batch B (T2 + T3):          T2 4-submission admission + T3 240 original + 189 supplemental cases
  - Batch C (T4 activations):   6 ops x 2 modes x 65,536 words x 2 fills + K=1/K=256 matmul controls
  - Batch D (T5 norm stages):   16-input RMSNorm/softmax corpus + order-sensitive LayerNorm 5-stage spec
  - Batch E (T6 timing):        matched DMA/banking/tile experiment matrix (telemetry blocked)

Strictly offline; never accesses hardware, never modifies descriptors, and
never authorizes experimental execution paths.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from silicon import (
    activation_probe,
    anec_compat,
    anec_reduction,
    layernorm_affine,
    norm_probe,
    norm_stages,
    reduction,
    reduction_batch,
    timing_audit,
)
from silicon.gpt2_scratch import require

ROOT = Path(__file__).parent
SCHEMA = 'freeane-oracle-batch-manifest-v1'

ARCHIVE_GROUPS = {
    'linear-baseline': (
        'm1_h13.npz',
        'm1_raw.npz',
    ),
    'T3-reductions': (
        'm1_sum32.npz',
        'm1_sum32_extremes.npz',
        'm1_sum32_merge.npz',
        'm1_sum32_special.npz',
        'm1_sum32_cancellation.npz',
        'm1_softmax_readout.npz',
        'm1_reduce_w64.npz',
        'm1_reduce_widths.npz',
        'm1_reduce_batch_b.npz',
    ),
    'T4-activation-controls': (
        'm1_activations.npz',
        'm1_activations_batch_c.npz',
    ),
    'T5-elementwise-and-epilogues': (
        'm1_elementwise.npz',
        'm1_gpt2_epilogues.npz',
        'm1_softmax_reciprocal.npz',
        'm1_gpt2_scratch.npz',
        'm1_prefill_scratch.npz',
        'm1_norm_batch_d.npz',
        'm1_h13_tree.npz',
    ),
    'T5-gpt2-layernorm': (
        'm1_layernorm_nonzero.npz',
        'm1_layernorm_swaps.npz',
        'm1_layernorm_sparse.npz',
        'm1_layernorm_folded.npz',
        'm1_layernorm_rotated.npz',
        'm1_layernorm_translated.npz',
        'm1_layernorm_crossing.npz',
        'm1_layernorm_distinct.npz',
        'm1_layernorm_precision.npz',
        'm1_layernorm_multiple.npz',
        'm1_layernorm_multiple_bias.npz',
        'm1_layernorm_irregular.npz',
        'm1_layernorm_pairs.npz',
        'm1_layernorm_regions.npz',
        'm1_layernorm_regional.npz',
        'm1_layernorm_boundary.npz',
        'm1_layernorm_dx.npz',
        'm1_layernorm_matched.npz',
        'm1_layernorm_variance.npz',
        'm1_layernorm_relocated.npz',
        'm1_layernorm_equal_forward.npz',
        'm1_layernorm_witness.npz',
        'm1_layernorm_affine_discovery.npz',
        'm1_layernorm_affine_holdout.npz',
    ),
    'T5-whisper-scratch': (
        'm1_whisper_scratch.npz',
        'm1_whisper_base_scratch.npz',
        'm1_whisper_small_scratch.npz',
        'm1_whisper_products.npz',
    ),
    'GGML-timing': ('m1_sum_comparison.json',),
    'T6-timing': (
        'm1_tm_trial.json',
        'm1_tm_cliff_historical.json',
        'm1_tm_cliff_matched.json',
        'm1_tm_calibration.json', 'm1_tm_attribution.json',
        'm1_latency.csv',
        'm1_driver_timing.csv',
        'm1_weight_split_1.json',
        'm1_weight_split_2.json',
        'm1_weight_composition.json',
        'm1_weight_factorization.json',
        'm1_weight_sweep.json',
        'm1_weight_sweep_3072.json',
        'm1_input_density.json',
        'm1_cap_geometry.json',
        'm1_tm_sweep.json',
        'm1_tm_sweep_3072.json',
        'm1_tm_sweep_interleaved.json',
        'm1_tm_sweep_interleaved_r2_a.json',
        'm1_tm_sweep_interleaved_r2_b.json',
        'm1_tm_factorization.json',
        'm1_tm_density.json',
        'm1_tm_reuse.json',
        'm1_tm_composition.json',
        'm1_counters.json',
        'm1_ioreport.json',
        'm1_paired.json',
        'm1_t6_dma_once.json',
    ),
}


def inventory_verified_archives():
    """Inventory all verified local M1 measurement files with SHA-256 digests."""
    groups = {}
    accounted = set()
    total_files = 0
    total_bytes = 0
    for group, names in ARCHIVE_GROUPS.items():
        items = []
        for name in names:
            path = ROOT / name
            require(path.is_file(), f'missing verified archive: {name}')
            raw = path.read_bytes()
            items.append(dict(file=name, bytes=len(raw), sha256=sha256(raw).hexdigest()))
            accounted.add(name)
            total_files += 1
            total_bytes += len(raw)
        groups[group] = dict(count=len(items), files=items)

    # Confirm no checked-in m1_* data archive was silently omitted from the inventory.
    on_disk = {
        p.name for p in ROOT.glob('m1_*')
        if p.suffix in ('.npz', '.csv', '.json')
    }
    untracked = sorted(on_disk - accounted)
    require(not untracked, f'uninventoried local archives: {untracked}')
    return dict(total_files=total_files, total_bytes=total_bytes, groups=groups)


def _canonical_sha256(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _batch_a_affine():
    disc = layernorm_affine.report('discovery')
    hold = layernorm_affine.report('holdout')
    require(disc['plan_sha256'] == layernorm_affine.PLANS['discovery'], 'Batch A discovery drift')
    require(hold['plan_sha256'] == layernorm_affine.PLANS['holdout'], 'Batch A holdout drift')
    require(disc['family'] != hold['family'], 'Batch A family overlap')
    disc_cap = ROOT / 'm1_layernorm_affine_discovery.npz'
    hold_cap = ROOT / 'm1_layernorm_affine_holdout.npz'
    both_captured = disc_cap.is_file() and hold_cap.is_file()
    disc_entry = dict(
        family=disc['family'],
        plan_sha256=disc['plan_sha256'],
        control_forward_sha256=disc['control_forward_sha256'],
        identity_control_words=disc['identity_control_words'],
        min_pair_differences=disc['separation']['min_pair_differences'],
    )
    hold_entry = dict(
        family=hold['family'],
        plan_sha256=hold['plan_sha256'],
        control_forward_sha256=hold['control_forward_sha256'],
        identity_control_words=hold['identity_control_words'],
        min_pair_differences=hold['separation']['min_pair_differences'],
    )
    if both_captured:
        for split, path, entry in (('discovery', disc_cap, disc_entry),
                                   ('holdout', hold_cap, hold_entry)):
            with np.load(path) as cap:
                v = layernorm_affine.verify_capture(cap, split=split)
                expected = layernorm_affine.design(split)
                poszero = layernorm_affine.staged_extended_away_poszero(
                    expected['control_z'].reshape(32, 768),
                    expected['gain'].reshape(1, 768),
                    expected['bias'].reshape(1, 768),
                )
                actual = cap['outputs'][0].reshape(32, 768).view('<u2')
                entry['output_sha256'] = v['output_sha256']
                entry['identity_control_errors'] = v['identity_control_errors']
                entry['staged_extended_away_errors'] = v['errors']['staged_extended_away']
                entry['staged_extended_away_poszero_errors'] = int(np.count_nonzero(poszero != actual))
    return dict(
        id='A',
        area='T5-affine',
        status='captured' if both_captured else 'local-ready',
        qualified_program='layernorm_32_768_forward',
        scope='GPT-2 32x768 forward only; Whisper needs independent confirmation',
        fills=list(layernorm_affine.FILLS),
        models=list(layernorm_affine.MODELS),
        discovery=disc_entry,
        holdout=hold_entry,
    )


def _batch_b_reductions():
    t2_qualified = any(d == anec_reduction.PACKAGES['sum']
                       for *_, d in anec_compat.QUALIFIED)
    admission_rows = [
        dict(index=i, input_sha256=sha256(row).hexdigest(), fill=fill)
        for i, (row, fill) in enumerate(anec_reduction.minimal_sequence())
    ]
    followup_rows = anec_reduction.inputs()
    orig_cases = list(reduction.cases())
    orig_shapes = {tuple(m['shape']) for m, _ in orig_cases}
    orig_axis_shapes = {(m['axis'], tuple(m['shape'])) for m, _ in orig_cases}
    require(len(orig_cases) == 240 and len(orig_shapes) == 139
            and len(orig_axis_shapes) == 141, 'original reduction corpus changed')

    supp = reduction_batch.summary()
    require(supp['plan_sha256'] == reduction_batch.PLAN, 'Batch B supplemental drift')
    b_captured = all((ROOT / name).is_file() for name in (
        'm1_reduce_w64.npz', 'm1_reduce_widths.npz', 'm1_reduce_batch_b.npz'))
    b_status = 'captured' if b_captured else ('qualified' if t2_qualified else 'blocked-path')
    return dict(
        id='B',
        area='T2-admission+T3-reductions',
        status=b_status,
        t2_admission=dict(
            status='captured' if b_captured else ('qualified' if t2_qualified else 'blocked-path'),
            package_sha256=anec_reduction.PACKAGES['sum'],
            admission_submissions=len(admission_rows),
            stop_after_admission=True,
            admission_plan_sha256=_canonical_sha256(admission_rows),
            followup_rows_per_fill=int(len(followup_rows)),
            followup_input_sha256=sha256(followup_rows.tobytes()).hexdigest(),
        ),
        t3_reductions=dict(
            status='captured' if b_captured else 'blocked-path',
            priority_widths=[48, 64, 1025],
            preserved_original=dict(
                cases=len(orig_cases),
                unique_shapes=len(orig_shapes),
                axis_shape_pairs=len(orig_axis_shapes),
                by_split=supp['split_audit']['original_by_split'],
            ),
            supplemental=dict(
                plan_sha256=supp['plan_sha256'],
                cases=supp['supplemental_cases'],
                unique_vectors=supp['unique_supplemental_vectors'],
                by_split=supp['split_audit']['supplemental_by_split'],
                models=list(reduction_batch.MODELS),
            ),
            discovery_families=supp['split_audit']['discovery_families'],
            holdout_families=supp['split_audit']['holdout_families'],
        ),
    )


def _batch_c_activations():
    x_sha = sha256(activation_probe.X.tobytes()).hexdigest()
    spec = dict(
        operations=list(activation_probe.OPS),
        modes=list(activation_probe.MODES),
        geometries=dict(activation_probe.GEOMETRY),
        fills=list(activation_probe.FILLS),
        encodings_per_table=int(len(activation_probe.X)),
        input_table_sha256=x_sha,
        total_target_words=len(activation_probe.OPS) * len(activation_probe.MODES)
        * len(activation_probe.X) * len(activation_probe.FILLS),
        matched_matmul_controls={
            'k1_identity': dict(shape=[1, 1, 64, 1], weight='identity-1x1', purpose='scalar matmul control'),
            'k256_identity': dict(shape=[1, 1, 64, 256], weight='identity-256x256', purpose='width-256 matmul control'),
        },
        chain_classification={
            'single_task_lookup_candidates': ['silu', 'tanh', 'gelu', 'exp', 'erf'],
            'multi_task_chains': ['softplus'],
            'composed_separate': ['x_mul_sigmoid'],
            'forbid_fused_synthesis_from_composition': True,
        },
        archived_standalone_controls=sorted(activation_probe.hashes),
    )
    c_captured = (ROOT / 'm1_activations_batch_c.npz').is_file()
    return dict(
        id='C',
        area='T4-activations',
        status='captured' if c_captured else 'blocked-path',
        plan_sha256=_canonical_sha256(spec),
        **spec,
    )


def _batch_d_normalization():
    # Existing RMSNorm + softmax corpus counts (16 inputs, 182 output arrays per fill).
    wide_keys = [k for k, _ in norm_probe.tensors() if k.startswith('wide/')]
    input_keys = [k for k in wide_keys if k.endswith('/input')]
    output_keys = [k for k in wide_keys if not k.endswith('/input')]
    require(len(input_keys) == 16 and len(output_keys) == 182, 'norm_probe corpus counts changed')

    ln_disc = norm_stages.report('discovery')
    ln_hold = norm_stages.report('holdout')
    require(ln_disc['plan_sha256'] == norm_stages.PLANS['discovery'], 'Batch D discovery drift')
    require(ln_hold['plan_sha256'] == norm_stages.PLANS['holdout'], 'Batch D holdout drift')
    require(ln_disc['family'] != ln_hold['family'], 'Batch D family overlap')

    rmsnorm_spec = dict(
        schema='freeane-norm-v1',
        partial_schema='freeane-norm-partial-v1',
        epsilon=1e-6,
        input_datasets=len(input_keys),
        output_arrays_per_fill=len(output_keys),
        total_arrays_both_fills=2 * len(wide_keys),
        graph_kinds=['primitive', 'staged', 'end-to-end'],
        corpus_keys_sha256=_canonical_sha256(sorted(wide_keys)),
    )
    d_captured = (ROOT / 'm1_norm_batch_d.npz').is_file()
    return dict(
        id='D',
        area='T5-normalization-stages',
        status='captured' if d_captured else 'blocked-path',
        rmsnorm_softmax_corpus=rmsnorm_spec,
        layernorm_order_sensitive_stages=dict(
            schema=norm_stages.SCHEMA,
            epsilon_u16=f'0x{norm_stages.EPSILON_U16:04x}',
            stages=[s for s, _ in norm_stages.STAGES],
            models=list(norm_stages.MODELS),
            graph_kinds=list(norm_stages.GRAPH_KINDS),
            discovery=dict(
                family=ln_disc['family'],
                plan_sha256=ln_disc['plan_sha256'],
                control_forward_sha256=ln_disc['control_forward_sha256'],
            ),
            holdout=dict(
                family=ln_hold['family'],
                plan_sha256=ln_hold['plan_sha256'],
                control_forward_sha256=ln_hold['control_forward_sha256'],
            ),
        ),
    )


def _batch_e_timing():
    from silicon.t6_controls import plan

    exps = timing_audit.experiments()
    controls = plan()
    return dict(
        id='E',
        area='T6-performance',
        status='blocked-telemetry',
        hardware_submissions=0,
        independent_of_numerical_fitting=True,
        plan_sha256=_canonical_sha256(exps),
        experiments=exps,
        weight_controls=controls,
        weight_controls_sha256=_canonical_sha256(controls),
    )


def manifest():
    """Build and verify the complete frozen cross-batch oracle manifest."""
    archives = inventory_verified_archives()
    batches = {
        'A': _batch_a_affine(),
        'B': _batch_b_reductions(),
        'C': _batch_c_activations(),
        'D': _batch_d_normalization(),
        'E': _batch_e_timing(),
    }
    doc = dict(
        schema=SCHEMA,
        experimental_qualified_count=len(anec_compat.QUALIFIED),
        captured_batches=[k for k, v in batches.items() if v['status'] == 'captured'],
        ready_batches=[k for k, v in batches.items() if v['status'] == 'local-ready'],
        blocked_batches=[k for k, v in batches.items() if v['status'] not in ('captured', 'local-ready')],
        archive_inventory=archives,
        batches=batches,
    )
    doc['manifest_sha256'] = _canonical_sha256(doc)
    return doc


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', action='store_true', help='omit per-file archive list')
    args = parser.parse_args()
    doc = manifest()
    if args.summary:
        doc['archive_inventory'] = dict(
            total_files=doc['archive_inventory']['total_files'],
            total_bytes=doc['archive_inventory']['total_bytes'],
            groups={k: v['count'] for k, v in doc['archive_inventory']['groups'].items()},
        )
    print(json.dumps(doc, indent=2))
