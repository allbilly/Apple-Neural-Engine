"""Master RTL-vs-oracle coverage audit across verified local M1 archives.

Also provides ``--pipe-hex OUT`` to export 4,096 mixed real-oracle vectors for
the clocked streaming pipeline testbench ``sim/m1_epilogue_pipe_tb.sv``.

Strictly offline; never modifies archives, descriptors, or qualification gates.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from silicon import h13_lut, layernorm_affine, oracle_batch
from silicon.gpt2_scratch import require

ROOT = Path(__file__).parent

# Exact classification of local M1 measurement files.
RTL_BIT_EXACT = {
    'm1_reduce_w64.npz': dict(rtl='rtl/m1/h13_reduce.sv', target='test-h13-reduce',
                              words=3290, scope='native width-64 sum/mean/max'),
    'm1_reduce_widths.npz': dict(rtl='rtl/m1/h13_reduce.sv', target='test-h13-reduce',
                                 words=66, scope='six width probes; empirical wide schedules'),
    'm1_reduce_batch_b.npz': dict(rtl='rtl/m1/h13_reduce.sv', target='test-h13-reduce',
                                  words=1716, scope='141 captured shapes across three axes'),
    'm1_activations_batch_c.npz': dict(
        rtl='rtl/m1/h13_activation.sv', target='test-h13-activation', words=1703936,
        scope='C64 measured ROM, C512 transfer, arithmetic matmul controls and fused K1/K256'),
    'm1_softmax_reciprocal.npz': dict(
        rtl='rtl/m1/softmax_rcp.sv + rtl/m1/h13_exp2.sv + rtl/m1/sum32.sv + rtl/m1/pe_affine.sv',
        target='test-softmax-raw', words=36864, scope='GPT-2 dyadic calibration and exponent transfer'),
    'm1_h13.npz': dict(rtl='rtl/m1/mac_engine.sv', target='test-runtime', scope='linear MAC baseline'),
    'm1_raw.npz': dict(rtl='rtl/m1/mac_engine.sv', target='test-runtime', scope='raw linear MAC baseline'),
    'm1_elementwise.npz': dict(rtl='rtl/m1/pe_square.sv', target='test-pe-square', words=65536,
                               scope='all 65,536 FP16 x*x and (x+0)^2 encodings'),
    'm1_activations.npz': dict(rtl='rtl/m1/pe_relu.sv + rtl/m1/pe_sigmoid.sv',
                               target='test-pe-relu + test-pe-sigmoid', words=131072,
                               scope='all 65,536 ReLU + 65,536 Sigmoid standalone encodings'),
    'm1_sum32.npz': dict(rtl='rtl/m1/sum32.sv', target='test-sum32', words=34560,
                         scope='32-row axis-2 GPT-2 bias-gradient sums'),
    'm1_sum32_extremes.npz': dict(rtl='rtl/m1/sum32.sv', target='test-sum32', words=3840,
                                  scope='finite overflow/cancellation extremes'),
    'm1_sum32_merge.npz': dict(rtl='rtl/m1/sum32.sv', target='test-sum32', words=5376,
                               scope='24-bit merge precision'),
    'm1_sum32_special.npz': dict(rtl='rtl/m1/sum32.sv', target='test-sum32', words=6144,
                                 scope='raw exponent-31 and signed-zero probes'),
    'm1_sum32_cancellation.npz': dict(rtl='rtl/m1/sum32.sv', target='test-sum32', words=3840,
                                      scope='exponent-31 cancellation'),
    'm1_gpt2_scratch.npz': dict(rtl='rtl/m1/sum32.sv', target='test-sum32', words=11520,
                                scope='finite scratch sweep (768 + 3072 cols)'),
    'm1_softmax_readout.npz': dict(rtl='rtl/m1/sum32.sv', target='test-sum32', words=384,
                                   scope='indirect width-32 axis-3 sums via softmax gradient'),
    'm1_layernorm_affine_discovery.npz': dict(rtl='rtl/m1/pe_affine.sv', target='test-pe-affine',
                                              words=24576, scope='Batch A affine discovery (gpt2_ln_matched)'),
    'm1_layernorm_affine_holdout.npz': dict(rtl='rtl/m1/pe_affine.sv', target='test-pe-affine',
                                            words=24576, scope='Batch A affine holdout (gpt2_ln_equal_variance)'),
    'm1_layernorm_sparse.npz': dict(rtl='rtl/m1/ln_regional.sv + rtl/m1/pe_affine.sv',
                                    target='test-ln-regional', words=24576,
                                    scope='sparse regional Tree 108578 (<=1 nonzero/octet)'),
    'm1_layernorm_folded.npz': dict(rtl='rtl/m1/ln_regional.sv + rtl/m1/pe_affine.sv',
                                    target='test-ln-regional', words=24576,
                                    scope='sparse regional Tree 108578'),
    'm1_layernorm_rotated.npz': dict(rtl='rtl/m1/ln_regional.sv + rtl/m1/pe_affine.sv',
                                     target='test-ln-regional', words=24576,
                                     scope='sparse regional Tree 108578'),
    'm1_layernorm_translated.npz': dict(rtl='rtl/m1/ln_regional.sv + rtl/m1/pe_affine.sv',
                                        target='test-ln-regional', words=24576,
                                        scope='sparse regional Tree 108578'),
    'm1_layernorm_crossing.npz': dict(rtl='rtl/m1/ln_regional.sv + rtl/m1/pe_affine.sv',
                                      target='test-ln-regional', words=24576,
                                      scope='sparse regional Tree 108578'),
    'm1_layernorm_pairs.npz': dict(rtl='rtl/m1/ln_regional.sv + rtl/m1/pe_affine.sv',
                                   target='test-ln-regional', words=24576,
                                   scope='sparse regional Tree 108578'),
    'm1_layernorm_regions.npz': dict(rtl='rtl/m1/ln_regional.sv + rtl/m1/pe_affine.sv',
                                     target='test-ln-regional', words=24576,
                                     scope='sparse regional Tree 108578'),
    'm1_layernorm_regional.npz': dict(rtl='rtl/m1/ln_regional.sv + rtl/m1/pe_affine.sv',
                                      target='test-ln-regional', words=24576,
                                      scope='sparse regional Tree 108578 holdout'),
}

ROW_RTL = 'rtl/m1/h13_reduce.sv + rtl/m1/h13_norm_stage.sv + rtl/m1/pe_affine.sv'
RTL_BIT_EXACT.update({
    'm1_h13_tree.npz': dict(rtl=ROW_RTL, target='test-h13-rows', words=36154,
                            scope='tree witnesses, gain calibration and independent holdout'),
    'm1_norm_batch_d.npz': dict(rtl=ROW_RTL+' + rtl/m1/h13_activation.sv + rtl/m1/softmax_rcp.sv',
                                target='test-h13-rows', words=2450336,
                                scope='130 graphs, isolated stages plus chained replay'),
    'm1_gpt2_epilogues.npz': dict(
        rtl=ROW_RTL+' + rtl/m1/gpt2_gelu.sv + rtl/m1/h13_exp2.sv + rtl/m1/softmax_rcp.sv',
        target='test-m1-oracles', words=135168, scope='GELU, zero-mask softmax and LayerNorm',
    ),
    'm1_whisper_scratch.npz': dict(rtl=ROW_RTL, target='test-h13-rows', words=576000,
                                   scope='tiny final affine from normalized scratch'),
    'm1_whisper_base_scratch.npz': dict(rtl=ROW_RTL, target='test-h13-rows', words=768000,
                                        scope='base final affine from normalized scratch'),
    'm1_whisper_small_scratch.npz': dict(rtl=ROW_RTL, target='test-h13-rows', words=2304000,
                                         scope='residual to normalized block; separate final affine'),
    'm1_whisper_products.npz': dict(rtl=ROW_RTL, target='test-h13-rows', words=64,
                                    scope='subnormal products'),
})
for name in ('nonzero', 'swaps', 'distinct', 'precision', 'multiple', 'multiple_bias',
             'irregular', 'boundary', 'dx', 'matched', 'variance', 'relocated',
             'equal_forward', 'witness'):
    RTL_BIT_EXACT[f'm1_layernorm_{name}.npz'] = dict(
        rtl=ROW_RTL, target='test-h13-rows', words=24576,
        scope='orthogonal gradient scale' if name in ('dx', 'variance', 'relocated')
        else 'folded LayerNorm and affine')

RTL_PARTIAL_OR_UNRESOLVED = {
    'm1_prefill_scratch.npz': dict(status='diagnostic', note='prefill scratch visibility only (Q/V exposed)'),
    'm1_latency.csv': dict(status='timing-data', note='T6 wall-clock sweep; internal telemetry blocked'),
    'm1_counters.json': dict(status='timing-data', note='T6 macOS service MIL DMA calibration'),
    'm1_paired.json': dict(status='timing-data', note='T6 matched-vector macOS timings and DMA'),
    'm1_ioreport.json': dict(status='timing-data', note='T6 macOS Core ML aggregate IOReport windows'),
    'm1_driver_timing.csv': dict(status='timing-data', note='T6 driver drain signatures'),
    'm1_tm_trial.json': dict(status='timing-data', note='T6 physical TM timestamps and Coreglass counters'),
    'm1_tm_calibration.json': dict(status='timing-data', note='T6 suspend, wrap and recording overhead'),
    'm1_tm_attribution.json': dict(status='timing-data', note='T6 matched per-tile event spans'),
    'm1_tm_cliff_historical.json': dict(
        status='timing-data',
        note='T6 historical capped vs old uncapped cliff; host overhead confounded'),
    'm1_tm_cliff_matched.json': dict(
        status='timing-data',
        note='T6 matched new-runtime capped vs uncapped cliff; isolates tile cap'),
    'm1_weight_split_1.json': dict(status='timing-data', note='T6 weight split measurements'),
    'm1_weight_split_2.json': dict(status='timing-data', note='T6 weight split measurements'),
    'm1_weight_composition.json': dict(
        status='timing-data',
        note='T6 host-timed split composition and buffer reuse; no TM telemetry'),
    'm1_weight_factorization.json': dict(
        status='timing-data',
        note='T6 host-timed equal-byte factorizations; runtime K/N tile limits'),
    'm1_weight_sweep.json': dict(
        status='timing-data',
        note='T6 host-timed fine sweep; slope knee at 64 MiB'),
    'm1_weight_sweep_3072.json': dict(
        status='timing-data',
        note='T6 host-timed fine sweep at K=3072; knee stays at 64 MiB'),
    'm1_input_density.json': dict(
        status='timing-data',
        note='T6 host-timed dense vs single-row input; no zero-row skipping'),
    'm1_cap_geometry.json': dict(
        status='timing-data',
        note='T6 capped-runtime plans at K=4096 and K=3072; cap is 64 MiB of bytes'),
    'm1_tm_sweep.json': dict(
        status='timing-data',
        note='T6 physical TM fine sweep; knee at 64 MiB, 68 MiB above frozen range'),
    'm1_tm_sweep_3072.json': dict(
        status='timing-data',
        note='T6 physical TM fine sweep at K=3072; knee stays at 64 MiB'),
    'm1_tm_sweep_interleaved.json': dict(
        status='timing-data',
        note='T6 physical TM interleaved E1 sweep; 64 MiB knee, 68 MiB outside frozen range'),
    'm1_tm_sweep_interleaved_r2_a.json': dict(
        status='timing-data',
        note='T6 interleaved E1 second repeat, first module load'),
    'm1_tm_sweep_interleaved_r2_b.json': dict(
        status='timing-data',
        note='T6 interleaved E1 second repeat, second module load'),
    'm1_tm_factorization.json': dict(
        status='timing-data',
        note='T6 physical TM equal-byte factorizations; split geometry is 2.2x cheaper'),
    'm1_tm_density.json': dict(
        status='timing-data',
        note='T6 physical TM dense vs single-row input; no zero-row skipping'),
    'm1_tm_reuse.json': dict(
        status='timing-data',
        note='T6 physical TM buffer reuse; no device residency penalty'),
    'm1_tm_composition.json': dict(
        status='timing-data',
        note='T6 physical TM split composition; totals are additive per tile'),
    'm1_sum_comparison.json': dict(status='timing-data', note='GGML CPU, projection and native ioctl'),
    'm1_t6_dma_once.json': dict(
        status='timing-data',
        note='T6 physical DMA probe trial; both counters zero and DART1 stream-15 latch'),
}


def audit():
    inv = oracle_batch.inventory_verified_archives()
    all_files = {item['file'] for g in inv['groups'].values() for item in g['files']}
    classified = set(RTL_BIT_EXACT) | set(RTL_PARTIAL_OR_UNRESOLVED)
    overlap = set(RTL_BIT_EXACT) & set(RTL_PARTIAL_OR_UNRESOLVED)
    missing = all_files - classified
    extra = classified - all_files
    require(not overlap and not missing and not extra,
            f'coverage mismatch: overlap={overlap} missing={missing} extra={extra}')

    # Confirm every referenced RTL module file exists on disk.
    repo = ROOT.parent
    for fname, info in RTL_BIT_EXACT.items():
        for part in info['rtl'].split('+'):
            rel = part.strip()
            require((repo / rel).is_file(), f'missing RTL file {rel} referenced by {fname}')

    total_words = sum(info.get('words', 0) for info in RTL_BIT_EXACT.values())
    mb = oracle_batch.manifest()
    return dict(
        total_archives=len(all_files),
        rtl_bit_exact_archives=len(RTL_BIT_EXACT),
        diagnostic_archives=sum(info['status'] == 'diagnostic'
                                for info in RTL_PARTIAL_OR_UNRESOLVED.values()),
        timing_archives=sum(info['status'] == 'timing-data'
                            for info in RTL_PARTIAL_OR_UNRESOLVED.values()),
        verified_bit_exact_words=total_words,
        captured_batches=mb['captured_batches'],
        blocked_batches=mb['blocked_batches'],
        experimental_qualified_count=mb['experimental_qualified_count'],
        rtl_bit_exact=RTL_BIT_EXACT,
        rtl_partial_or_unresolved=RTL_PARTIAL_OR_UNRESOLVED,
    )


def export_pipe_hex(out_path, count=4096):
    """Export 4,096 mixed real-oracle vectors for m1_epilogue_pipe_tb.sv.

    Line format (17 hex chars): {op:1x}{a:04x}{b:04x}{c:04x}{expected_y:04x}
      op 0: pe_square (m1_elementwise.npz)
      op 1: pe_relu   (m1_activations.npz)
      op 2: pe_sigmoid(m1_activations.npz)
      op 3: pe_affine (m1_layernorm_affine_discovery.npz + holdout)
      op 4: gpt2_gelu (m1_gpt2_epilogues.npz)
      op 5: h13_exp2  (exact H13 exp2 LUT)
    """
    with np.load(ROOT / 'm1_elementwise.npz') as d:
        sq_x, sq_y = d['x'], d['sq']
    with np.load(ROOT / 'm1_activations.npz') as d:
        act_x, relu_y, sig_y = d['x'], d['relu'], d['sigmoid']
    disc = layernorm_affine.design('discovery')
    with np.load(ROOT / 'm1_layernorm_affine_discovery.npz') as d:
        aff_z = disc['control_z'].reshape(-1).view('<u2')
        aff_g = np.broadcast_to(disc['gain'].reshape(1, 768).view('<u2'), (32, 768)).reshape(-1)
        aff_b = np.broadcast_to(disc['bias'].reshape(1, 768).view('<u2'), (32, 768)).reshape(-1)
        aff_y = d['outputs'][0].reshape(-1).view('<u2')
    with np.load(ROOT / 'm1_gpt2_epilogues.npz') as d:
        gelu_x = d['gelu_32_3072_forward_x0'].ravel()
        gelu_y = d['gelu_32_3072_forward'][0].ravel()
    exp_x = np.arange(65536, dtype='<u2')
    exp_y = h13_lut.h13_exp2(exp_x)

    rng = np.random.default_rng(20261220)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('w') as f:
        for i in range(count):
            op = i % 6
            if op == 0:
                idx = int(rng.integers(0, len(sq_x)))
                a, b, c, y = int(sq_x[idx]), 0, 0, int(sq_y[idx])
            elif op == 1:
                idx = int(rng.integers(0, len(act_x)))
                a, b, c, y = int(act_x[idx]), 0, 0, int(relu_y[idx])
            elif op == 2:
                idx = int(rng.integers(0, len(act_x)))
                a, b, c, y = int(act_x[idx]), 0, 0, int(sig_y[idx])
            elif op == 3:
                idx = int(rng.integers(0, len(aff_z)))
                a, b, c, y = int(aff_z[idx]), int(aff_g[idx]), int(aff_b[idx]), int(aff_y[idx])
            elif op == 4:
                idx = int(rng.integers(0, len(gelu_x)))
                a, b, c, y = int(gelu_x[idx]), 0, 0, int(gelu_y[idx])
            else:
                idx = int(rng.integers(0, len(exp_x)))
                a, b, c, y = int(exp_x[idx]), 0, 0, int(exp_y[idx])
            f.write(f'{op:1x}{a:04x}{b:04x}{c:04x}{y:04x}\n')
    return count


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pipe-hex', type=Path, help='export 4,096 mixed-op vectors for pipe TB')
    parser.add_argument('--summary', action='store_true', help='omit per-file maps')
    args = parser.parse_args()
    if args.pipe_hex:
        n = export_pipe_hex(args.pipe_hex)
        print(f'exported {n} mixed-op streaming vectors to {args.pipe_hex}')
    else:
        rep = audit()
        if args.summary:
            rep = {k: v for k, v in rep.items() if k not in ('rtl_bit_exact', 'rtl_partial_or_unresolved')}
        print(json.dumps(rep, indent=2))
