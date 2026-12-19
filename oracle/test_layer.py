"""Check layer replay provenance without storing any model-derived tensors."""
import copy
import json
import struct

import pytest

from silicon.replay_layer import (CHECKPOINTS, LAYERS, ROOT, VOCAB, compare_graph,
                                  compare_prefill, compare_steps, step_summary,
                                  token_info, verify_reference)


def test_layer_reference():
    reference = json.loads((ROOT/'silicon/smollm2-layer0.json').read_text())
    report = copy.deepcopy(reference)
    assert len(report['projections']) == 7
    total = tiles = 0
    for op in report['projections'].values():
        m, n, k = op['shape']
        assert m == report['prompt_tokens'] and k % 32 == 0
        total += m*n
        tiles += ((m+31)//32)*((n+31)//32)
        op['rtl_sha256'] = op['reference_sha256']
    assert total == report['outputs'] == 165888
    assert tiles == report['tiles'] == 162
    verify_reference(report, reference)
    for key in ('prompt_token_sha256', 'model_sha256', 'vector_sha256'):
        with pytest.raises(ValueError, match=key):
            verify_reference({**report, key: '0'*64}, reference)
    op = report['projections']['blk.0.ffn_down.weight']
    op['rtl_sha256'] = '0'*64
    with pytest.raises(ValueError, match='output digest mismatch'):
        verify_reference(report, reference)


def block(layer, rows=32):
    stages = [('norm', 'RMS_NORM'), ('attn_norm', 'MUL'), ('Qcur', 'MUL_MAT'),
              ('Qcur', 'RESHAPE'), ('Qcur', 'ROPE'), ('Vcur', 'MUL_MAT'),
              ('Vcur', 'RESHAPE'), ('Kcur', 'MUL_MAT'), ('Kcur', 'RESHAPE'),
              ('Kcur', 'ROPE'), ('kqv_out', 'RESHAPE'), ('attn_out', 'MUL_MAT'),
              ('ffn_inp', 'ADD'), ('norm', 'RMS_NORM'), ('ffn_norm', 'MUL'),
              ('ffn_gate', 'MUL_MAT'), ('ffn_up', 'MUL_MAT'), ('ffn_swiglu', 'GLU'),
              ('ffn_out', 'MUL_MAT'), ('l_out', 'ADD')]
    tensors = []
    for name, op in stages:
        if layer == LAYERS-1 and name == 'ffn_inp':
            rows = 1
        tensors.append((f'{name}-{layer}', op, [576, rows, 1, 1], bytes(4*576*rows)))
    return tensors


def test_connected_checkpoints():
    ref = block(0)
    assert compare_graph(ref, ref, 0)[-1]['elements'] == 18432
    bad = ref.copy()
    bad[-1] = (*ref[-1][:3], bytes(7) + b'\x80' + ref[-1][3][8:])  # +0 vs -0
    with pytest.raises(ValueError, match='l_out-0 ADD word 1'):
        compare_graph(ref, bad, 0)
    with pytest.raises(ValueError, match='graph checkpoint 0'):
        compare_graph(ref, ref[::-1], 0)
    with pytest.raises(ValueError, match='missing graph checkpoints'):
        compare_graph(ref[:-1], ref[:-1], 0)


def test_prefill_logits_and_coverage():
    graph = [t for layer in range(LAYERS) for t in block(layer)]
    graph.append(('result_norm', 'MUL', [576, 1, 1, 1], bytes(4*576)))
    logits = bytearray(VOCAB*4)
    struct.pack_into('<f', logits, 701*4, 1.0)
    graph.append(('result_output', 'MUL_MAT', [VOCAB, 1, 1, 1], bytes(logits)))
    tokens = dict(prompt_tokens=32, sampled_token=701)
    assert len(compare_prefill(graph, graph, tokens)) == 602
    with pytest.raises(ValueError, match='argmax'):
        compare_prefill(graph, graph, dict(tokens, sampled_token=702))
    logits[-1] ^= 1
    altered = graph[:-1] + [(*graph[-1][:3], bytes(logits))]
    with pytest.raises(ValueError, match='result_output MUL_MAT word 49151'):
        compare_prefill(graph, altered, tokens)
    with pytest.raises(ValueError, match='missing graph checkpoints'):
        compare_prefill(graph[20:], graph[20:], tokens)
    with pytest.raises(ValueError, match='missing final normalization'):
        compare_prefill(graph[:-1], graph[:-1], tokens)


def test_submission_log():
    log = (b'FreeANE prompt tokens: 1 2\nFreeANE sampled token: 701\n'
           b'FreeANE: 0 device submissions\n')
    assert token_info(log, allow_zero=True)['model_submissions'] == 0
    with pytest.raises(RuntimeError):
        token_info(log)
    with pytest.raises(RuntimeError):
        token_info(log.split(b'FreeANE:')[0], allow_zero=True)


def test_decode_counters_and_ids():
    log = (b'FreeANE prompt tokens: 1 2\n'
           b'FreeANE cumulative submissions: 210\nFreeANE sampled token: 701\n'
           b'FreeANE cumulative submissions: 420\nFreeANE sampled token: 288\n'
           b'FreeANE: 420 device submissions\n')
    tokens = token_info(log, steps=2)
    assert tokens['sampled_tokens'] == [701, 288]
    zero = log.replace(b'210', b'0').replace(b'420', b'0')
    rtl = token_info(zero, allow_zero=True, steps=2)
    assert rtl['sampled_token_sha256'] == tokens['sampled_token_sha256']
    for bad in (log.replace(b'210', b'209'), log.replace(b': 420 device', b': 419 device')):
        with pytest.raises(RuntimeError, match='submission counts'):
            token_info(bad, steps=2)
    with pytest.raises(RuntimeError):
        token_info(log, steps=3)


def test_decode_attention_and_logits():
    ids = [701, 288]
    graph = []
    for step, token in enumerate(ids):
        for layer in range(LAYERS):
            graph.extend(block(layer, 1 if step else 32))
        graph.append(('result_norm', 'MUL', [576, 1, 1, 1], bytes(4*576)))
        logits = bytearray(VOCAB*4)
        struct.pack_into('<f', logits, token*4, 1.0)
        graph.append(('result_output', 'MUL_MAT', [VOCAB, 1, 1, 1], bytes(logits)))
    tokens = dict(prompt_tokens=32, sampled_tokens=ids)
    results = compare_steps(graph, graph, tokens)
    summary = step_summary(results, ids, [210, 420], [0, 0])
    assert summary[1]['logits_sha256'] != summary[0]['logits_sha256']
    assert summary[1]['attention_sha256'] != summary[0]['attention_sha256']
    with pytest.raises(ValueError, match='step 1'):
        step_summary(results, ids, [210, 420], [0, 1])
    with pytest.raises(ValueError, match='step 1: greedy token'):
        compare_steps(graph, graph, dict(tokens, sampled_tokens=[701, 701]))
    altered = graph.copy()
    index = CHECKPOINTS + 10
    t = altered[index]
    altered[index] = (*t[:3], b'\x01' + t[3][1:])
    with pytest.raises(ValueError, match='step 1: kqv_out-0 RESHAPE word 0'):
        compare_steps(graph, altered, tokens)


def test_decode_reference():
    import hashlib
    ref = json.loads((ROOT/'silicon/smollm2-decode.json').read_text())
    first = json.loads((ROOT/'silicon/smollm2-prefill.json').read_text())
    steps = ref['steps']
    assert len(steps) == 8 and ref['checkpoints'] == len(steps)*CHECKPOINTS
    assert steps[0]['logits_sha256'] == first['logits_sha256']
    assert steps[-1]['logits_sha256'] == ref['logits_sha256']
    assert ref['model_sha256'] == first['model_sha256']
    assert ref['prompt_token_sha256'] == first['prompt_token_sha256']
    ids = [s['sampled_token'] for s in steps]
    assert hashlib.sha256(struct.pack('<8i', *ids)).hexdigest() == ref['sampled_token_sha256']
    assert len({s['attention_sha256'] for s in steps}) == len(steps)
    for i, step in enumerate(steps):
        assert (step['step'], step['cumulative_hw'], step['cumulative_replay']) == (i, 210*(i+1), 0)
