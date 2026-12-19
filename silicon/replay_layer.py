"""Trace SmolLM2 F16 prefill and greedy decoding on Asahi; replay via RTL."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes as c
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import tempfile

import numpy as np

from silicon.bulk_replay import ROOT, digest, encode, exchange, replay_rtl_hash

PROMPT = ('The history of the printing press begins with movable type in East Asia. '
          'By the fifteenth century, metal type and oil-based ink made books cheap enough for ordinary')
OBSERVER = ROOT/'build/layer-trace.so'
GRAPH = ROOT/'build/graph-trace.so'
SIM = ROOT/'build/bulk/Vbulk_replay'
LAYERS = 30
VOCAB = 49152
CHECKPOINTS = LAYERS*20 + 2
PROJECTIONS = LAYERS*7


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda: f.read(1 << 20), b''):
            h.update(buf)
    return h.hexdigest()


def revision(path):
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=path, text=True).strip()


def fingerprint(value):
    return digest(json.dumps(value, sort_keys=True, separators=(',', ':')).encode())


def step_summary(graph, ids, hw, replay_counts):
    """Bind every greedy sample to its attention results, logits and counters."""
    if len(graph) != CHECKPOINTS*len(ids) or len(hw) != len(ids) or len(replay_counts) != len(ids):
        raise ValueError('missing step observations')
    steps = []
    for i, token in enumerate(ids):
        tensors = graph[i*CHECKPOINTS:(i+1)*CHECKPOINTS]
        attention = [t for t in tensors if t['name'].startswith('kqv_out-')]
        if ([t['name'] for t in attention] != [f'kqv_out-{j}' for j in range(LAYERS)]
                or tensors[-1]['name'] != 'result_output' or tensors[-1]['elements'] != VOCAB
                or hw[i] != PROJECTIONS*(i+1) or replay_counts[i] != 0):
            raise ValueError(f'incomplete decode step {i}')
        steps.append(dict(step=i, sampled_token=token, cumulative_hw=hw[i],
                          cumulative_replay=replay_counts[i],
                          attention_sha256=fingerprint(attention),
                          logits_sha256=tensors[-1]['hardware_sha256']))
    return steps


def provenance(report):
    keys = ('model_sha256', 'hardware', 'layer', 'prompt_sha256', 'prompt_tokens',
            'prompt_token_sha256', 'sampled_token_sha256', 'vector_sha256', 'tiles', 'outputs')
    result = {k: report[k] for k in keys}
    result['projections'] = {}
    for name, op in report['projections'].items():
        if op['reference_sha256'] != op['rtl_sha256']:
            raise ValueError(f'{name}: output digest mismatch')
        result['projections'][name] = {k: op[k] for k in (
            'shape', 'weight_sha256', 'input_sha256', 'scales_sha256', 'reference_sha256')}
    if report['layer'] == 'all':
        connected = report['connected']
        graph = connected['checkpoints']
        ids = report.get('sampled_tokens', [report['sampled_token']])
        count = len(ids)
        if any(t['hardware_sha256'] != t['replay_sha256'] for t in graph):
            raise ValueError('checkpoint digest mismatch')
        if (connected['sampled_token_sha256'] != report['sampled_token_sha256'] or
                connected['sampled_token'] != report['sampled_token'] or
                connected.get('sampled_tokens', [connected['sampled_token']]) != ids or
                not ids or ids[0] != report['sampled_token'] or
                digest(np.asarray(ids, '<i4').tobytes()) != report['sampled_token_sha256']):
            raise ValueError('sampled token mismatch')
        if (len(graph) != CHECKPOINTS*count or graph[-1]['name'] != 'result_output' or
                len(result['projections']) != PROJECTIONS*count or report['model_submissions'] != PROJECTIONS*count
                or connected['hardware_submissions'] != 0):
            raise ValueError('incomplete inference coverage')
        if count > 1:
            result['steps'] = step_summary(graph, ids, report['cumulative_submissions'],
                                           connected['cumulative_submissions'])
        # Store ordered, compact data fingerprints; detailed hashes remain in the run report.
        result.update(projections_sha256=fingerprint(result.pop('projections')),
                      checkpoints_sha256=fingerprint(graph), logits_sha256=graph[-1]['hardware_sha256'],
                      checkpoint_words=sum(t['elements'] for t in graph), checkpoints=len(graph),
                      sampled_token=report['sampled_token'], hardware_submissions=report['model_submissions'],
                      replay_submissions=connected['hardware_submissions'])
    return result


def verify_reference(report, reference):
    actual = provenance(report)
    if actual != reference:
        changed = [key for key in actual.keys() | reference.keys()
                   if actual.get(key) != reference.get(key)]
        raise ValueError(f'layer reference mismatch: {changed}')


def weights(model, layer):
    from gguf import GGUFReader
    prefixes = tuple(f'blk.{i}.' for i in (range(LAYERS) if layer == 'all' else [layer]))
    matrices = {t.name: t.data for t in GGUFReader(model).tensors
                if t.name.startswith(prefixes) and len(t.shape) == 2}
    names = ('attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down')
    if set(matrices) != {prefix + name + '.weight' for prefix in prefixes for name in names}:
        raise ValueError('expected seven SmolLM2 projections per layer')
    for name, w in matrices.items():
        n, k = w.shape
        if not (w.dtype == np.float16 and 192 <= n <= 16384 and 192 <= k <= 4096
                and n % 32 == k % 32 == 0):
            raise ValueError(f'unsupported layer weight: {name}')
    return matrices


def environment(directory, matrices, layer):
    with (directory/'targets').open('xb') as f:
        for w in matrices.values():
            f.write(struct.pack('<ii', *w.shape))
            f.write(w.tobytes())
    env = dict(os.environ, LD_PRELOAD=str(OBSERVER), FREEANE_LAYER_TRACE=str(directory))
    for key in ('FREEANE_TRACE', 'FREEANE_REPLAY_FD', 'FREEANE_GRAPH_LAYER'):
        env.pop(key, None)
    if layer is not None:
        env.update(LD_PRELOAD=f'{OBSERVER}:{GRAPH}', FREEANE_GRAPH_LAYER=str(layer))
    return env


def token_info(log, allow_zero=False, steps=1):
    counts = re.findall(rb'FreeANE: (\d+) device submissions', log)
    prompts = re.findall(rb'FreeANE prompt tokens: ([0-9 ]+)', log)
    sampled = [int(x) for x in re.findall(rb'FreeANE sampled token: (\d+)', log)]
    if (len(counts) != 1 or (not allow_zero and int(counts[0]) == 0)
            or b'FreeANE simulation:' in log or len(prompts) != 1 or len(sampled) != steps):
        raise RuntimeError(f'expected HW prefill and {steps} samples: {log[-800:]!r}')
    cumulative = [int(x) for x in re.findall(rb'FreeANE cumulative submissions: (\d+)', log)]
    if steps > 1:
        expected = [0 if allow_zero else PROJECTIONS*(i+1) for i in range(steps)]
        if cumulative != expected or cumulative[-1] != int(counts[0]):
            raise RuntimeError(f'wrong submission counts: {cumulative}, expected {expected}')
    ids = np.array(prompts[0].split(), dtype='<i4')
    return dict(prompt_sha256=digest(PROMPT.encode()), prompt_tokens=len(ids),
                prompt_token_sha256=digest(ids.tobytes()),
                 sampled_token_sha256=digest(np.asarray(sampled, '<i4').tobytes()),
                 sampled_token=sampled[0], sampled_tokens=sampled,
                 cumulative_submissions=cumulative, model_submissions=int(counts[0]))


def capture(directory, binary, model, matrices, layer=None, steps=1):
    env = environment(directory, matrices, layer)
    with (Path.home()/'ane.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = subprocess.run([binary, '-m', model, '-n', str(steps), PROMPT],
                                env=env, capture_output=True, check=True)
    tokens = token_info(result.stderr, steps=steps)
    ops = {}
    if len(list(directory.glob('op-*'))) != steps*len(matrices):
        raise RuntimeError('unexpected number of projection captures')
    for i in range(steps*len(matrices)):
        step = i//len(matrices)
        with (directory/f'op-{i}').open('rb') as f:
            index, m, n, k = struct.unpack('<4i', f.read(16))
            if not 0 <= index < len(matrices):
                raise ValueError('invalid weight index')
            name = list(matrices)[index]
            rows = 1 if step or name.startswith(f'blk.{LAYERS-1}.ffn_') else tokens['prompt_tokens']
            if (step, name) in ops or (n, k) != matrices[name].shape or m != rows:
                raise ValueError(f'unexpected projection at step {step}: {name} {(m,n,k)}')
            x = np.fromfile(f, '<f4', m*k).reshape(m, k)
            y = np.fromfile(f, '<f4').reshape(m, n)
            ops[step, name] = (x, y)
    return ops, tokens


def replay(workers, pool, scaler, w, x, y, stream_hash, image, respond=None):
    m, k = x.shape
    n = len(w)
    a = np.empty((m, k), '<f2')
    scales = np.empty(m, '<f4')
    if not scaler(m, n, k, *(t.ctypes.data for t in (w, x, a, scales))):
        raise ValueError('invalid input scaling')
    ref = (y * scales[:, None]).astype('<f2')
    out = np.empty_like(ref)
    hashes = []
    batches = [[] for _ in workers]
    for row in range(0, m, 32):
        for col in range(0, n, 32):
            rows, cols = slice(row, row+32), slice(col, col+32)
            packet = encode(w[cols], a[rows], ref[rows, cols], raw=True)
            stream_hash.update(packet)
            hashes.append(digest(packet))
            if image:
                image.write(packet)
            batches[(len(hashes)-1) % len(workers)].append((row, col, packet))

    def simulate(proc, batch):
        cycles = 0
        for row, col, packet in batch:
            result, _ = exchange(proc, packet, capture=out[row:row+32, col:col+32])
            if result['failed']:
                raise RuntimeError(f'tile row={row} col={col}: {result}')
            cycles += result['cycles']
        return cycles

    cycles = sum(pool.map(simulate, workers, batches))
    restored = out.astype('<f4') / scales[:, None]
    if restored.tobytes() != y.tobytes():
        raise RuntimeError('FP32 reconstruction mismatch')
    if respond is not None:
        respond(restored.tobytes())
    return dict(shape=[m, n, k], outputs=m*n, cycles=cycles, tiles=len(hashes),
                weight_sha256=digest(w.tobytes()), input_sha256=digest(x.tobytes()),
                scales_sha256=digest(scales.tobytes()), tile_sha256=hashes,
                reference_sha256=digest(y.tobytes()), rtl_sha256=digest(restored.tobytes()))


def checkpoints(directory):
    tensors = []
    for i in range(len(list(directory.glob('tensor-*')))):
        with (directory/f'tensor-{i}').open('rb') as f:
            name, op = f.readline().decode().split()
            shape = list(struct.unpack('<4q', f.read(32)))
            data = f.read()
        if len(data) != 4*np.prod(shape):
            raise ValueError(f'bad graph tensor size: {name}')
        tensors.append((name, op, shape, data))
    return tensors


def compare_tensors(reference, actual):
    if len(reference) != len(actual):
        raise ValueError('graph checkpoint count changed')
    results = []
    for i, (a, b) in enumerate(zip(reference, actual)):
        if a[:3] != b[:3]:
            raise ValueError(f'graph checkpoint {i}: {a[:3]} != {b[:3]}')
        name, op, shape, data = a
        if data != b[3]:
            x, y = (np.frombuffer(t[3], '<u4') for t in (a, b))
            j = np.flatnonzero(x != y)[0]
            raise ValueError(f'{name} {op} word {j}: HW={x[j]:08x} replay={y[j]:08x}')
        results.append(dict(name=name, op=op, shape=shape, elements=len(data)//4,
                            hardware_sha256=digest(data), replay_sha256=digest(b[3])))
    return results


def compare_graph(reference, actual, layer):
    results = compare_tensors(reference, actual)
    required = {'attn_norm', 'Qcur', 'Kcur', 'Vcur', 'kqv_out', 'attn_out',
                'ffn_inp', 'ffn_norm', 'ffn_gate', 'ffn_up', 'ffn_swiglu', 'ffn_out', 'l_out'}
    names = {r['name'] for r in results}
    if not all(f'{name}-{layer}' in names for name in required):
        raise ValueError('missing graph checkpoints')
    if (results[-1]['name'] != f'l_out-{layer}' or results[-1]['op'] != 'ADD' or
            sum(r['op'] == 'MUL_MAT' for r in results) != 7 or
            sum(r['op'] == 'RMS_NORM' for r in results) != 2 or
            sum(r['op'] == 'ROPE' for r in results) != 2):
        raise ValueError('missing normalization, rotary embedding or residual output')
    return results


def compare_prefill(reference, actual, tokens):
    if len(reference) != len(actual):
        raise ValueError('prefill checkpoint count changed')
    graph = []
    start = 0
    for layer in range(LAYERS):
        end = start
        while end < len(reference) and reference[end][0].endswith(f'-{layer}'):
            end += 1
        block = compare_graph(reference[start:end], actual[start:end], layer)
        rows = 1 if layer == LAYERS-1 else tokens['prompt_tokens']
        if len(block) != 20 or block[-1]['shape'] != [576, rows, 1, 1]:
            raise ValueError(f'incomplete block {layer}')
        graph.extend(block)
        start = end
    head = compare_tensors(reference[start:], actual[start:])
    if [(r['name'], r['op'], r['shape']) for r in head] != [
            ('result_norm', 'MUL', [576, 1, 1, 1]),
            ('result_output', 'MUL_MAT', [VOCAB, 1, 1, 1])]:
        raise ValueError('missing final normalization or logits')
    logits = np.frombuffer(actual[-1][3], '<f4')
    if not np.isfinite(logits).all() or int(logits.argmax()) != tokens['sampled_token']:
        raise ValueError('greedy token differs from logit argmax')
    return graph + head


def compare_steps(reference, actual, tokens):
    ids = tokens['sampled_tokens']
    if len(reference) != len(actual) or len(reference) != len(ids)*CHECKPOINTS:
        raise ValueError('unexpected number of inference checkpoints')
    graph = []
    for step, token in enumerate(ids):
        rows = tokens['prompt_tokens'] if step == 0 else 1
        span = slice(step*CHECKPOINTS, (step+1)*CHECKPOINTS)
        try:
            current = compare_prefill(reference[span], actual[span],
                                      dict(prompt_tokens=rows, sampled_token=token))
            attention = [t for t in current if t['name'].startswith('kqv_out-')]
            if len(attention) != LAYERS or any(t['shape'] != [576, rows, 1, 1] for t in attention):
                raise ValueError('incomplete attention outputs')
        except ValueError as exc:
            raise ValueError(f'step {step}: {exc}') from exc
        graph.extend(current)
    return graph


def connected(args, binary, matrices, ops, reference, report, run):
    """Serve only selected projections; llama.cpp evaluates the intervening graph."""
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        env = environment(directory, matrices, args.layer)
        host, child = socket.socketpair()
        with host, child, tempfile.TemporaryFile() as log, (Path.home()/'ane.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            host.settimeout(120)
            env['FREEANE_REPLAY_FD'] = str(child.fileno())
            proc = subprocess.Popen([binary, '-m', args.model, '-n', str(args.tokens), PROMPT], env=env,
                                    pass_fds=[child.fileno()], stdout=subprocess.DEVNULL, stderr=log)
            child.close()
            try:
                with host.makefile('rb') as requests:
                    for (step, name), (expected_x, y) in ops.items():
                        header = requests.read(16)
                        if len(header) != 16:
                            raise RuntimeError(f'connected run ended before {name}')
                        index, m, n, k = struct.unpack('<4i', header)
                        if (index != list(matrices).index(name) or (m, k) != expected_x.shape
                                or (m, n) != y.shape):
                            raise ValueError(f'unexpected live call for {name}: {index,m,n,k}')
                        data = requests.read(4*m*k)
                        if data != expected_x.tobytes():
                            raise ValueError(f'step {step} {name}: live projection input differs from M1')
                        run(step, name, np.frombuffer(data, '<f4').reshape(m, k), y, host.sendall)
                    if requests.read(1):
                        raise RuntimeError('unexpected additional projection')
                if proc.wait(timeout=120):
                    raise RuntimeError('connected llama.cpp run failed')
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            log.seek(0)
            tokens = token_info(log.read(), allow_zero=args.layer == 'all', steps=args.tokens)
        submissions = tokens.pop('model_submissions')
        cumulative = tokens.pop('cumulative_submissions')
        saved = sum((x.shape[0]+31)//32 for x, _ in ops.values())
        if submissions != report['model_submissions'] - saved or any(report[k] != v for k, v in tokens.items()):
            raise RuntimeError('unexpected hardware submission count or token change')
        actual = checkpoints(directory)
        if args.layer == 'all':
            if submissions != 0:
                raise RuntimeError('full replay used hardware')
            graph = compare_steps(reference, actual, tokens)
        else:
            graph = compare_graph(reference, actual, args.layer)
            rows = 1 if args.layer == LAYERS-1 else report['prompt_tokens']
            if graph[-1]['shape'] != [576, rows, 1, 1]:
                raise ValueError(f"unexpected layer output shape: {graph[-1]['shape']}")
        report['connected'] = dict(checkpoints=graph, hardware_submissions=submissions,
                                   cumulative_submissions=cumulative, sampled_tokens=tokens['sampled_tokens'],
                                   sampled_token=tokens['sampled_token'],
                                   sampled_token_sha256=tokens['sampled_token_sha256'],
                                   graph_observer_sha256=file_hash(GRAPH))
        print('Connected:', len(graph), 'exact checkpoints;', graph[-1]['name'],
              graph[-1]['elements'], 'exact;', submissions, 'remaining HW submissions')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--llama', type=Path, default=Path('../llama.cpp'))
    parser.add_argument('--freeane', type=Path, default=Path('../freeane'))
    parser.add_argument('--model', type=Path,
                        default=Path.home()/'.cache/freeane/models/SmolLM2-135M-Instruct-F16.gguf')
    parser.add_argument('--layer', default='0', help='block index or all for complete prefill')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--tokens', type=int, default=1, help='greedy samples including prefill')
    parser.add_argument('--connected', action='store_true', help='serve live GGML calls from RTL')
    parser.add_argument('--report', type=Path, default=ROOT/'build/layer-report.json')
    parser.add_argument('--reference', type=Path, help='verify against a prior hash-only capture')
    parser.add_argument('--check-report', type=Path, help='verify a saved JSON report without hardware')
    parser.add_argument('--image', type=Path, help='explicitly retain private tile image')
    args = parser.parse_args()
    if args.check_report:
        if not args.reference:
            parser.error('--check-report requires --reference')
        saved = json.loads(args.check_report.read_text())
        verify_reference(saved, json.loads(args.reference.read_text()))
        print('Verified report:', len(saved['projections']), 'projections,',
              saved['outputs'], 'outputs, token hash', saved['sampled_token_sha256'])
        return
    if args.layer == 'all':
        args.connected = True
    elif args.layer.isdecimal() and int(args.layer) < LAYERS:
        args.layer = int(args.layer)
    else:
        parser.error('expected a layer from 0 to 29 or all')
    if not 1 <= args.workers <= 8:
        parser.error('expected 1 to 8 Verilator workers')
    if not 1 <= args.tokens <= 8 or (args.tokens > 1 and args.layer != 'all'):
        parser.error('expected 1 to 8 tokens; decode requires --layer all')
    if b'apple,t8103' not in Path('/proc/device-tree/compatible').read_bytes().split(b'\0'):
        raise RuntimeError('base M1 required')
    binary = args.llama/'build-ane/bin/llama-simple'
    matrices = weights(args.model, args.layer)
    report = dict(model=args.model.name, model_sha256=file_hash(args.model), layer=args.layer,
                  hardware='apple,t8103', revision=revision(ROOT), llama_revision=revision(args.llama),
                  runtime_revision=revision(args.freeane), backend_sha256=file_hash(binary.parent/'libggml-freeane.so'),
                  runtime_scaling_sha256=file_hash(args.freeane/'src/scaling.h'),
                  observer_sha256=file_hash(OBSERVER), simulator_sha256=file_hash(SIM),
                  rtl_sha256=replay_rtl_hash(), projections={})
    with tempfile.TemporaryDirectory() as tmp:
        ops, tokens = capture(Path(tmp), binary, args.model, matrices,
                              args.layer if args.connected else None, args.tokens)
        if args.connected:
            reference = checkpoints(Path(tmp))
    report.update(tokens)
    if args.layer == 'all':
        if tokens['model_submissions'] != PROJECTIONS*args.tokens or tokens['prompt_tokens'] != 32:
            raise ValueError('expected 32-token prefill with 210 M1 submissions per sample')
        compare_steps(reference, reference, tokens)
        print('M1:', len(reference), 'checkpoints, greedy tokens', tokens['sampled_tokens'], flush=True)
    scaler = c.CDLL(str(OBSERVER)).trace_scale
    scaler.argtypes = [c.c_int]*3 + [c.c_void_p]*4
    stream_hash = hashlib.sha256()
    image = None
    if args.image:
        image = os.fdopen(os.open(args.image, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), 'wb')
    try:
        with ExitStack() as stack:
            workers = [stack.enter_context(subprocess.Popen([SIM], stdin=subprocess.PIPE,
                                                            stdout=subprocess.PIPE))
                       for _ in range(args.workers)]
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=args.workers))
            def run(step, name, x, y, respond=None):
                r = replay(workers, pool, scaler, matrices[name], x, y, stream_hash, image, respond)
                key = name if args.tokens == 1 else f'{step}:{name}'
                report['projections'][key] = r
                if args.tokens == 1:
                    print(name, r['shape'], r['tiles'], 'tiles', r['outputs'], 'exact', flush=True)
                elif len(report['projections']) % PROJECTIONS == 0:
                    print(f'step {step}: {PROJECTIONS} projections exact', flush=True)
            if args.connected:
                connected(args, binary, matrices, ops, reference, report, run)
            else:
                for (step, name), (x, y) in ops.items():
                    run(step, name, x, y)
        if any(proc.returncode for proc in workers):
            raise RuntimeError('Verilator process failed')
    finally:
        if image:
            image.close()
    report['vector_sha256'] = stream_hash.hexdigest()
    for key in ('tiles', 'outputs', 'cycles'):
        report[key] = sum(r[key] for r in report['projections'].values())
    if args.reference:
        try:
            verify_reference(report, json.loads(args.reference.read_text()))
        except ValueError as exc:
            report['reference_error'] = str(exc)
            args.report.write_text(json.dumps(report, indent=2)+'\n')
            raise
        report['verified_reference_sha256'] = file_hash(args.reference)
        print('Reference verified:', report['verified_reference_sha256'])
    args.report.write_text(json.dumps(report, indent=2)+'\n')
    print('Verified', report['outputs'], 'outputs,', report['tiles'], 'tiles', report['vector_sha256'])


if __name__ == '__main__':
    main()
