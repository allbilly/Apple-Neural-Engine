"""Check width-64 H13 reduction containers or standalone unary ANEC packages offline."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from silicon.audit_h13 import decode, require, sweep


def check_task(original, emitted):
    # H13ANEC.cpp binds the output first. HWXObjectWriter places the input first.
    expected = bytearray(original)
    require(len(original) == 504 and struct.unpack_from('<I', original)[0] == 0x02000000
            and struct.unpack_from('<I', original, 32)[0] in (0x25024, 0x1025024), 'unexpected template')
    struct.pack_into('<I', expected, 0, 0x02400000)
    expected[32:35] = b'\x25\x40\x02'
    require(emitted == expected, 'unexpected Linux task rewrite')
    # Asahi bootstrap for the input-first layout: change only NID.
    bootstrap = bytearray(original)
    bootstrap[2] = 0x40
    return bytes(bootstrap)


def check_image(d, image, parity, hwx):
    sections, program, tensors = parity.unpack_commands(image)
    require(len(image) == d['hwx_bytes'] and program == d['program_descriptor']
            and tensors == d['tensor_descriptors'], 'HWX descriptor mismatch')
    thread = hwx.parse_container(image)['thread']
    text, const = [sections['__TEXT', name] for name in ('__text', '__const')]
    start = text['offset']
    require((start, text['size'], const['offset'], const['size']) == (16384, 504, 16896, 16384)
            and thread['entry'] == text['address'] == thread['bars'][0]
            and thread['bars'][1] == const['address']
            and thread['bars'][4:6] == [0x30000000, 0x30004000]
            and (thread['td_size'], thread['td_count']) == (504, 1), 'binding or section mismatch')
    require(not any(image[start+504:const['offset']])
            and sha256(image[const['offset']:const['offset']+16384]).hexdigest()
            == d['constant_section']['sha256'], 'padding or constants')
    original, regs, banks = decode(d['task_descriptors'][0], 0, 1)
    emitted = image[start:start+504]
    boot = check_task(original, emitted)
    require(banks == [4, 5] and hwx.parse_tasks(boot, 504, 1)[0]['registers'] == regs,
            'bootstrap mismatch')
    spans = []
    for t, base in zip(tensors, (0x13808, 0x17804)):
        used = regs[base] + sum((n-1)*s for n, s in zip(t['shape'], t['strides'])) + 2
        padded = (used+63) & ~63
        require(regs[base] == 0 and padded == t['total_bytes'] <= 16384
                and all(regs[base+4*i] == padded for i in range(1, 5)), 'DMA surface bounds')
        spans.append(dict(logical_end=used, padded_end=padded))
    require(spans[0]['logical_end'] == 128 and spans[1]['logical_end'] == 2, 'geometry')
    restored = image[:start] + original + image[start+504:]
    digest = sha256(restored).hexdigest()
    return dict(case=d['case'], expected_sha256=d['hwx_sha256'],
                emitted_sha256=sha256(image).hexdigest(), restored_sha256=digest,
                emitted_match=sha256(image).hexdigest() == d['hwx_sha256'],
                restored_match=digest == d['hwx_sha256'], declared_spans=spans,
                bootstrap_sha256=sha256(boot).hexdigest(), task_sha256=sha256(original).hexdigest(),
                emitted_task_input_bar=5, emitted_task_output_bar=4,
                hwx_input_bar=4, hwx_output_bar=5, emitted_bindings_match=False,
                hardware_approved=False)


def mutations(payload, task_size=504, allocation=16384, output_allocation=None):
    # Change one field per test. Locate DMA words through the packet stream.
    for offset, value, reason in [(32, 0x25024, 'src_bdx'), (0, 0x02000000, 'bootstrap[2]')]:
        bad = bytearray(payload)
        if offset == 32:
            value |= payload[4096+35] << 24
        struct.pack_into('<I', bad, 4096+offset, value)
        yield bad, reason
    cursor = 4096+40
    while cursor < 4096+task_size:
        tag, = struct.unpack_from('<I', payload, cursor)
        base, count = tag & 0x3ffffff, (tag >> 26)+1
        cursor += 4
        for address in (0x13814, 0x17810):
            if base <= address < base+4*count:
                bad = bytearray(payload)
                limit = allocation if address == 0x13814 else (output_allocation or allocation)
                struct.pack_into('<I', bad, cursor+address-base, limit+1)
                yield bad, 'refusing the program'
        if task_size == 628 and base == 0x1f800:
            bad = bytearray(payload)
            struct.pack_into('<I', bad, cursor+18*4, len(payload)-4096-640)
            yield bad, 'offset + size'
        cursor += count*4


def check_anec(d, out, parity, checker, image):
    manifest = parity.compile_oracle(d, out, 'anec')
    parity.check_anec(d, out, manifest)
    prog = manifest['programs'][0]
    for key, bar, width, span in [('inputs', 5, 64, 128), ('outputs', 4, 1, 64)]:
        port, = prog[key]
        require(port['index'] == bar and port['logicalBytes'] == 2*width
                and port['nchw'] == [1, 1, 1, width, span, span]
                and port['allocationBytes'] == 16384 and port['dtype'] == 'float16',
                'ANEC manifest binding')
    path = out/prog['file']
    payload = path.read_bytes()
    require(payload[4096:] == image[16384:16384+16896], 'ANEC and HWX payloads differ')
    return run_checker(checker, path, payload, 504, 16384)


def run_checker(checker, path, payload, task_size, allocation, output_allocation=None):
    result = json.loads(subprocess.check_output([checker, path]))
    require(result['bootstrap_bytes'] == task_size and result['surface_allocation_bytes'] == allocation
            and result['output_allocation_bytes'] == (output_allocation or allocation),
            'loader bounds')
    rejected = 0
    for bad, reason in mutations(payload, task_size, allocation, output_allocation):
        altered = path.parent/'mutated.anec'
        altered.write_bytes(bad)
        run = subprocess.run([checker, altered, '--negative'], capture_output=True, text=True)
        early = reason == 'src_bdx' and 'surface channel 4 needs' in run.stderr
        require(run.returncode == 1 and (reason in run.stderr or early),
                f'{path.parent.name}: mutation {reason}: rc={run.returncode} {run.stderr}')
        rejected += 1
    require(rejected == (5 if task_size == 628 else 4), 'missing negative controls')
    return dict(result, rejected_mutations=rejected, anec_sha256=sha256(payload).hexdigest())


def direct_layout(desc, prog, payload):
    spans, sizes = [], []
    for key, bar, port in zip(('inputs', 'outputs'), (5, 4), desc['ports'], strict=True):
        entry, = prog[key]
        shape, strides = port['shape'], port['strides']
        layout = shape + strides[1:3]
        end = sum((n-1)*s for n, s in zip(shape, strides, strict=True))+2
        span = port['total_bytes']
        size = (span+16383) & ~16383
        require((end+63) & ~63 == span and entry['index'] == bar
                and entry['nchw'] == layout and entry['dtype'] == 'float16'
                and entry['logicalBytes'] == math.prod(shape)*2 and entry['allocationBytes'] == size
                and struct.unpack_from('<6Q', payload, 168+48*bar) == tuple(layout)
                and struct.unpack_from('<I', payload, 40+4*bar)[0] == size//16384,
                f'{desc["case"]}: {key} binding or bounds')
        spans.append(span)
        sizes.append(size)
    return spans, sizes


def direct_sweep(parity, checker, root):
    from silicon.direct_reduction import catalog, verify_corpus
    verify_corpus(parity.ORACLES)
    results = []
    for name, desc in catalog().items():
        d = json.loads((parity.ORACLES/(name+'.json')).read_bytes())
        out = root/name
        manifest = parity.compile_oracle(d, out, 'anec')
        parity.check_anec(d, out, manifest)
        prog, = manifest['programs']
        path = out/prog['file']
        payload = path.read_bytes()
        original, regs, _ = decode(d['task_descriptors'][0], 0, 1)
        task = payload[4096:4600]
        check_task(original, task)
        require(sha256(original).hexdigest() == desc['task_sha256']
                and regs[0x13808] == regs[0x17804] == 0
                and len(payload) == 20992 and not any(payload[4600:]), 'direct task bounds')
        spans, sizes = direct_layout(desc, prog, payload)
        result = run_checker(checker, path, payload, 504, *sizes)
        require(result['dma_bytes'] == spans, 'direct DMA spans')
        results.append(dict(case=name, task_sha256=desc['task_sha256'],
                            bootstrap_sha256=sha256(task).hexdigest(), anec=result,
                            hardware_approved=False))
    return results


def unary_sweep(parity, checker, root, export=None):
    from silicon.anec_activation import validate
    names = [f'unary_{op}_c{c}' for op in ('silu', 'tanh', 'gelu', 'exp', 'rsqrt')
             for c in (64, 512)] + ['unary_silu_1x1024x375', 'unary_silu_1x375x4096']
    files = [(parity.ORACLES/f'{name}.json').read_bytes() for name in sorted(names)]
    digest = sha256(b''.join(sha256(raw).digest() for raw in files)).hexdigest()
    require(digest == 'e067b8e7f2419ccf43b2425294bb2ce157720088451b66f537d88b0cced9502c',
            'unexpected unary corpus')
    results = []
    packages = {}
    for raw in files:
        d = json.loads(raw)
        out = root/d['case']
        manifest = parity.compile_oracle(d, out, 'anec')
        parity.check_anec(d, out, manifest)
        prog, = manifest['programs']
        path = out/prog['file']
        payload = path.read_bytes()
        validate(d['case'].removeprefix('unary_'), payload)
        packages[d['case']] = payload
        require(prog['constantOffset'] == 640 and len(payload) == 4096+640+prog['constantBytes'],
                'unary constant boundary')
        lut = payload[4096+640:]
        lut_hash = sha256(lut[:128]).hexdigest()
        require(lut_hash == d['constant_section']['prefix_128_sha256'] and not any(lut[128:]),
                'unary lookup table')
        shape = d['parameters']['shape']
        physical = [1]*(4-len(shape))+shape
        n, c, h, w = physical
        row = (w*2+63) & ~63
        span = n*c*h*row
        allocation = (span+16383) & ~16383
        for key, bar, tensor in zip(('inputs', 'outputs'), (5, 4), d['tensor_descriptors'], strict=True):
            port, = prog[key]
            require(tensor['shape'] == physical and tensor['strides'] == [c*h*row, h*row, row, 2]
                    and tensor['total_bytes'] == span and tensor['element_code'] == 5
                    and port['nchw'] == physical+[h*row, row] and port['index'] == bar
                    and port['dtype'] == 'float16' and port['logicalBytes'] == math.prod(shape)*2
                    and port['allocationBytes'] == allocation, 'unary surface layout')
        result = run_checker(checker, path, payload, 628, allocation)
        require(result['dma_bytes'] == [span, span], 'unary DMA spans')
        op = d['parameters']['operation']
        options = {'rsqrt': {'epsilon': 1e-6}, 'gelu': {'mode': 'EXACT'}}.get(op, {})
        results.append(dict(case=d['case'], operation=op, mil_options=options,
                            shape=shape, row_bytes=row, lut_sha256=lut_hash,
                            hardware_approved=False, anec=result))
    if export:
        export.mkdir(parents=True, exist_ok=False)
        for name, payload in packages.items():
            with (export/(name+'.anec')).open('xb') as dst:
                dst.write(payload)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('compiler', type=Path)
    parser.add_argument('--source', type=Path, default=Path.home()/'joshuaswarren_mil-hwx-compiler')
    parser.add_argument('--ane', type=Path, default=Path.home()/'ane')
    parser.add_argument('--require-identical', action='store_true')
    parser.add_argument('--check-anec', type=Path, help='host-only omarchy-ane checker')
    parser.add_argument('--unary', action='store_true', help='check standalone unary ANEC only')
    parser.add_argument('--direct', action='store_true', help='check all direct-stride ANEC reductions')
    parser.add_argument('--export-unary', type=Path, help='save checked packages in a new directory')
    parser.add_argument('--export-reductions', type=Path, help='save checked width-64 ANEC packages')
    args = parser.parse_args()
    if args.direct and (not args.check_anec or args.require_identical or args.unary or args.export_reductions):
        parser.error('--direct requires standalone ANEC validation only')
    if args.unary and (not args.check_anec or args.require_identical):
        parser.error('--unary requires --check-anec and does not check HWX identity')
    if args.export_unary and not args.unary:
        parser.error('--export-unary requires --unary')
    if args.export_reductions and (args.unary or not args.check_anec or args.require_identical):
        parser.error('--export-reductions requires standalone ANEC validation only')
    if not __debug__:
        parser.error('compiler parity checks require Python assertions')
    sys.path[:0] = [str(args.source/'tests'), str(args.ane/'gpt2')]
    import test_h13_parity as parity
    import hwx
    parity.COMPILER = args.compiler.resolve()
    if args.direct:
        with tempfile.TemporaryDirectory() as tmp:
            results = direct_sweep(parity, args.check_anec.resolve(), Path(tmp))
        print(json.dumps(dict(compiler_sha256=sha256(args.compiler.read_bytes()).hexdigest(),
                              probes=results, hardware_submissions=0), indent=2))
        return
    if args.unary:
        with tempfile.TemporaryDirectory() as tmp:
            results = unary_sweep(parity, args.check_anec.resolve(), Path(tmp), args.export_unary)
        print(json.dumps(dict(compiler_sha256=sha256(args.compiler.read_bytes()).hexdigest(),
                              probes=results), indent=2))
        return
    sweep(parity.ORACLES)
    results = []
    packages = {}
    with tempfile.TemporaryDirectory() as tmp:
        for op in ('sum', 'mean', 'max'):
            d = json.loads((parity.ORACLES/f'reduce_probe_{op}_ax3_1x1x1x64.json').read_text())
            out = Path(tmp)/op
            manifest = parity.compile_oracle(d, out, 'hwx')
            parity.check_hwx(d, out, manifest)
            image = (out/manifest['programs'][0]['file']).read_bytes()
            row = check_image(d, image, parity, hwx)
            if args.check_anec:
                anec_dir = Path(tmp)/(op+'-anec')
                row['anec'] = check_anec(d, anec_dir, parity,
                                         args.check_anec.resolve(), image)
                if args.export_reductions:
                    from silicon.anec_reduction import validate
                    packages[op] = (anec_dir/'program-0.anec').read_bytes()
                    validate(op, packages[op])
            results.append(row)
    if args.export_reductions:
        args.export_reductions.mkdir(parents=True, exist_ok=False)
        for op, payload in packages.items():
            with (args.export_reductions/f'{op}.anec').open('xb') as dst:
                dst.write(payload)
    print(json.dumps(dict(compiler_sha256=sha256(args.compiler.read_bytes()).hexdigest(),
                          probes=results), indent=2))
    if args.require_identical and not all(r['restored_match'] for r in results):
        raise SystemExit('HWX identity not established; no submission')


if __name__ == '__main__':
    main()
