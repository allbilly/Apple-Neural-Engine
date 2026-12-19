"""PR3905 tiny, base and small zero-mel diagnostics. Preserve the pinned replay request."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

from silicon.gpt2_scratch import require
from silicon.sum32 import MODULE, REV
from silicon.activation_probe import reference


OUTPUT = '2fcb97e0034e5bf845c3797802fa154eb4463a148ac07b173ea26eaaa942b3eb'
SCRATCH = 8093696
STABLE = 4006272
SCRATCH_HASH = {
    85: '753e18cb7ccb7896c36ca2ac6de80275609b1e6ff2b17340c46d58be0c83ffd1',
    170: 'aea79d9e054c7de5007888ff241784aa5110f943507234d8fbee7afd35e91d12',
}
PAYLOADS = '1cbcd86b0293bd63290887cb8cdec3e9116252d89b363df9c0e223e013669df8'
AFFINE = 'e6693776d4b269d010bc227d6d8bdebf5281955999a82db5592eec79eef25fee'
BASE_OUTPUT = 'd4e427c9dee2219036c78a38ab161d0d922e9343dc0aa6867456571bdd0f2a80'
SMALL_OUTPUT = '05af62d504bbb1c7ccb84ca14213dcc77f6145795ff1cf64aacba1583b97b013'
PROFILES = {
    'small': dict(width=768, size=13828096, stable=6912000, output=SMALL_OUTPUT,
                  affine='21f45238aaf3fde0fe0eee5f9d6ead84bb40b0781e9346b49885e417a1420faf',
                  payloads='e70c6b5add03b6586157eaf9d0f932c01383e584676e963f6466bb6278262232',
                  hashes={85: 'ad313a097de73a18275f8b21808e928ac1af03e33c10c4d203e95a1961183cb2',
                          170: 'ad5edb37bd55cb1768b00fc662a93db855dc7b23ceacdb5937a129286255e9f7'}),
    'tiny': dict(width=384, size=SCRATCH, stable=STABLE, hashes=SCRATCH_HASH,
                 output=OUTPUT, affine=AFFINE, payloads=PAYLOADS, exp_end=3910272),
    'base': dict(width=512, size=9617408, stable=4784256, exp_end=4784256,
                 output=BASE_OUTPUT,
                 affine='dab224ef187b73f5b4b8c91a4edc7edacb9585aff2d5b709707aa09d4ae1bd95',
                 payloads='e639fffa9f9316fd0392a5183e8f9c7621ac768c82fe4960b07569dd49ea834f',
                 hashes={85: '15557844eb29eb80b5d7870a2f7cfb292248e4b0b88f77d1b5290e5cf62ea67e',
                         170: 'c837bc9da063fcc9050d0bd87ccebbf7ed44513754aec60f9718dcffec6b797f'}),
}


def digest(raw):
    return sha256(raw).hexdigest()


def profile(data):
    signature = digest(str(data['payloads']).encode())
    for config in PROFILES.values():
        if signature == config['payloads']:
            return config
    raise ValueError('unknown payloads')


def lookup_evidence(data, folder):
    """Check archived command and coefficient bytes, without opening a device."""
    from gpt2.hwx import parse_tasks
    p = profile(data)
    specs = json.loads(str(data['payloads']))
    small = p['width'] == 768
    bank = 'coefficients-8' if small else 'coefficients-1'
    commands, coeff = [(folder/f'{name}.bin').read_bytes() for name in ('commands', bank)]
    for name, raw in [('commands', commands), (bank, coeff)]:
        require(digest(raw) == specs[name]['sha256'], name)
    tiny = p['width'] == 384
    tasks = parse_tasks(commands, 504, 10015 if small else 1779 if tiny else 3434)
    indices = ({'gelu': [1752, 1753], 'exp': [931, 1660]} if tiny else
               {'gelu': [3405, 3406, 3407], 'exp': [3313]})
    if small:
        indices = {'gelu': list(range(9980, 9986))}
        add = tasks[9991]['registers']
        require([add[k] for k in (0x13808, 0x1381c, 0x13814, 0x13828, 0x8800)] ==
                [0x8ca000, 0xafc800, 0x232800, 0x232800, 0x80000] and
                tasks[10010]['registers'][0x17804] == 0x232800 and
                tasks[10011]['registers'][0x13808] == 0x22800, 'small residual chain')
        for i, cfg, pitch in [(9992, 0x44403c1, 6144), (10012, 0x48403c1, 24000)]:
            regs = tasks[i]['registers']
            require([regs[k] for k in (0x17800, 0x17804, 0x17808, 0x17810)] ==
                    [cfg, 0, pitch, 2304000], 'block zero reuse')
        for i in range(9993, 10001):
            regs = tasks[i]['registers']
            require([regs[k] for k in (0, 0x13808, 0x1380c, 0x880c)] ==
                    [0x10300, (10000-i)*96*3072, 6144, 0x3aaaaaab], 'residual reader')
        for i, src, dst in [(10013, 1152000, 768), (10014, 0, 0)]:
            regs = tasks[i]['registers']
            require([regs[k] for k in (0x13808, 0x1380c, 0x17804, 0x1780c)] ==
                    [src, 24000, dst, 1536], 'final output split')
    prefixes = {'gelu': '34540958c4c1928918d1f50b00a88a56a3b8291f13d0b010fe4646d1d7f89838',
                'exp': 'b7b6085a1edc7def0f0bb2fc1fe345f1ba9d9a1a47e55b4516273149323b54d2'}
    for op, ids in indices.items():
        for i in ids:
            regs = tasks[i]['registers']
            offset = regs[0x1f848]
            if small:
                cfg = {9980: 0x7bb81, 9985: 0x13901}.get(i, 0x3bb81)
                source = [cfg, 0x8880, 0xafc800, 0x232800, 0x05823023, 0x28]
            else:
                source = [0x8880, 0x8880, 0, 0, 0x05823000, 0x21]
            require([regs[k] for k in (0x13800, 0x13804, 0x13808, 0x13814)] +
                    list(tasks[i]['header'][8:10]) == source,
                    'unexpected lookup source')
            require(regs[0xc804] == (0x121c10 if op == 'gelu' else 0x121c0c)
                    and regs[0x1f888] >= 128 and regs[0x17800] & 1
                    and digest(coeff[offset:offset+128]) == prefixes[op], 'unexpected lookup')
    return indices


def conditional_pairs(region, op):
    """Return unique inverse candidates, never an independently measured input."""
    outputs, counts = np.unique(region, return_counts=True)
    tables = reference(op)
    valid = np.ones(len(outputs), dtype=bool)
    candidate = None
    for table in tables.values():
        valid &= np.bincount(table, minlength=65536)[outputs] == 1
        inverse = np.zeros(65536, '<u2')
        inverse[table] = np.arange(65536, dtype='<u2')
        if candidate is not None:
            valid &= inverse[outputs] == candidate
        candidate = inverse[outputs]
    return np.column_stack((candidate[valid], outputs[valid], counts[valid]))


def compact(data, constants):
    """Store identical regions once; pin both original scratch and output digests."""
    require(digest(constants) == json.loads(str(data['payloads']))['constants']['sha256'],
            'constants')
    p = profile(data)
    for fill, expected in p['hashes'].items():
        require(digest(data[f'scratch_{fill}'].tobytes()) == expected and
                digest(data[f'output_{fill}'].tobytes()) == p['output'], 'raw capture')
    return dict(module=data['module'], revision=data['revision'], payloads=data['payloads'],
                scratch=data['scratch_85'][:p['stable']], output=data['output_85'],
                affine=np.frombuffer(constants[-4*p['width']:], '<u2'))


def residual_collisions(total, normalized):
    """A shared row function must give identical outputs for identical inputs.

    Sort exact sums first so every monotone rounding model has contiguous
    groups. Count adjacent distinct sums merged by each model, not all pairs.
    """
    order = np.argsort(total, axis=1)
    x = np.take_along_axis(total, order, axis=1)
    y = np.take_along_axis(normalized, order, axis=1)
    distinct = np.diff(x) != 0
    changed = np.diff(y) != 0
    report = dict(inversions=int((np.diff(y) < 0).sum()),
                  repeated_sum_conflicts=int((~distinct & changed).sum()))
    # The binary64 sums of two FP16 operands are exact. A single binary64
    # step selects a tie direction without crossing any other FP16 midpoint.
    for name, direction in [('away', 2*x), ('even', x), ('toward_zero', 0),
                            ('positive', np.inf), ('negative', -np.inf)]:
        rounded = np.nextafter(x, direction).astype('<f2')
        merged = distinct & (rounded[:, 1:] == rounded[:, :-1])
        conflict = merged & changed
        report[name] = dict(merged=int(merged.sum()), conflicts=int(conflict.sum()),
                            conflicting_rows=int(conflict.any(axis=1).sum()))
    return report


def verify(data):
    require(str(data['module']) == MODULE and str(data['revision']) == REV, 'provenance')
    p = profile(data)
    width = p['width']
    scratch, output, affine = (data[k] for k in ('scratch', 'output', 'affine'))
    for array, size in ((scratch, p['stable']), (output, 1500*width), (affine, 2*width)):
        require(array.dtype == '<u2' and array.shape == (size,), 'layout')
    require(digest(output.tobytes()) == p['output'] and digest(affine.tobytes()) == p['affine'],
            'fixture or affine constants')
    for fill, expected in p['hashes'].items():
        raw = scratch.tobytes()+bytes([fill])*(p['size']-scratch.nbytes)
        require(digest(raw) == expected, 'scratch reconstruction')

    n = width*1500
    small = width == 768
    report = analyze(scratch[n:] if small else scratch, output, affine, width, p['stable'], p['size'])
    mag = output & 0x7fff
    report['nonzero_subnormals'] = int(np.count_nonzero((mag > 0) & (mag < 1024)))
    if small:
        # The last writer of block zero is 10012, not 9992. Compare bits
        # before widening so even a signed-zero disagreement is visible.
        final = scratch[:n].reshape(width//8, 1500, 8).transpose(1, 0, 2)
        report['block_zero_mismatches'] = int(np.count_nonzero(final.ravel() != output))
        # Task 9991 reads the last two blocks. Compare their rounded sum
        # with the population normalization implied by task 10010.
        def block(i):
            v = scratch[i*n:(i+1)*n].view('<f2').reshape(width//8, 1500, 8)
            return v.transpose(1, 0, 2).reshape(1500, width).astype('d')

        left, right, measured = block(4), block(5), block(1)
        def error(x):
            norm = (x-x.mean(1, keepdims=True))/x.std(1, keepdims=True)
            return float(np.sqrt(np.mean((norm-measured)**2)))

        total = left+right
        report['residual_collisions'] = residual_collisions(total, measured)
        rounded = np.nextafter(total, 2*total).astype('<f2').astype('d')
        report['normalization_rmse'] = dict(rounded_sum=error(rounded), exact_sum=error(total),
                                            left=error(left), right=error(right))
        regions = [('gelu', 2*n, 4*n)]
        report['unclassified_words'] = 0
    else:
        regions = [('gelu', 2*n, 6*n), ('exp', 6*n, p['exp_end'])]
        report['unclassified_words'] = n + p['stable'] - p['exp_end']
    for op, start, end in regions:
        region = scratch[start:end]
        table = reference(op)['standalone']
        report[op] = dict(start_word=start, words=region.size, distinct=int(np.unique(region).size),
                          outside_m2_range=int(np.count_nonzero(~np.isin(region, table))))
    return report


def analyze(scratch, output, affine, width, stable, size):
    x = scratch[:1500*width].view('<f2').reshape(width//8, 1500, 8).transpose(1, 0, 2)
    x = x.reshape(1500, width).astype('d')
    offset, gain = affine.view('<f2').reshape(2, width).astype('d')

    def half(v):
        # Exact binary64 operands; move exact half-way cases outward before casting.
        return np.nextafter(v, 2*v).astype('<f2')

    product = half(x+offset).astype('d')*gain
    direct = half(product).view('<u2').ravel()
    step = np.exp2(np.frexp(product)[1]-11)
    rounded = np.copysign(np.floor(abs(product)/step+0.5)*step, product)
    predicted = half(rounded).view('<u2').ravel()
    return dict(stable_words=stable, untouched_words=size//2-stable,
                max_abs_mean=float(abs(x.mean(1)).max()),
                max_std_error=float(abs(x.std(1)-1).max()),
                direct_mismatches=np.flatnonzero(direct != output).tolist(),
                extended_indices=np.flatnonzero(predicted != output).tolist(),
                extended_mismatches=int(np.count_nonzero(predicted != output)),
                output_words=output.size)


def capture(root, path, model='tiny'):
    tasks, size, expected = {'tiny': (1779, SCRATCH, OUTPUT), 'base': (3434, 9617408, BASE_OUTPUT),
                             'small': (10015, 13828096, SMALL_OUTPUT)}[model]
    git = ['git', '-C', root]
    require(subprocess.check_output(git+['rev-parse', 'HEAD']).decode().strip() == REV and
            not subprocess.check_output(git+['status', '--porcelain', '--', 'gpt2', 'whisper', 'qwen35']),
            'expected clean pinned replay')
    note = Path('/sys/module/ane/notes/.note.gnu.build-id')
    require(platform.release() == '7.1.13+' and note.read_bytes()[16:].hex() == MODULE,
            'unexpected driver')
    sys.path.insert(0, str(root))
    from whisper.pr_encoder_replay import Encoder, port_view
    from whisper.validation import hardware_locks

    w = root/'whisper'
    checkpoint = w/f'models/ggml-{model}.bin'
    fixture = json.loads((w/'results/pr3905-m1-20261008/replay-fixtures.json').read_text())['models'][model]
    zero, = [c['arrays'] for c in fixture['cases'] if c['name'] == 'zero-mel']
    mel = np.zeros((80, 3000), '<f2')
    require(digest(mel.tobytes()) == zero['mel']['sha256'] and
            zero['output']['sha256'] == expected, 'zero fixture')
    with hardware_locks(), closing(Encoder(checkpoint, w/f'kernels/pr3905/{model}')) as enc:
        p, b = enc.plan, enc.buffers
        require(p['target'] == 'apple,t8103' and p['hwx_sha256'] == fixture['hwx_sha256']
                and p['source_mil_sha256'] == fixture['mil_sha256']
                and p['payloads']['positions']['sha256'] == zero['positions']['sha256']
                and p['td_count'] == tasks and p['td_size'] == 504
                and p['ports']['output']['replay_bank'] == 6
                and [i for i in p['buffers'] if i['role'] == 'scratch'] ==
                [dict(bank=3, size=size, role='scratch')], 'encoder layout')
        checkpoint_hash = digest(checkpoint.read_bytes())
        for suffix in (('', '-rerun', '-profiled') if model == 'tiny' else ('',)):
            r = json.loads((w/f'results/pr3905-asahi-{model}{suffix}-20261008.json').read_text())
            check = r['zero_mel_check']
            sampled = bool(suffix) or model != 'tiny'
            hashes = ([s['output_sha256'] for s in check['samples']] if sampled
                      else check['output_sha256'])
            require(r['status'] == 'PASS_ZERO_MEL_DIAGNOSTIC_TIMING' and
                    r['payload_sha256'] == p['payloads'] and r['checkpoint_sha256'] == checkpoint_hash
                    and r['hwx_sha256'] == p['hwx_sha256'] and r['task_count'] == p['td_count']
                    and check['expected_output_sha256'] == expected
                    and hashes == [expected]*(23 if sampled else 2), 'Asahi receipt')
        request = bytes(enc.request)

        def unchanged():
            require(bytes(enc.request) == request, 'request changed')
            buffers = [('commands', b[0], 0), ('constants', b[2], 0),
                       ('bootstrap', enc.bootstrap, 0),
                       ('coefficients-1', b[0], p['command_bytes'])]
            if model == 'small':
                buffers.append(('coefficients-8', b[8], 0))
            pos = p['ports']['positions']
            require(digest(port_view(b[pos['replay_bank']].map, pos).tobytes()) ==
                    zero['positions']['sha256'], 'positions')
            for name, buf, start in buffers:
                spec = p['payloads'][name]
                require(digest(buf.map[start:start+spec['bytes']]) == spec['sha256'], name)

        unchanged()
        require(digest(enc(mel).tobytes()) == expected and enc.submissions == 1, 'baseline')
        unchanged()
        data = dict(module=MODULE, revision=REV, payloads=json.dumps(p['payloads'], sort_keys=True))
        for fill in (85, 170):
            for bank in (3, 6):
                b[bank].write(bytes([fill])*b[bank].size)
            require(enc.ioctl(enc.fd, enc.submit_opcode, enc.request) == 0, 'submit')
            unchanged()
            output = port_view(b[6].map, p['ports']['output']).tobytes()
            require(digest(output) == expected, 'output mismatch')
            data[f'output_{fill}'] = np.frombuffer(output, '<u2')
            data[f'scratch_{fill}'] = np.frombuffer(b[3].map[:size], '<u2')
        with path.open('xb') as f:
            np.savez_compressed(f, **data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--model', choices=('tiny', 'base', 'small'), default='tiny')
    parser.add_argument('--compact', type=Path, help='save verified raw archive in compact form')
    parser.add_argument('--constants', type=Path, help='original constants.bin for compaction')
    parser.add_argument('--payloads', type=Path, help='check lookup prefixes with pinned gpt2.hwx')
    parser.add_argument('--inverse', type=Path, help='export conditional M2 inverse candidates only')
    args = parser.parse_args()
    if args.capture:
        require(not args.path.exists(), 'existing archive')
        capture(args.capture.resolve(), args.path, args.model)
    with np.load(args.path) as z:
        if 'scratch' in z:
            result = verify(z)
            if args.payloads:
                result['lookup_tasks'] = lookup_evidence(z, args.payloads)
            if args.inverse:
                require(args.payloads, 'verify descriptors with --payloads before inverse analysis')
                tables = {}
                for op in ('gelu', 'exp'):
                    if op not in result:
                        continue
                    item = result[op]
                    start = item['start_word']
                    pairs = conditional_pairs(z['scratch'][start:start+item['words']], op)
                    item.update(conditional_pairs=len(pairs), occurrences=int(pairs[:, 2].sum()))
                    tables[op] = pairs
                with args.inverse.open('xb') as f:
                    np.savez_compressed(f, source='M2 inverse hypothesis', measured_inputs=False,
                                        **tables)
            print(json.dumps(result))
        elif args.compact:
            if not args.constants:
                parser.error('--compact requires --constants')
            data = compact(z, args.constants.read_bytes())
            print(json.dumps(verify(data)))
            with args.compact.open('xb') as f:
                np.savez_compressed(f, **data)
        else:
            a, b = (z[f'scratch_{fill}'] for fill in (85, 170))
            print('stable', (a == b).sum(), 'untouched', ((a == 0x5555) & (b == 0xaaaa)).sum())
