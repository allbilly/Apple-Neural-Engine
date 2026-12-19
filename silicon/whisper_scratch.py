"""PR3905 tiny zero-mel diagnostic only. Preserve the pinned replay request."""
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


OUTPUT = '2fcb97e0034e5bf845c3797802fa154eb4463a148ac07b173ea26eaaa942b3eb'
SCRATCH = 8093696
STABLE = 4006272
SCRATCH_HASH = {
    85: '753e18cb7ccb7896c36ca2ac6de80275609b1e6ff2b17340c46d58be0c83ffd1',
    170: 'aea79d9e054c7de5007888ff241784aa5110f943507234d8fbee7afd35e91d12',
}
PAYLOADS = '1cbcd86b0293bd63290887cb8cdec3e9116252d89b363df9c0e223e013669df8'
AFFINE = 'e6693776d4b269d010bc227d6d8bdebf5281955999a82db5592eec79eef25fee'


def digest(raw):
    return sha256(raw).hexdigest()


def compact(data, constants):
    """Store identical regions once; pin both original scratch and output digests."""
    require(digest(constants) == json.loads(str(data['payloads']))['constants']['sha256'],
            'constants')
    for fill in SCRATCH_HASH:
        require(digest(data[f'scratch_{fill}'].tobytes()) == SCRATCH_HASH[fill] and
                digest(data[f'output_{fill}'].tobytes()) == OUTPUT, 'raw capture')
    return dict(module=data['module'], revision=data['revision'], payloads=data['payloads'],
                scratch=data['scratch_85'][:STABLE], output=data['output_85'],
                affine=np.frombuffer(constants[0x6000:], '<u2'))


def verify(data):
    require(str(data['module']) == MODULE and str(data['revision']) == REV and
            digest(str(data['payloads']).encode()) == PAYLOADS, 'provenance')
    scratch, output, affine = (data[k] for k in ('scratch', 'output', 'affine'))
    for array, size in ((scratch, STABLE), (output, 576000), (affine, 768)):
        require(array.dtype == '<u2' and array.shape == (size,), 'layout')
    require(digest(output.tobytes()) == OUTPUT and digest(affine.tobytes()) == AFFINE,
            'fixture or affine constants')
    for fill, expected in SCRATCH_HASH.items():
        raw = scratch.tobytes()+bytes([fill])*(SCRATCH-scratch.nbytes)
        require(digest(raw) == expected, 'scratch reconstruction')

    x = scratch[:576000].view('<f2').reshape(48, 1500, 8).transpose(1, 0, 2)
    x = x.reshape(1500, 384).astype('d')
    offset, gain = affine.view('<f2').reshape(2, 384).astype('d')

    def half(v):
        # Exact binary64 operands; move exact half-way cases outward before casting.
        return np.nextafter(v, 2*v).astype('<f2')

    product = half(x+offset).astype('d')*gain
    direct = half(product).view('<u2').ravel()
    step = np.exp2(np.frexp(product)[1]-11)
    rounded = np.copysign(np.floor(abs(product)/step+0.5)*step, product)
    predicted = half(rounded).view('<u2').ravel()
    return dict(stable_words=STABLE, untouched_words=SCRATCH//2-STABLE,
                max_abs_mean=float(abs(x.mean(1)).max()),
                max_std_error=float(abs(x.std(1)-1).max()),
                direct_mismatches=np.flatnonzero(direct != output).tolist(),
                extended_mismatches=int(np.count_nonzero(predicted != output)),
                output_words=output.size)


def capture(root, path):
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
    checkpoint = w/'models/ggml-tiny.bin'
    fixture = json.loads((w/'results/pr3905-m1-20261008/replay-fixtures.json').read_text())['models']['tiny']
    zero, = [c['arrays'] for c in fixture['cases'] if c['name'] == 'zero-mel']
    mel = np.zeros((80, 3000), '<f2')
    require(digest(mel.tobytes()) == zero['mel']['sha256'] and
            zero['output']['sha256'] == OUTPUT, 'zero fixture')
    with hardware_locks(), closing(Encoder(checkpoint, w/'kernels/pr3905/tiny')) as enc:
        p, b = enc.plan, enc.buffers
        require(p['target'] == 'apple,t8103' and p['hwx_sha256'] == fixture['hwx_sha256']
                and p['source_mil_sha256'] == fixture['mil_sha256']
                and p['payloads']['positions']['sha256'] == zero['positions']['sha256']
                and p['td_count'] == 1779 and p['td_size'] == 504
                and p['ports']['output']['replay_bank'] == 6
                and [i for i in p['buffers'] if i['role'] == 'scratch'] ==
                [dict(bank=3, size=SCRATCH, role='scratch')], 'encoder layout')
        checkpoint_hash = digest(checkpoint.read_bytes())
        for suffix in ('', '-rerun', '-profiled'):
            r = json.loads((w/f'results/pr3905-asahi-tiny{suffix}-20261008.json').read_text())
            check = r['zero_mel_check']
            hashes = ([s['output_sha256'] for s in check['samples']] if suffix
                      else check['output_sha256'])
            require(r['status'] == 'PASS_ZERO_MEL_DIAGNOSTIC_TIMING' and
                    r['payload_sha256'] == p['payloads'] and r['checkpoint_sha256'] == checkpoint_hash
                    and r['hwx_sha256'] == p['hwx_sha256'] and r['task_count'] == p['td_count']
                    and check['expected_output_sha256'] == OUTPUT
                    and hashes == [OUTPUT]*(23 if suffix else 2), 'Asahi receipt')
        request = bytes(enc.request)

        def unchanged():
            require(bytes(enc.request) == request, 'request changed')
            for name, buf, start in [('commands', b[0], 0), ('constants', b[2], 0),
                                     ('bootstrap', enc.bootstrap, 0),
                                     ('coefficients-1', b[0], p['command_bytes'])]:
                spec = p['payloads'][name]
                require(digest(buf.map[start:start+spec['bytes']]) == spec['sha256'], name)

        unchanged()
        require(digest(enc(mel).tobytes()) == OUTPUT and enc.submissions == 1, 'baseline')
        unchanged()
        data = dict(module=MODULE, revision=REV, payloads=json.dumps(p['payloads'], sort_keys=True))
        for fill in (85, 170):
            for bank in (3, 6):
                b[bank].write(bytes([fill])*b[bank].size)
            require(enc.ioctl(enc.fd, enc.submit_opcode, enc.request) == 0, 'submit')
            unchanged()
            output = port_view(b[6].map, p['ports']['output']).tobytes()
            require(digest(output) == OUTPUT, 'output mismatch')
            data[f'output_{fill}'] = np.frombuffer(output, '<u2')
            data[f'scratch_{fill}'] = np.frombuffer(b[3].map[:SCRATCH], '<u2')
        with path.open('xb') as f:
            np.savez_compressed(f, **data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--compact', type=Path, help='save verified raw archive in compact form')
    parser.add_argument('--constants', type=Path, help='original constants.bin for compaction')
    args = parser.parse_args()
    if args.capture:
        require(not args.path.exists(), 'existing archive')
        capture(args.capture.resolve(), args.path)
    with np.load(args.path) as z:
        if 'scratch' in z:
            print(json.dumps(verify(z)))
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
