"""Base M1 GPT-2 bias-gradient reductions. Existing axis-2 HWX only."""
import argparse
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np


REV = '388a6e689c13ac64e3b7ce9c60b2bb941270c252'
MODULE = '1c5abd6718070306f325c2c1d5908556eb0d2334'
PROGRAMS = {
    768: ('linear_32_768_768_backward_db',
          'dc6dbb124c9a67d9277f491b39b0cb18434039c20015a5e1ae4c434ff4752d09'),
    3072: ('linear_32_768_3072_backward_db',
           '979dd3ab828e2b47f89ed3c05c68bb3d8701acedd4a44bf15a6ad94d0b6f51bf'),
}


def predict(x):
    """Finite FP16 inputs, shape (32, columns); overflow only at output."""
    if x.dtype != '<f2' or x.ndim != 2 or x.shape[0] != 32 or not np.isfinite(x).all():
        raise ValueError('expected 32 rows of finite FP16')

    return _reduce(x.astype('d'))


def predict_raw(words):
    """Candidate: exponent 31 maps to signed 65536 regardless of payload."""
    if words.dtype != '<u2' or words.ndim != 2 or words.shape[0] != 32:
        raise ValueError('expected 32 rows of raw FP16 words')
    special_mask = (words & 0x7c00) == 0x7c00
    values = np.where(special_mask, 0, words).astype('<u2').view('<f2').astype('d')
    values[special_mask] = np.where(words[special_mask] & 0x8000, -65536., 65536.)
    return _reduce(values).view('<u2')


def _reduce(x):
    def add(left, right, bits=11):
        # Retain significant bits even above the FP16 exponent limit.
        # All finite inputs and intermediate sums lie on the 2^-24 grid.
        s = left + right
        step = np.exp2(np.maximum(-24, np.frexp(s)[1] - bits))
        return np.copysign(np.floor(np.abs(s)/step + 0.5)*step, s)

    a, b, c, d, e, f, g, h = x.reshape(4, 8, -1).transpose(1, 0, 2)
    first = add(add(a, b), c)
    second = add(add(d, e), f)
    partials = add(add(first, second), add(g, h))
    even = add(partials[0], partials[2], 24)
    odd = add(partials[1], partials[3], 24)
    with np.errstate(over='ignore'):
        return add(add(even, odd, 24), 0).astype('<f2')


def vectors(columns):
    rng = np.random.default_rng(20261219 + columns)
    for n in (2, 3, 6, 8, 16, 24, 32):
        x = np.zeros((32, columns), '<f2')
        x[:, :32] = np.eye(32)
        x[:, 32:64] = np.arange(32)[:, None] < np.arange(1, 33)
        x[:n, 64:] = rng.normal(size=(n, columns-64))
        yield f'n{n}', x
    x[:, 64:] = 0
    x[:, 64:96] = 1
    np.fill_diagonal(x[:, 64:96], 4096)
    for i in range(30):
        x[i:i+3, 96+i] = [4096, 1, -4096]
        x[i:i+3, 126+i] = [4096, -4096, 1]
    x[:, 156:312] = -x[:, :156]
    x[0:2, 312:316] = [[2048, -2048, 2050, -2050], [1, -1, 1, -1]]
    x[:, 316:] = rng.integers(-8, 9, size=(32, columns-316))
    yield 'positions', x
    x = x.copy()
    x[:, 64:] = np.ldexp(rng.uniform(-1, 1, (32, columns-64)),
                         rng.integers(-23, 12, (32, columns-64)))
    yield 'mixed', x


def extremes(columns):
    """Finite operands: vary the first overflowing node and cancellation order."""
    x = np.zeros((32, columns), '<f2')
    x[:, :32] = np.eye(32)
    x[:, 32:64] = np.arange(32)[:, None] < np.arange(1, 33)
    cases = []
    for lanes in ((0, 1, 2), (0, 2, 3), (0, 3, 6), (0, 6, 8), (0, 8, 16)):
        for delta in (0, 1, 15, 16, 17, 32, 32768, 65504):
            for tail in (0, -65504):
                cases.append((lanes, (65504, delta, tail)))
    for offset in range(30):
        for values in ((32768, 32768, -32768), (32768, -32768, 32768),
                       (65504, 65504, -65504), (65504, -65504, 1)):
            cases.append((range(offset, offset+3), values))
    for i in (3, 6, 8, 16, 24):
        for tail in (0, 1, 32768):
            cases.append(((0, 1, i, i+1, 31), (65504, 65504, -65504, -65504, tail)))
    for i, (lanes, values) in enumerate(cases):
        x[list(lanes), 64+i] = values
    start = 64 + len(cases)
    x[:, start:start+len(cases)] = -x[:, 64:start]
    start += len(cases)
    rng = np.random.default_rng(712 + columns)
    x[:, start:] = rng.choice([0, 1, -1, 65504, -65504, 32768, -32768, 16, -16],
                              size=(32, columns-start))
    yield 'overflow', x


def precision(columns):
    """Isolate the merge by using one nonzero operand per eight-row group."""
    from itertools import permutations
    x = np.zeros((32, columns), '<f2')
    x[:, :32] = np.eye(32)
    x[:, 32:64] = np.arange(32)[:, None] < np.arange(1, 33)
    cases = []
    for power in (0, 14):
        for exponent in range(-24, -8):
            small = 2.0**exponent
            large = 2.0**power
            cases.extend(set(permutations((large, -large, small, 0))))
            cases.extend(set(permutations((large, large/2048, -small, 0))))
    cases = sorted(set(cases))
    for start in range(0, len(cases), columns-64):
        batch = cases[start:start+columns-64]
        x[:, 64:] = 0
        x[::8, 64:64+len(batch)] = np.asarray(batch).T
        yield f'merge{start}', x.copy()


def special(columns):
    """Raw FP16 encodings; never cast signaling NaNs through a float."""
    cases = []
    for i in range(32):
        for base, word in [(0x8000, 0x8000), (0x8000, 0), (0, 0x8000),
                           (0, 0x7c00), (0, 0xfc00), (0, 0x7c01), (0, 0xfe55)]:
            v = np.full(32, base, '<u2')
            v[i] = word
            cases.append(v)
        for a, b in [(0x7c00, 0xfc00), (0xfc00, 0x7c00), (0x7d23, 0xfe55),
                     (0xfe55, 0x7d23), (0xfc00, 0x7fff)]:
            for delta in (1, 8, 16):
                v = np.zeros(32, '<u2')
                v[i], v[(i+delta)%32] = a, b
                cases.append(v)
    for sign in (0, 0x8000):
        for payload in range(1, 1024):
            v = np.full(32, 0x3c00, '<u2')
            v[payload % 32] = sign | 0x7c00 | payload
            cases.append(v)
    for start in range(0, len(cases), columns-64):
        raw = np.zeros((32, columns), '<u2')
        raw[:, :32] = np.eye(32, dtype='<u2')*0x3c00
        raw[:, 32:64] = (np.arange(32)[:, None] < np.arange(1, 33))*0x3c00
        batch = cases[start:start+columns-64]
        raw[:, 64:64+len(batch)] = np.stack(batch, axis=1)
        yield f'special{start}', raw.view('<f2')


def cancellation(columns):
    raw = next(special(columns))[1].view('<u2').copy()
    raw[:, 64:] = 0
    for j in range(columns-64):
        i = j % 32
        sign = ((j//32) % 2) << 15
        delta = (1, 3, 8, 16, 24)[(j//64) % 5]
        raw[i, 64+j] = sign | 0x7c00 | (0, 1, 511, 512, 1023)[(j//320) % 5]
        raw[(i+delta)%32, 64+j] = (sign ^ 0x8000) | 0x7bff
    yield 'cancel', raw.view('<f2')


def replay_module(root):
    sys.dont_write_bytecode = True
    git = ['git', '-C', str(root)]
    if (subprocess.check_output(git + ['rev-parse', 'HEAD']).decode().strip() != REV
            or subprocess.check_output(git + ['status', '--porcelain', '--', 'gpt2'])):
        raise ValueError('requires clean pinned GPT-2 replay')
    note = Path('/sys/module/ane/notes/.note.gnu.build-id')
    if platform.release() != '7.1.13+' or note.read_bytes()[16:].hex() != MODULE:
        raise ValueError('unknown kernel or module')
    training = root/'gpt2/training'
    sys.path.insert(0, str(training))
    import asahi
    if asahi.ROOT.resolve() != training:
        raise ValueError('unexpected replay library')
    return asahi


def capture(path, root, corpus=vectors):
    import fcntl
    asahi = replay_module(root)
    training = asahi.ROOT
    data = dict(revision=REV, module=MODULE, kernel=platform.release(), fills=[85, 170])
    with (Path.home()/'ane.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with closing(asahi.Backend()) as backend:
            for width, (name, digest) in PROGRAMS.items():
                folder = training/'aneforge/kernels'/name
                record = backend.records[name]
                if (record['hwx_sha256'] != digest or
                        sha256((folder/'hwx/model.hwx').read_bytes()).hexdigest() != digest):
                    raise ValueError('unreviewed program')
                k = backend.program(name)
                b = k.buffers
                req = k.request
                if (set(b) != {0, 2, 3, 4, 5} or k.scratch != [3] or
                        [(p['bank'], p['shape']) for p in [*k.inputs, k.output]] !=
                        [(4, (1, 1, 32, width)), (5, (1, 1, 1, width))] or
                        (req.tsk_size, req.td_size, req.td_count, req.btsp_handle, req.pad) !=
                        (32768, 504, 2, k.bootstrap.handle, 0) or
                        list(req.handles) != [b[i].handle if i in b else 0 for i in range(32)]):
                    raise ValueError('unexpected reduction request')

                def snapshot():
                    return bytes(req), b[0].map[:], b[2].map[:], k.bootstrap.map[:504]

                baseline = snapshot()
                if sha256(baseline[1][:32768]+baseline[3]).hexdigest() != {
                    768: '06f3666047551006d8688318c07b44c791417887896dd217462ce2ed171da3e7',
                    3072: 'ba5478cdc93617f04f9f91ed24f51bd5f30d033f3b0bed87c4751502ba948b7f',
                }[width]:
                    raise ValueError('unexpected mapped commands')
                with np.load(folder/'fixture.npz') as fixture:
                    actual = k(fixture['input00']).astype('<f2')
                    if actual.tobytes() != fixture['output'].tobytes():
                        raise ValueError('fixture mismatch')
                data[f'hwx{width}'] = digest
                output = k.buffers[k.output['bank']]
                for label, x in corpus(width):
                    if x.shape != (32, width) or x.dtype != '<f2':
                        raise ValueError('invalid reduction input')
                    pair = []
                    for fill in data['fills']:
                        k.buffers[k.inputs[0]['bank']].write(x.tobytes())
                        for bank in k.scratch:
                            k.buffers[bank].write(bytes(k.buffers[bank].size))
                        output.write(bytes([fill])*output.size)
                        if snapshot() != baseline or b[4].map[:x.nbytes] != x.tobytes():
                            raise ValueError('pre-submit payload mismatch')
                        if asahi.ioctl(backend.fd, asahi.SUBMIT, k.request) != 0:
                            raise ValueError('submission failed')
                        if (snapshot() != baseline or b[4].map[:x.nbytes] != x.tobytes() or
                                output.map[2*width:] != bytes([fill])*(output.size-2*width)):
                            raise ValueError('unexpected mapped write')
                        y = np.frombuffer(output.map, '<u2', count=width).copy()
                        if not np.array_equal(y[:64].view('<f2'), x[:, :64].sum(0)):
                            raise ValueError('lane control failed')
                        pair.append(y)
                    if not np.array_equal(*pair):
                        raise ValueError('fill disagreement')
                    data[f'{width}_{label}_x'] = x.view('<u2').copy()
                    data[f'{width}_{label}_y'] = np.stack(pair)
    with path.open('xb') as stream:
        np.savez_compressed(stream, **data)


def checked(data, corpus=vectors):
    if (str(data['revision']) != REV or str(data['module']) != MODULE or
            str(data['kernel']) != '7.1.13+' or not np.array_equal(data['fills'], [85, 170])):
        raise ValueError('unexpected capture metadata')
    for width, (_, digest) in PROGRAMS.items():
        if str(data[f'hwx{width}']) != digest:
            raise ValueError('unexpected program')
        for label, x in corpus(width):
            key = f'{width}_{label}'
            raw, pair = data[key+'_x'], data[key+'_y']
            if (raw.dtype != '<u2' or not np.array_equal(raw, x.view('<u2')) or
                    pair.dtype != '<u2' or pair.shape != (2, width) or
                    not np.array_equal(*pair) or
                    not np.array_equal(pair[0, :64], x[:, :64].sum(0).view('<u2'))):
                raise ValueError(f'invalid inputs or fills: {key}')
            yield key, x, pair[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--capture', type=Path, metavar='ANE_REPO')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--extremes', action='store_true')
    mode.add_argument('--precision', action='store_true')
    mode.add_argument('--special', action='store_true')
    mode.add_argument('--cancellation', action='store_true')
    parser.add_argument('--hex', type=Path, help='export hardware vectors for Verilator')
    args = parser.parse_args()
    corpus = precision if args.precision else extremes if args.extremes else vectors
    if args.special or args.cancellation:
        corpus = special if args.special else cancellation
    if args.capture:
        if args.archive.exists():
            parser.error('choose a fresh output path')
        capture(args.archive, args.capture.resolve(), corpus)
    rows = []
    with np.load(args.archive) as data:
        for key, x, y in checked(data, corpus):
            predicted = predict_raw(x.view('<u2')) if corpus in (special, cancellation) else predict(x).view('<u2')
            if not np.array_equal(predicted, y):
                raise ValueError(f'prediction mismatch: {key}')
            rows.append(np.column_stack((x.view('<u2')[::-1].T, y)))
    print(sum(map(len, rows)), 'M1 outputs exact across both fills')
    if args.hex:
        np.savetxt(args.hex, np.vstack(rows), fmt='%04x', delimiter='')


if __name__ == '__main__':
    main()
