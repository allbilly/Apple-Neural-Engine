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

    def add(left, right, bits=11):
        # Retain significant bits even above the FP16 exponent limit.
        # All finite inputs and intermediate sums lie on the 2^-24 grid.
        s = left + right
        step = np.exp2(np.maximum(-24, np.frexp(s)[1] - bits))
        return np.copysign(np.floor(np.abs(s)/step + 0.5)*step, s)

    a, b, c, d, e, f, g, h = x.astype('d').reshape(4, 8, -1).transpose(1, 0, 2)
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
                with np.load(folder/'fixture.npz') as fixture:
                    actual = k(fixture['input00']).astype('<f2')
                    if actual.tobytes() != fixture['output'].tobytes():
                        raise ValueError('fixture mismatch')
                data[f'hwx{width}'] = digest
                output = k.buffers[k.output['bank']]
                for label, x in corpus(width):
                    pair = []
                    for fill in data['fills']:
                        k.buffers[k.inputs[0]['bank']].write(x.tobytes())
                        for bank in k.scratch:
                            k.buffers[bank].write(bytes(k.buffers[bank].size))
                        output.write(bytes([fill])*output.size)
                        asahi.ioctl(backend.fd, asahi.SUBMIT, k.request)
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
                    not np.array_equal(*pair)):
                raise ValueError(f'invalid inputs or fills: {key}')
            yield key, x, pair[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--capture', type=Path, metavar='ANE_REPO')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--extremes', action='store_true')
    mode.add_argument('--precision', action='store_true')
    parser.add_argument('--hex', type=Path, help='export hardware vectors for Verilator')
    args = parser.parse_args()
    corpus = precision if args.precision else extremes if args.extremes else vectors
    if args.capture:
        if args.archive.exists():
            parser.error('choose a fresh output path')
        capture(args.archive, args.capture.resolve(), corpus)
    rows = []
    with np.load(args.archive) as data:
        for key, x, y in checked(data, corpus):
            if not np.array_equal(predict(x).view('<u2'), y):
                raise ValueError(f'prediction mismatch: {key}')
            rows.append(np.column_stack((x.view('<u2')[::-1].T, y)))
    print(sum(map(len, rows)), 'M1 outputs exact across both fills')
    if args.hex:
        np.savetxt(args.hex, np.vstack(rows), fmt='%04x', delimiter='')


if __name__ == '__main__':
    main()
