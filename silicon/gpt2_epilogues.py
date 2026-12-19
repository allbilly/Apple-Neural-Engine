"""Dual-fill end-to-end checks for three fixed M1 training graphs."""
import argparse
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np

from silicon.sum32 import MODULE, REV, replay_module


GRAPHS = {
    'softmax_12_32_forward': '5b9bd923e691ffad618d06d3b54db1a8de8156374da1a82d9c2a50362a4725c8',
    'layernorm_32_768_forward': 'd492200e9ad5f0e106bcb1a9c0b1631f14cef60554d9656cfb09ad5a9bc8ed2e',
    'gelu_32_3072_forward': 'de9a04c2411c02c15b4e95b0940c6186962205f1e930bd7720ad168ebd1ad531',
}


def inputs(name):
    if name.startswith('softmax'):
        # Exactly representable offsets. The graph scales logits by 1/8.
        base = np.random.default_rng(42).integers(-32, 33, (32, 32))
        base[0] = 0
        base[1] = [128] + [0]*31
        base[2] = [64, 64] + [-64]*30
        offsets = np.array([0, 1, -1, 8, -8, 32, -32, 128, -128, 256, -256, 512])
        return [(base + offsets[:, None, None])[None].astype('<f2'),
                np.zeros((1, 1, 32, 32), '<f2')]
    if name.startswith('layernorm'):
        # Matched sign pairs give zero mathematical mean.
        half = np.random.default_rng(43).normal(size=(32, 384)).astype('<f2')
        half[:5] = np.array([0, 2**-12, 2**-8, 1, 32])[:, None]
        x = np.stack((half, -half), axis=-1).reshape(1, 1, 32, 768)
        gain = np.ones((1, 1, 1, 768), '<f2')
        return [x, gain, np.zeros_like(gain)]
    # Cover all encodings in [-8,8], including both zeros.
    pos = np.arange(0x4801, dtype='<u2')
    return [np.resize(np.concatenate((pos, pos | 0x8000)), (1, 1, 32, 3072)).view('<f2')]


def reference(name, x):
    x = x.astype('d')
    if name.startswith('softmax'):
        exp = np.exp((x-x.max(-1, keepdims=True))/8)
        return exp/exp.sum(-1, keepdims=True)
    if name.startswith('layernorm'):
        epsilon = float(np.array(0x00a8, dtype='<u2').view('<f2'))
        return x/np.sqrt((x*x).mean(-1, keepdims=True)+epsilon)
    return 0.5*x*(1+np.tanh(np.sqrt(2/np.pi)*(x+0.044715*x**3)))


def capture(path, root):
    import fcntl
    a = replay_module(root)
    saved = dict(revision=REV, module=MODULE, fills=[85, 170])
    with (Path.home()/'ane.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with closing(a.Backend()) as backend:
            for name, digest in GRAPHS.items():
                folder = a.ROOT/'aneforge/kernels'/name
                if (backend.records[name]['hwx_sha256'] != digest or
                        sha256((folder/'hwx/model.hwx').read_bytes()).hexdigest() != digest):
                    raise ValueError('unexpected HWX')
                kernel = backend.program(name)
                with np.load(folder/'fixture.npz') as fixture:
                    args = [fixture[f'input{i:02d}'] for i in range(len(kernel.inputs))]
                    if kernel(*args).astype('<f2').tobytes() != fixture['output'].tobytes():
                        raise ValueError('fixture mismatch')
                saved[name+'_hwx'] = digest
                arrays = inputs(name)
                for i, (port, x) in enumerate(zip(kernel.inputs, arrays, strict=True)):
                    if x.shape != port['shape'] or not np.isfinite(x).all():
                        raise ValueError('invalid input')
                    saved[f'{name}_x{i}'] = x.view('<u2')
                out = kernel.buffers[kernel.output['bank']]
                pair = []
                for fill in saved['fills']:
                    for port, x in zip(kernel.inputs, arrays):
                        kernel.buffers[port['bank']].write(x.tobytes())
                    for bank in kernel.scratch:
                        kernel.buffers[bank].write(bytes(kernel.buffers[bank].size))
                    out.write(bytes([fill])*out.size)
                    a.ioctl(backend.fd, a.SUBMIT, kernel.request)
                    y = np.frombuffer(out.map, '<u2', count=arrays[0].size).copy()
                    pair.append(y.reshape(arrays[0].shape))
                if not np.array_equal(*pair) or not np.isfinite(pair[0].view('<f2')).all():
                    raise ValueError('nonfinite result or fill disagreement')
                saved[name] = np.stack(pair)
    with path.open('xb') as stream:
        np.savez_compressed(stream, **saved)


def compare(data):
    if (str(data['revision']) != REV or str(data['module']) != MODULE or
            not np.array_equal(data['fills'], [85, 170])):
        raise ValueError('invalid provenance')
    for name, digest in GRAPHS.items():
        arrays = inputs(name)
        for i, x in enumerate(arrays):
            if not np.array_equal(data[f'{name}_x{i}'], x.view('<u2')):
                raise ValueError('input mismatch')
        pair = data[name]
        if (str(data[name+'_hwx']) != digest or pair.dtype != '<u2'
                or pair.shape != (2, *arrays[0].shape) or not np.array_equal(*pair)):
            raise ValueError('invalid capture')
        y = pair[0].view('<f2')
        if not np.isfinite(y).all():
            raise ValueError('unexpected nonfinite output')
        ref = reference(name, arrays[0]).astype('<f2')
        result = dict(words=y.size, differences=np.count_nonzero(pair[0] != ref.view('<u2')),
                      max_abs=float(np.max(np.abs(y.astype('d')-ref))))
        if name.startswith('softmax'):
            result['offset_differences'] = np.count_nonzero(pair[0] != pair[0, :, :1])
            result['max_sum_error'] = float(np.abs(y.sum(-1, dtype='d')-1).max())
        yield name, result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--capture', type=Path, metavar='ANE_REPO')
    args = parser.parse_args()
    if args.capture:
        if args.archive.exists():
            parser.error('choose a fresh output path')
        capture(args.archive, args.capture.resolve())
    with np.load(args.archive) as data:
        for name, result in compare(data):
            print(name, result)
