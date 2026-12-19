"""Indirect 32-way axis-3 sum readout through the pinned softmax gradient."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import fcntl

import numpy as np

from silicon.gpt2_scratch import require
from silicon.sum32 import MODULE, REV, predict, replay_module
from silicon.whisper_center import half

NAME = 'softmax_12_32_backward'
HWX = '2ab54ff9659f2fa35b0ecc0652c504db74ad939fcf996440a0de95689d8dd2d8'
PAYLOAD = '7a2caef85084f70f1462753cd08c8ce057037c65359c0645b165d4f424ac11bb'
FIXTURE = 'ae80a618fe3d9592c01f4457f42c4f593977941919820efb6d6574004e0df084'
SHAPE = (1, 12, 32, 32)
PLAN = '222f81e90eb03de392cce5b466155c28cda3122a6ef9bd8975321831d212d1c2'
OUTPUT = 'ddb19519c7834831175826d2694d42d1b32b3354df47d266d8598d44d2c7b8ad'
META = dict(revision=REV, module=MODULE, hwx=HWX, payload=PAYLOAD, fixture=FIXTURE, fills=[85, 170])


def design():
    x = np.zeros((384, 32), 'd')
    for i in range(32):
        x[i, :i] = 1
        x[32+i, i] = 1
        for j, triple in enumerate(((4096, 1, -4096), (4096, -4096, 1), (2048, 1, -2048))):
            x[64+j*32+i, (i+np.arange(3)) % 32] = triple
    x[160:, :31] = np.random.default_rng(3212).integers(-2048, 2049, (224, 31))/16
    lane = (x == 0).argmax(1)
    require(np.all(x[np.arange(len(x)), lane] == 0), 'missing witness')
    sums = dict(wide=half(x.sum(1)), axis2=predict(x.astype('<f2').T).astype('d'))
    for name, seq in [('forward', x), ('reverse', x[:, ::-1])]:
        acc = np.zeros(len(x))
        for term in seq.T:
            acc = half(acc+term)
        sums[name] = acc
    a = x
    while a.shape[1] > 1:
        a = half(a[:, ::2]+a[:, 1::2])
    sums['balanced'] = a[:, 0]
    return dict(t0=np.full(SHAPE, 8, '<f2'), t1=(x/8).astype('<f2').reshape(SHAPE),
                lane=lane.astype('u1'), names=np.array(list(sums)),
                predicted=np.stack(list(sums.values())).astype('<f2'))


def capture(path, root):
    d = design()
    require(not path.exists() and sha256(b''.join(v.tobytes() for v in d.values())).hexdigest() == PLAN,
            'existing output or changed design')
    a = replay_module(root)
    folder = a.ROOT/'aneforge/kernels'/NAME
    for file, digest in [('hwx/model.hwx', HWX), ('fixture.npz', FIXTURE)]:
        require(sha256((folder/file).read_bytes()).hexdigest() == digest, file)
    pair = []
    with (Path.home()/'ane.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with closing(a.Backend()) as backend:
            k = backend.program(NAME)
            b, r = k.buffers, k.request
            request = bytes(r)
            require(set(b) == {0, 2, 4, 5, 6} and not k.scratch and
                    [(p['bank'], p['shape']) for p in [*k.inputs, k.output]] ==
                    [(i, SHAPE) for i in (4, 5, 6)] and
                    (r.tsk_size, r.td_size, r.td_count, r.btsp_handle, r.pad) ==
                    (32768, 504, 3, k.bootstrap.handle, 0) and
                    list(r.handles) == [b[i].handle if i in b else 0 for i in range(32)], 'geometry')

            def check():
                require(bytes(r) == request and sha256(b[0].map[:32768]+b[2].map[:]+
                        k.bootstrap.map[:504]).hexdigest() == PAYLOAD, 'command changed')

            check()
            with np.load(folder/'fixture.npz') as f:
                require(k(f['input00'], f['input01']).astype('<f2').tobytes() ==
                        f['output'].tobytes(), 'fixture mismatch')
            for fill in META['fills']:
                for i in (0, 1):
                    b[4+i].write(d[f't{i}'].tobytes())
                out = b[6]
                out.write(bytes([fill])*out.size)
                check()
                require(a.ioctl(backend.fd, a.SUBMIT, r) == 0, 'submit')
                check()
                size = d['t0'].nbytes
                require(all(b[4+i].map[:size] == d[f't{i}'].tobytes() for i in (0, 1))
                        and out.map[size:] == bytes([fill])*(out.size-size), 'unexpected write')
                y = np.frombuffer(out.map[:size], '<f2').reshape(SHAPE)
                readout(d, y)
                pair.append(y)
    require(pair[0].tobytes() == pair[1].tobytes(), 'dual fill')
    with path.open('xb') as stream:
        np.savez_compressed(stream, **META, **d, outputs=np.stack(pair))


def readout(d, y):
    require(y.shape == SHAPE and y.dtype == '<f2' and np.isfinite(y).all(), 'output')
    s = -y.reshape(384, 32)[np.arange(384), d['lane']]
    require(np.array_equal(s[:32], np.arange(32)) and np.all(s[32:64] == 1), 'controls')
    return s


def verify(data):
    d = design()
    require(sha256(b''.join(v.tobytes() for v in d.values())).hexdigest() == PLAN, 'plan')
    for k, v in {**META, **d}.items():
        expected = np.asarray(v)
        actual = data[k]
        require(actual.dtype == expected.dtype and actual.shape == expected.shape and
                actual.tobytes() == expected.tobytes(), k)
    pair = data['outputs']
    require(pair.shape == (2, *SHAPE) and pair[0].tobytes() == pair[1].tobytes()
            and sha256(pair[0].tobytes()).hexdigest() == OUTPUT, 'dual fill or output hash')
    sums = readout(d, pair[0])
    # Compare inferred sums numerically: negating a zero witness flips its sign.
    errors = (d['predicted'] != sums).sum(1).tolist()
    predicted = half(d['t1'].reshape(-1, 32).astype('d')-d['predicted'][1, :, None])
    wrong = predicted.astype('<f2').view('<u2') != pair[0].reshape(-1, 32).view('<u2')
    return dict(rows=len(sums), errors=dict(zip(d['names'].tolist(), errors)),
                words=wrong.size, word_errors=int(wrong.sum()))


def export_hex(out_path):
    """Export 384 verified axis-3 width-32 sum vectors for sum32_tb Verilator replay."""
    with np.load(Path(__file__).with_name('m1_softmax_readout.npz')) as data:
        rep = verify(data)
        require(rep['errors']['axis2'] == 0 and rep['word_errors'] == 0, 'softmax readout mismatch')
        # Physical summed inputs are t0 * t1 = 8 * (x / 8) = x (exact powers of two).
        x = (data['t1'].reshape(384, 32).astype('d') * 8.0).astype('<f2').view('<u2')
        sums = readout(design(), data['outputs'][0]).view('<u2').copy()
        # Negating a +0.0 witness yields -0.0; canonicalize zero sign to match sum32.sv.
        sums[sums == 0x8000] = 0x0000
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('w') as f:
        for row, expected in zip(x, sums):
            # Pack lane 0 in LSB (x[15:0]) to match sum32.sv x[i*16 +: 16].
            lanes = ''.join(f'{int(w):04x}' for w in row[::-1])
            f.write(f'{lanes}{int(expected):04x}\n')
    return len(x)


if __name__ == '__main__':
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == '--hex':
        n = export_hex(sys.argv[2])
        print(f'exported {n} axis-3 softmax readout rows to {sys.argv[2]}')
    else:
        with np.load(Path(__file__).with_name('m1_softmax_readout.npz')) as data:
            print(verify(data))
