"""Indirect reciprocal scale through the validated GPT-2 LayerNorm dx graph."""
from contextlib import closing
import fcntl
from hashlib import sha256
from pathlib import Path

import numpy as np

from silicon.gpt2_scratch import require
from silicon.sum32 import MODULE, REV, replay_module
from silicon.whisper_center import half

NAME = 'layernorm_32_768_backward_dx'
EQUAL_PLAN = 'dc0ebdd745cf6479b8c044afc5fdb44b329668afe1b22442b4c142e2d1e8b091'
EQUAL_OUTPUT = '8ff021152db10baa04447002267a4c4621729ae98a287fe0891c7c73004d2c2b'
MOVE_PLAN = '073d5db32020111ea3024cb38edaea847eb6fe38d851a7008ca81aeb0c8212d4'
MOVE_OUTPUT = 'c4a7770cae237e7de868b9e18b2ace529572d31f7d0bd1a4062467f9963fdb11'
VAR_PLAN = '8e9be4883527fcfbd09e70d72cd9446000ac233738449d425a444ca6a95c471b'
VAR_OUTPUT = 'd75e34b138ab554393d50216f1e8ccc6334716e7b80b003b45e387f5ffeccecc'
FORWARD_PLAN = '9f6355d2d8e76970e2c8ab9bcb107c50486310f0c89e7f6e1cef22b3d2b9ce78'
FORWARD_OUTPUT = 'd546e6081fa0dbac5363dd23fdbe9d6041c350709e3451f3854f1cc4725db844'
PLAN = '4584dcc5713c079a152f1f21379085d0bfee9ba1a7b4a566c47e39252c2f1d56'
OUTPUT = 'dbcc3431cb3088f7160f0a1fcfab8e75c7f3cf283e85e394aaadc3ae8a78e1c1'
SHAPE = (1, 1, 32, 768)
GAIN = (1, 1, 1, 768)
HWX = 'fb784f147edd7cfe53356f9e8ec4e252ca57759fa48f3ea30a27455be660abe0'
FIXTURE = 'c81777e4ab1c613dbc8482c3bcabd5bfa104b77f6827540ffdf7072bdfde8783'
PAYLOAD = 'd2140eba38a3ad952edf115be73696d0b74e965455d5acf34995d7b235f3b162'
META = dict(revision=REV, module=MODULE, hwx=HWX, fixture=FIXTURE, payload=PAYLOAD, fills=[85, 170])


def design():
    amplitudes = np.array([0, 2**-13, 2**-12, 2**-11, .0007, .001, .0015, .002,
                           .003, .0035, .004, .007, .0105896, .01060486, 1, 8], '<f2')
    a = np.tile(amplitudes, 2)[:, None].astype('d')
    u = np.tile([1, 1, -1, -1], 192)
    v = np.tile([1, -1, 1, -1], 192)
    x = a*np.repeat([u, v], 16, axis=0)
    grad = np.repeat([v, u], 16, axis=0)
    eps = 168*2**-24
    sq = a*a
    args = dict(wide=sq+eps, decimal=sq+1e-5, square=half(sq)+eps,
                argument=half(sq+eps), staged=half(half(sq)+eps))
    pred = np.stack([half(1/np.sqrt(t))*grad for t in args.values()]).astype('<f2')
    return dict(x=x.astype('<f2').reshape(SHAPE), gain=np.ones(GAIN, '<f2'),
                grad=grad.astype('<f2').reshape(SHAPE), names=np.array(list(args)), predicted=pred)


def fingerprint(d):
    return sha256(b''.join(v.tobytes() for v in d.values())).hexdigest()


def variance():
    with np.load(Path(__file__).with_name('m1_layernorm_dx.npz')) as data:
        verify(data)
        idx = [1, 3, 14, 15]
        base = data['x'].reshape(32, 768)[idx, 0].astype('d')
        prior = data['outputs'][0].reshape(32, 768)[idx, 0]
    patterns = np.array([[128]*8, [256, 256, 0, 0, 0, 0, 0, 0],
                         [147, 194, 44, 121, 124, 168, 99, 43],
                         [4, 57, 23, 84, 91, 54, 28, 329],
                         [59, 209, 8, 171, 147, 44, 28, 174]])/128
    blocks = [np.tile(p, 24) for p in patterns]
    blocks.extend(np.repeat(p, 24) for p in patterns[2:])
    a = (base[:, None, None]*np.array(blocks)).reshape(32, 192)
    x = (a[:, :, None]*[1, 1, -1, -1]).reshape(32, 768)
    g = np.tile([1, -1, 1, -1], (32, 192))
    v = (x*x).mean(1)
    require(np.array_equal(v, np.repeat(base**2, 8)) and np.all(x.astype('<f2') == x), 'variance')
    s = half(x*x)
    rounded = s.mean(1)
    eps = 168*2**-24
    def inv(t):
        return half(1/np.sqrt(t+eps))
    models = dict(invariant=np.repeat(prior, 8), wide=inv(v), square=inv(rounded))
    for size in (32, 192):
        acc = np.zeros((32, 768//size))
        for term in s.reshape(32, -1, size).transpose(2, 0, 1):
            acc = half(acc+term)
        models[f'serial{size}'] = inv(acc.sum(1)/768)
    predicted = np.stack(list(models.values()))[:, :, None]*g
    return dict(x=x.astype('<f2').reshape(SHAPE), gain=np.ones(GAIN, '<f2'),
                grad=g.astype('<f2').reshape(SHAPE), names=np.array(list(models)),
                predicted=predicted.astype('<f2'))


def relocated():
    d = variance()
    with np.load(Path(__file__).with_name('m1_layernorm_variance.npz')) as source:
        verify(source, equal=True)
        y = source['outputs'][0].reshape(4, 8, 768)
    d['x'] = np.roll(d['x'].reshape(4, 8, 768), 3, axis=1).reshape(SHAPE)
    d['names'] = np.array(['placement', 'row'])
    d['predicted'] = np.stack([np.roll(y, 3, axis=1), y]).reshape(2, 32, 768)
    return d


def capture(path, root, equal=False, move=False):
    d, plan = (variance(), VAR_PLAN) if equal else (design(), PLAN)
    if move:
        d, plan = relocated(), MOVE_PLAN
    require(not path.exists() and fingerprint(d) == plan, 'existing file or changed plan')
    a = replay_module(root)
    folder = a.ROOT/'aneforge/kernels'/NAME
    for file, digest in [('hwx/model.hwx', HWX), ('fixture.npz', FIXTURE)]:
        require(sha256((folder/file).read_bytes()).hexdigest() == digest, file)
    require((folder/'weights.bin').read_bytes()[128:130] == b'\xa8\x00', 'epsilon')
    pair = []
    with (Path.home()/'ane.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with closing(a.Backend()) as backend:
            k = backend.program(NAME)
            b, r = k.buffers, k.request
            request = bytes(r)
            require(set(b) == {0, 2, 4, 5, 6, 7} and not k.scratch and
                    [(p['bank'], p['shape']) for p in [*k.inputs, k.output]] ==
                    [(4, SHAPE), (7, GAIN), (5, SHAPE), (6, SHAPE)] and
                    (r.tsk_size, r.td_size, r.td_count, r.btsp_handle, r.pad) ==
                    (32768, 504, 12, k.bootstrap.handle, 0) and
                    list(r.handles) == [b[i].handle if i in b else 0 for i in range(32)], 'geometry')

            def check():
                require(bytes(r) == request and sha256(b[0].map[:32768]+b[2].map[:]+
                        k.bootstrap.map[:504]).hexdigest() == PAYLOAD, 'command changed')

            check()
            with np.load(folder/'fixture.npz') as f:
                actual = k(f['input00'], f['input01'], f['input02'])
                require(actual.astype('<f2').tobytes() == f['output'].tobytes(), 'fixture')
            inputs = {4: d['x'].tobytes(), 7: d['gain'].tobytes(), 5: d['grad'].tobytes()}
            for fill in META['fills']:
                for bank, raw in inputs.items():
                    b[bank].write(raw)
                b[6].write(bytes([fill])*b[6].size)
                check()
                require(a.ioctl(backend.fd, a.SUBMIT, r) == 0, 'submit')
                check()
                require(all(b[i].map[:len(raw)] == raw for i, raw in inputs.items()), 'input changed')
                y = np.frombuffer(b[6].map[:], '<f2').reshape(SHAPE)
                require(np.isfinite(y).all() and np.all(y*d['grad'] > 0), 'invalid response')
                pair.append(y)
    require(pair[0].tobytes() == pair[1].tobytes(), 'dual fill')
    with path.open('xb') as stream:
        np.savez_compressed(stream, **META, **d, outputs=np.stack(pair))


def verify(data, equal=False, move=False):
    d, plan, digest = (variance(), VAR_PLAN, VAR_OUTPUT) if equal else (design(), PLAN, OUTPUT)
    if move:
        d, plan, digest = relocated(), MOVE_PLAN, MOVE_OUTPUT
    require(fingerprint(d) == plan, 'changed plan')
    for key, value in {**META, **d}.items():
        expected, actual = np.asarray(value), data[key]
        require(actual.shape == expected.shape and actual.dtype == expected.dtype and
                actual.tobytes() == expected.tobytes(), key)
    pair = data['outputs']
    require(pair.shape == (2, *SHAPE) and pair.dtype == '<f2' and
            pair[0].tobytes() == pair[1].tobytes() and
            sha256(pair[0].tobytes()).hexdigest() == digest, 'output or dual fill')
    if equal or move:
        s = (pair[0]*d['grad']).reshape(32, 768)
        require(np.all(s == s[:, :1]) and np.isfinite(s).all() and np.all(s > 0), 'scale consistency')
        errors = (d['predicted'] != pair[0].reshape(32, 768)).sum((1, 2))
        return dict(words=s.size, scale_bits=s[:, 0].view('<u2').reshape(4, 8).tolist(),
                    errors=dict(zip(d['names'].tolist(), errors.tolist())))
    scales = (pair[0]*d['grad']).reshape(2, 16, 768)
    require(np.all(scales == scales[:1, :, :1]) and np.isfinite(scales).all()
            and np.all(scales > 0), 'scale consistency')
    errors = (d['predicted'].view('<u2') != pair[0].reshape(32, 768).view('<u2')).sum((1, 2))
    return dict(words=pair[0].size, scale_bits=scales[0, :, 0].view('<u2').tolist(),
                errors=dict(zip(d['names'].tolist(), errors.tolist())))


def forward(equal=False):
    from silicon.whisper_center import scale
    archive = 'm1_layernorm_variance.npz' if equal else 'm1_layernorm_dx.npz'
    with np.load(Path(__file__).with_name(archive)) as d:
        verify(d, equal=equal)
        x, gain = d['x'], d['gain']
        grad = d['grad'].reshape(32, 768)
        scales = np.concatenate([d['outputs'][:1].reshape(1, 32, 768), d['predicted']])*grad
        names = np.concatenate([['backward'], d['names']])
    y = scale(x.reshape(32, 768).astype('d'), scales.astype('d')).view('<f2') + np.float16(0)
    return dict(x=x, gain=gain, bias=np.zeros_like(gain), names=names, predicted=y)


def aligned_errors(rows):
    # Convert 24 cycles of eight quartets into eight runs of 24 quartets.
    groups = rows.reshape(4, 8, 768)
    cycling = groups[:, 2:5].reshape(4, 3, 24, 8, 4)
    aligned = cycling.swapaxes(2, 3).reshape(4, 3, 768)
    return (aligned.view('<u2') != groups[:, 5:].view('<u2')).sum(2)


def compare(d, pair, equal=False):
    require(pair.shape == (2, *SHAPE) and pair.dtype == '<f2' and np.isfinite(pair).all()
            and pair[0].tobytes() == pair[1].tobytes(), 'dual fill')
    actual = pair[0].reshape(32, 768)
    wrong = d['predicted'].view('<u2') != actual.view('<u2')
    extra = {}
    if equal:
        require(not aligned_errors(d['x']).any(), 'unmatched input permutations')
        extra['aligned_differences'] = aligned_errors(actual).tolist()
    return dict(**extra, words=actual.size, errors=dict(zip(d['names'].tolist(), wrong.sum((1, 2)).tolist())),
                transfer_errors=np.flatnonzero(wrong[0].any(1)).tolist(),
                first_bits=actual[:, 0].view('<u2').tolist())


if __name__ == '__main__':
    with np.load(Path(__file__).with_name('m1_layernorm_dx.npz')) as data:
        print(verify(data))
    for name in ('variance', 'relocated'):
        with np.load(Path(__file__).with_name(f'm1_layernorm_{name}.npz')) as data:
            print(name, verify(data, equal=name == 'variance', move=name == 'relocated'))
