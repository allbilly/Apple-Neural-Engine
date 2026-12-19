"""Probe softmax output at a unit exponential using dyadic row sums."""
from contextlib import closing
import fcntl
from hashlib import sha256
from pathlib import Path

import numpy as np

from silicon.gpt2_epilogues import GRAPHS
from silicon.gpt2_scratch import require
from silicon.h13_lut import _mul_ext_away, h13_exp2, round_fp16_away
from silicon.sum32 import MODULE, REV, predict, replay_module

NAME = 'softmax_12_32_forward'
PLAN = 'fd920aa5a582804938aead91407d32f32452f84c068918844142b7ed014e9d37'
OUTPUT = '2b66e8c69cd6492c925502561d2f3115a43ca81cb923e0d01019ce63448bc17c'
SHAPE = (1, 12, 32, 32)
MASK = (1, 1, 32, 32)
META = dict(revision=REV, module=MODULE, hwx=GRAPHS[NAME], fills=[85, 170],
            fixture='cce481e06405cb573074287fd64dcf236ba7aa0c895d8c238a5adaa3755d0d6c',
            payload='e67d5d41b010a192f648aac7ac1ca322312ede92473279569143494e9f4c1075')


def design():
    # Duplicate 2^-8 for 2^-7: the nearest logit cannot reach -7 exactly.
    bits = np.array([1, 2, 3, 4, 5, 6, 7, 7, 8, 9, 10])
    powers = np.where(bits == 7, 8, bits)
    indices = np.r_[np.arange(1024), np.arange(0, 1024, 8)]
    present = (indices[:, None] & (1024 >> bits)) != 0
    factor = np.uint16(0x3dc5).view('<f2')
    x = np.full((1152, 32), -32., '<f2')
    x[:, 0] = 0
    x[:, 1:12] = np.where(present, -powers/float(factor), -32.)
    x[1024:, 16:] = x[1024:, :16]
    shifted = _mul_ext_away(x, factor)
    e = h13_exp2(shifted.view('<u2')).view('<f2')
    require(np.array_equal(e[:, 1:12], present*2.**-powers), 'dyadic exponential')
    sums = predict(e.T)
    expected = 1+indices/1024
    expected[1024:] *= 2
    require(np.array_equal(sums, expected) and np.array_equal(e.astype('d').sum(1), expected),
            'dyadic sums')
    exact = round_fp16_away(1/expected)
    predictions = _mul_ext_away(e, exact[:, None]).view('<u2')
    return dict(logits=(x*8).reshape(3, *SHAPE), mask=np.zeros(MASK, '<f2'),
                sums=sums, exp=e, predicted=predictions)


def fingerprint(d):
    return sha256(b''.join(v.tobytes() for v in d.values())).hexdigest()


def capture(path, root):
    d = design()
    require(not path.exists() and fingerprint(d) == PLAN, 'existing capture or changed plan')
    a = replay_module(root)
    folder = a.ROOT/'aneforge/kernels'/NAME
    for file, key in [('hwx/model.hwx', 'hwx'), ('fixture.npz', 'fixture')]:
        require(sha256((folder/file).read_bytes()).hexdigest() == META[key], key)
    rows = []
    with (Path.home()/'ane.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with closing(a.Backend()) as backend:
            k = backend.program(NAME)
            b, r = k.buffers, k.request
            request = bytes(r)
            require(set(b) == {0, 2, 4, 5, 6} and not k.scratch and
                    [(p['bank'], p['shape']) for p in [*k.inputs, k.output]] ==
                    [(5, SHAPE), (4, MASK), (6, SHAPE)] and
                    (r.tsk_size, r.td_size, r.td_count, r.btsp_handle, r.pad) ==
                    (32768, 504, 7, k.bootstrap.handle, 0) and
                    list(r.handles) == [b[i].handle if i in b else 0 for i in range(32)], 'geometry')

            def check():
                require(bytes(r) == request and sha256(b[0].map[:]+b[2].map[:]+
                        k.bootstrap.map[:]).hexdigest() == META['payload'], 'command changed')

            check()
            with np.load(folder/'fixture.npz') as f:
                require(k(f['input00'], f['input01']).astype('<f2').tobytes() ==
                        f['output'].tobytes(), 'fixture mismatch')
            for x in d['logits']:
                pair = []
                for fill in META['fills']:
                    b[5].write(x.tobytes())
                    b[4].write(d['mask'].tobytes())
                    out = b[6]
                    out.write(bytes([fill])*out.size)
                    check()
                    require(a.ioctl(backend.fd, a.SUBMIT, r) == 0, 'submit')
                    check()
                    require(b[5].map[:x.nbytes] == x.tobytes() and
                            b[4].map[:d['mask'].nbytes] == d['mask'].tobytes() and
                            out.map[x.nbytes:] == bytes([fill])*(out.size-x.nbytes), 'unexpected write')
                    y = np.frombuffer(out.map[:x.nbytes], '<u2').reshape(384, 32)
                    require(np.all(y <= 0x3c00) and np.all(y[:, 0] > 0), 'invalid output')
                    if not rows:
                        require(y[0, 0] == 0x3c00 and not y[0, 1:].any(), 'unit control')
                    pair.append(y)
                require(pair[0].tobytes() == pair[1].tobytes(), 'dual fill')
                rows.append(pair)
    with path.open('xb') as stream:
        np.savez_compressed(stream, **META, **d, outputs=np.stack(rows))


def verify(data):
    d = design()
    require(fingerprint(d) == PLAN, 'plan')
    for key, value in {**META, **d}.items():
        v = np.asarray(value)
        require(data[key].shape == v.shape and data[key].dtype == v.dtype and
                data[key].tobytes() == v.tobytes(), key)
    pair = data['outputs']
    require(pair.shape == (3, 2, 384, 32) and pair.dtype == '<u2' and
            np.array_equal(pair[:, 0], pair[:, 1]), 'dual fill')
    y = pair[:, 0].reshape(-1, 32)
    require(sha256(y.tobytes()).hexdigest() == OUTPUT, 'output hash')
    return y


def reciprocal(sums, table):
    require(sums.dtype == '<f2' and np.all((sums >= 1) & (sums <= 32)), 'sum domain')
    words = sums.view('<u2')
    return (table[words & 1023] - ((words >> 10)-15)*1024).view('<f2')


def replay(logits, table):
    x = _mul_ext_away(logits.reshape(-1, 32), np.float16(0.125))
    centered = round_fp16_away(x.astype('d')-x.max(1, keepdims=True))
    shifted = _mul_ext_away(centered, np.uint16(0x3dc5).view('<f2'))
    e = h13_exp2(shifted.view('<u2')).view('<f2')
    inv = reciprocal(predict(e.T), table)
    return _mul_ext_away(e, inv[:, None]).view('<u2')


def vectors(out=None):
    root = Path(__file__).parent
    with np.load(root/'m1_softmax_reciprocal.npz') as d:
        y = verify(d)
        table = y[:1024, 0].copy()
        x = d['logits'].reshape(-1, 32)
        misses = int(np.count_nonzero(d['predicted'] != y))
    with np.load(root/'m1_gpt2_epilogues.npz') as d:
        require(not d[NAME+'_x1'].any() and np.array_equal(d[NAME][0], d[NAME][1]), 'mask/fills')
        x = np.vstack([x, d[NAME+'_x0'].view('<f2').reshape(-1, 32)])
        y = np.vstack([y, d[NAME][0].reshape(-1, 32)])
    pred = replay(x, table)
    require(np.array_equal(y, pred), f'raw softmax mismatch: {np.count_nonzero(y != pred)}')
    if out:
        np.savetxt(out/'softmax_rcp.hex', table, fmt='%04x')
        np.savetxt(out/'softmax_raw.hex', np.column_stack([x.view('<u2').ravel(), y.ravel()]),
                   fmt='%04x%04x')
    return dict(rows=len(x), words=y.size, exact_reciprocal_word_errors=misses,
                table_sha256=sha256(table.tobytes()).hexdigest())


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--export', type=Path)
    print(vectors(p.parse_args().export))
