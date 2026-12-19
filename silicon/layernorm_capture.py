"""Guarded T8103 replay of the fixed GPT-2 nonzero-mean LayerNorm design."""
import argparse
from contextlib import closing
import fcntl
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from silicon.layernorm_design import COUNT, NAME, TEXT, GRAPHS, checked, design, readout, report
from silicon.gpt2_scratch import require
from silicon.sum32 import MODULE, REV, replay_module
from silicon.whisper_center import half, neighbors, scale


FIXTURE = 'cc2d81f330b2981136a9b83727ccc936a72cc47e8a81e1895dcd848cd888fb0f'
BASELINE = 'dcb7ed54d0dd15956236f27e86af86432441f2d36a836b5233ed7ec87cd91560'
BOOT = '34bc9f1a63d6336e59352e50f87cd35291e3d4ff2f9a8b17f6dae7b6a682176f'
CONSTANTS = '4fe7b59af6de3b665b67788cc2f99892ab827efae3a467342b3bb4e3bc8e5bfe'
INPUT = 'ef6fd12979e2fbbdd897f6d536bd590c82db0f0537a6b630a09c3ae4406bb6e9'
OUTPUT = 'c216554b6060d26747bf2537d085267f0d8f4fcd05ab81482aa46e06969e5892'
META = dict(revision=REV, module=MODULE, hwx=GRAPHS[NAME], text=TEXT, bootstrap=BOOT,
            constants=CONSTANTS, fixture=FIXTURE, baseline=BASELINE)


def probe(swaps, sparse=False, matched=False, affine=None):
    if affine:
        from silicon import layernorm_affine
        require(not swaps and not sparse and not matched, 'conflicting designs')
        data = layernorm_affine.design(affine)
        require(layernorm_affine.fingerprint(data) == layernorm_affine.PLANS[affine],
                'affine plan changed')
        return data
    if matched:
        from silicon import layernorm_dx
        require(not swaps and not sparse, 'conflicting designs')
        if matched == 'witness':
            from silicon import layernorm_witness as w
            data = w.design()
            require(layernorm_dx.fingerprint(data) == w.PLAN, 'witness plan changed')
            return data
        equal = matched == 'variance'
        data = layernorm_dx.forward(equal)
        plan = layernorm_dx.EQUAL_PLAN if equal else layernorm_dx.FORWARD_PLAN
        require(layernorm_dx.fingerprint(data) == plan, 'forward plan changed')
        return data
    require(not (swaps and sparse), 'conflicting designs')
    if sparse:
        from silicon import layernorm_sparse
        generate, plan, _ = layernorm_sparse.PROBES[sparse]
        data = generate()
        require(layernorm_sparse.fingerprint(data) == plan, 'sparse plan changed')
    elif swaps:
        from silicon import layernorm_swaps
        data = layernorm_swaps.design()
        require(layernorm_swaps.fingerprint(data) == layernorm_swaps.PLAN, 'swap plan changed')
    else:
        data = design()
        require(report(data)['input_sha256'] == INPUT, 'probe changed')
    require(np.all(data['gain'] == 1) and np.all(data['bias'] == 0), 'affine changed')
    return data


def capture(path, root, swaps=False, sparse=False, matched=False, affine=None):
    require(not path.exists(), 'existing capture')
    a = replay_module(root)
    folder = a.ROOT/'aneforge/kernels'/NAME
    checked(folder/'hwx/model.hwx', GRAPHS[NAME])
    checked(folder/'fixture.npz', FIXTURE)
    data = probe(swaps, sparse, matched, affine)
    with (Path.home()/'ane.lock').open('a') as lock, np.load(folder/'fixture.npz') as fixture:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with closing(a.Backend()) as backend:
            k = backend.program(NAME)
            b = k.buffers
            request = bytes(k.request)
            require(set(b) == {0, 2, 4, 5, 6, 7} and not k.scratch and
                    [p['bank'] for p in [*k.inputs, k.output]] == [7, 5, 4, 6]
                    and k.output['shape'] == data['x'].shape, 'unexpected geometry')
            require((k.request.tsk_size, k.request.td_size, k.request.td_count,
                     k.request.btsp_handle, k.request.pad) == (32768, 504, 8, k.bootstrap.handle, 0)
                    and list(k.request.handles) == [b[i].handle if i in b else 0 for i in range(32)],
                    'unexpected request')

            def unchanged():
                require(bytes(k.request) == request, 'request changed')
                for buf, size, digest in [(b[0], 32768, TEXT), (b[2], 16384, CONSTANTS),
                                          (k.bootstrap, 504, BOOT)]:
                    require(sha256(buf.map[:size]).hexdigest() == digest, 'payload changed')

            unchanged()
            actual = k(*(fixture[f'input{i:02d}'] for i in range(3))).astype('<f2')
            require(actual.tobytes() == fixture['output'].tobytes() and
                    sha256(actual.tobytes()).hexdigest() == BASELINE, 'fixture mismatch')
            unchanged()
            out = b[k.output['bank']]
            pair = []
            for fill in (85, 170):
                for port, key in zip(k.inputs, ('x', 'gain', 'bias'), strict=True):
                    x = data[key]
                    require(x.shape == port['shape'] and x.dtype == '<f2' and
                            np.isfinite(x).all(), 'invalid port')
                    b[port['bank']].write(x.tobytes())
                out.write(bytes([fill])*out.size)
                unchanged()
                require(a.ioctl(backend.fd, a.SUBMIT, k.request) == 0, 'submission failed')
                unchanged()
                for port, key in zip(k.inputs, ('x', 'gain', 'bias'), strict=True):
                    require(b[port['bank']].map[:data[key].nbytes] == data[key].tobytes(), 'input changed')
                y = np.frombuffer(out.map, '<f2', count=32*768).copy().reshape(data['x'].shape)
                require(np.isfinite(y).all(), 'nonfinite output')
                pair.append(y)
    require(pair[0].tobytes() == pair[1].tobytes(), 'dual fill')
    extra = {}
    if affine:
        from silicon import layernorm_affine
        extra['plan_sha256'] = layernorm_affine.PLANS[affine]
    with path.open('xb') as f:
        np.savez_compressed(f, **META, **extra, **data, fills=[85, 170], outputs=np.stack(pair))


def cross_check(x, y, measured):
    """Infer a scale from two channels outside the ladder, then check the rest."""
    rows = x.reshape(32, 768).astype('d')
    target = y.reshape(32, 768).view('<u2')
    centers = rows[np.arange(32), measured, None]
    centered = half(rows-centers)
    gains = neighbors(1/rows.std(1, keepdims=True), 8)
    calibration = slice(COUNT, COUNT+2)
    candidates = scale(centered[:, calibration, None], gains[:, None, :])
    fits = np.all(candidates == target[:, calibration, None], axis=1)
    require(np.all(fits.sum(1) == 1), 'missing or ambiguous fitted scale')
    gain = gains[fits][:, None]
    return dict(gain_bits=gain.astype('<f2').view('<u2').ravel().tolist(),
                extended_mismatches=int((scale(centered, gain) != target).sum()),
                direct_mismatches=int((scale(centered, gain, False) != target).sum()),
                remaining_words=target[:, COUNT+2:].size)


def verify(data, swaps=False, sparse=False, matched=False, affine=None):
    if affine:
        from silicon import layernorm_affine
        require(not swaps and not sparse and not matched, 'conflicting designs')
        return layernorm_affine.verify_capture(data, split=affine)
    require(all(str(data[key]) == value for key, value in META.items())
            and np.array_equal(data['fills'], [85, 170]), 'provenance')
    expected = probe(swaps, sparse, matched)
    for key, value in expected.items():
        require(data[key].dtype == value.dtype and data[key].shape == value.shape
                and data[key].tobytes() == value.tobytes(), key)
    pair = data['outputs']
    digest = sha256(pair[0].tobytes()).hexdigest()
    if matched:
        from silicon import layernorm_dx
        if matched == 'witness':
            from silicon import layernorm_witness as w
            require(digest == w.OUTPUT, 'unexpected witness output')
            return w.compare(expected, pair)
        equal = matched == 'variance'
        wanted = layernorm_dx.EQUAL_OUTPUT if equal else layernorm_dx.FORWARD_OUTPUT
        require(digest == wanted, 'unexpected matched output')
        return layernorm_dx.compare(expected, pair, equal)
    if sparse:
        from silicon import layernorm_sparse
        result = layernorm_sparse.analyze(expected, pair)
        wanted = layernorm_sparse.PROBES[sparse][2]
        require(digest == wanted, 'unexpected sparse output')
        return dict(output_sha256=digest, words=pair[0].size, **result)
    measured = readout(pair)
    if swaps:
        from silicon.layernorm_swaps import analyze, OUTPUT as swap_output
        require(digest == swap_output, 'unexpected swap output')
        return dict(output_sha256=digest, words=pair[0].size, measured=measured.tolist(),
                    reconstruction=cross_check(expected['x'], pair[0], measured),
                    **analyze(expected, measured, pair[0]))
    require(digest == OUTPUT, 'unexpected hardware output')
    scores = dict(zip(expected['names'].tolist(),
                      (expected['zero_channels'] == measured).sum(1).tolist()))
    return dict(output_sha256=digest, words=pair[0].size,
                reconstruction=cross_check(expected['x'], pair[0], measured),
                measured=measured.tolist(), matches=scores,
                exact=[name for name, count in scores.items() if count == 32])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--capture', type=Path)
    from silicon.layernorm_sparse import PROBES
    parser.add_argument('--sparse', choices=PROBES)
    match = parser.add_mutually_exclusive_group()
    match.add_argument('--matched', action='store_true')
    match.add_argument('--equal-variance', dest='matched', action='store_const', const='variance')
    match.add_argument('--witness', dest='matched', action='store_const', const='witness')
    parser.add_argument('--affine', choices=('discovery', 'holdout'))
    parser.add_argument('--swaps', action='store_true', help='use the pinned single-swap design')
    args = parser.parse_args()
    if args.capture:
        capture(args.path, args.capture.resolve(), args.swaps, args.sparse, args.matched, args.affine)
    with np.load(args.path) as data:
        print(json.dumps(verify(data, args.swaps, args.sparse, args.matched, args.affine)))
