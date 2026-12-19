"""Capture or replay FreeANE outputs. No capture is overwritten."""
import argparse
import ctypes as c
import json
import time
from pathlib import Path

import numpy as np


def compare(actual, expected):
    """ULP distance in the buffer's own format; keep signed-zero mismatches."""
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    kind = {2: 'H', 4: 'I'}[actual.itemsize]
    sign = 1 << (8*actual.itemsize-1)
    a, b = actual.view(kind), expected.view(kind)
    finite = np.isfinite(actual) & np.isfinite(expected)
    mismatch = a != b

    def ordered(values):
        v = values[finite].astype(np.int64)
        return np.where(v & sign, -1-(v & (sign-1)), v)

    return dict(mismatches=int(mismatch.sum()),
                special=int(np.count_nonzero(mismatch & ~finite)),
                max_ulp=int(np.abs(ordered(a)-ordered(b)).max(initial=0)))


def cases():
    rng = np.random.default_rng(42)
    for k, m in [(192, 33), (768, 1), (1024, 1), (4096, 1)]:
        w = rng.uniform(-1, 1, (192, k)).astype('e')
        w[:8] = 0
        for i, values in enumerate(([4096, 1, -4096], [4096, -4096, 1],
                                    [16384, -16384], [1, 2**-11], [-1, -2**-11],
                                    [2**-16], [2**-17], [2**-24])):
            w[i, :len(values)] = values
        x = rng.uniform(-1, 1, (m, k)).astype('f')
        x[0] = 1
        x[:, 0] = 1
        x *= np.exp2(np.arange(m) % 11 - 5)[:, None]
        yield f'k{k}', w, x
    x = np.zeros((3, 1056), 'f')
    x[0, :1025] = [4096] + [1]*1024
    x[1, :48] = [4096, -4096, 1]*16
    x[2, :48] = [4096, 1, -4096]*16
    yield 'issue2', np.ones((192, 1056), 'e'), x


def run(lib, w, x, raw=False):
    ptr, integer = c.c_void_p, c.c_int

    def api(name, result, *args):
        fn = getattr(lib, 'freeane_' + name)
        fn.argtypes, fn.restype = args, result
        return fn

    n, k = w.shape
    m = len(x)
    dtype = 'e' if raw else 'f'
    assert x.shape == (m, k) and x.dtype == dtype and w.dtype == 'e'
    assert w.flags.c_contiguous and x.flags.c_contiguous
    d = api('open', ptr)()
    if not d:
        raise RuntimeError('open failed')
    p = None
    try:
        p = api('prepare', ptr, ptr, integer, integer, ptr)(d, n, k, w.ctypes.data)
        if not p:
            raise RuntimeError('prepare failed')
        results = []
        for _ in range(2):
            y = np.full((m, n), np.nan, dtype)
            name = 'probe' if raw else 'run'
            if not api(name, integer, ptr, integer, ptr, ptr)(p, m, x.ctypes.data, y.ctypes.data):
                raise RuntimeError('submission failed')
            assert not np.isnan(y).any() and (raw or np.isfinite(y).all())
            results.append(y)
        assert api('submissions', c.c_uint64, ptr)(d) == 2*((m+31)//32)
        assert results[0].tobytes() == results[1].tobytes()
        return results[0]
    finally:
        if p:
            api('weight_free', None, ptr)(p)
        api('close', None, ptr)(d)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('library', type=Path)
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--vectors', type=Path, default=Path(__file__).with_name('m1_h13.npz'))
    args = parser.parse_args()
    lib = c.CDLL(str(args.library.resolve()))
    data = {} if args.capture else dict(np.load(args.vectors, allow_pickle=False))
    if args.capture and b'apple,t8103\0' not in Path('/proc/device-tree/compatible').read_bytes():
        raise RuntimeError('expected base M1')
    inputs = cases() if args.capture else (
        (key[:-2], data[key], data[key[:-2]+'_x']) for key in data if key.endswith('_w'))
    total = errors = 0
    for name, w, x in inputs:
        start = time.monotonic()
        y = run(lib, w, x)
        if name == 'issue2':
            assert (y == np.array([5120, 16, 16])[:, None]).all()
        if args.capture:
            data.update({name+'_w': w, name+'_x': x, name+'_y': y})
        expected = data[name+'_y']
        assert expected.shape == y.shape and expected.dtype == y.dtype
        metrics = compare(y, expected)
        print(json.dumps(dict(case=name, outputs=y.size, **metrics,
                              seconds=round(time.monotonic()-start, 4))), flush=True)
        total += y.size
        errors += metrics['mismatches']
    if not total or errors:
        raise SystemExit(f'{errors} mismatches / {total}')
    if args.capture:
        with args.capture.open('xb') as f:
            np.savez_compressed(f, **data)
    print(f'{total} exact, repeated twice')


if __name__ == '__main__':
    main()
