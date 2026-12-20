"""Inventory IOReport or capture warmed Core ML projections on a physical M1."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import platform
import time

CASES = ((60,), (63,), (64,), (65,), (68,), (72,), (64, 8), (36, 36), (18,) * 4)
K = 4096


def inputs():
    import numpy as np
    rng = np.random.default_rng(8103)
    w = rng.integers(0, 2, (72 * 128, K), dtype=np.int8) * 2 - 1
    x = np.zeros((1, 32, K), np.float16)
    for row in x[0]:
        row[rng.choice(K, 31, replace=False)] = 1
    return x, w


def tiles(w, sizes):
    start = 0
    for size in sizes:
        stop = start + size * 128
        yield w[start:stop]
        start = stop


def model(weight, *, export_only=False):
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 32, K), dtype=types.fp16)],
                opset_version=ct.target.iOS16)
    def projection(x):
        return mb.linear(x=x, weight=weight.astype('float16'), name='projection')

    return ct.convert(projection, convert_to='mlprogram',
                      skip_model_load=export_only,
                      minimum_deployment_target=ct.target.macOS13,
                      compute_units=ct.ComputeUnit.CPU_AND_NE)


def capture(lib, directory, sizes, x, w, repeats):
    import numpy as np
    models = [model(tile) for tile in tiles(w, sizes)]

    def predict():
        return [next(iter(m.predict({'x': x}).values())) for m in models]

    expected = x.astype('float32') @ w[:sum(sizes)*128].astype('float32').T
    for _ in range(4):
        np.testing.assert_array_equal(np.concatenate(predict(), axis=-1), expected)
    name = '+'.join(map(str, sizes))
    elapsed = {}
    for phase in ('active', 'idle'):
        if not lib.h13_begin():
            raise RuntimeError('IOReport subscription or first sample failed')
        start = time.monotonic_ns()
        if phase == 'active':
            for _ in range(repeats):
                result = predict()
        else:
            time.sleep(elapsed['active'] / 1e9)
        elapsed[phase] = time.monotonic_ns() - start
        if not lib.h13_end(os.fsencode(directory / f'{name}-{phase}.plist')):
            raise RuntimeError('IOReport delta empty or could not save it')
    np.testing.assert_array_equal(np.concatenate(result, axis=-1), expected)
    return dict(logical_mib=sizes, repeats=repeats, elapsed_ns=elapsed,
                placement_verified=False, physical_tiling_verified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    lib = ctypes.CDLL(str(args.library.resolve()))
    lib.h13_inventory.argtypes = lib.h13_end.argtypes = [ctypes.c_char_p]
    lib.h13_begin.argtypes = []
    args.output.mkdir(parents=True)
    count = lib.h13_inventory(os.fsencode(args.output / 'channels.plist'))
    if count < 0:
        raise RuntimeError('IOReport channel inventory failed')
    print(f'{count} candidate channels; inspect channels.plist for ANE coverage')
    if not args.capture:
        return
    if not count:
        raise RuntimeError('no candidate channels')
    x, weights = inputs()
    for sizes in CASES:
        row = capture(lib, args.output, sizes, x, weights, 32)
        row['macos'] = platform.mac_ver()[0]
        with (args.output / 'runs.jsonl').open('a') as stream:
            print(json.dumps(row), file=stream)


if __name__ == '__main__':
    main()
