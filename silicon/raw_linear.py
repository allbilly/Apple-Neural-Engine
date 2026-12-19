"""Exercise prefix saturation and product/output rounding before host rescaling."""
import argparse
import ctypes
from pathlib import Path
import numpy as np
from verify_asahi import compare, run

parser = argparse.ArgumentParser()
parser.add_argument('library', type=Path)
parser.add_argument('--capture', type=Path)
args = parser.parse_args()
if args.capture:
    if b'apple,t8103\0' not in Path('/proc/device-tree/compatible').read_bytes():
        raise RuntimeError('base M1 required')
    w = np.zeros((192, 192), 'e')
    for i in range(32):
        w[2*i, i:i+3] = [16384, 16384, -16384]
        w[2*i+1, i:i+3] = [16384, -16384, 16384]
    w[64:72, 0] = [2**-24, 2**-17, 2**-16, 2**-15, 2**-14, 32752, 32768, 65504]
    w[72:74, :2] = [[1, 2**-11], [-1, -2**-11]]
    rng = np.random.default_rng(129)
    w[74:] = rng.uniform(-1, 1, w[74:].shape)
    x = rng.uniform(-1, 1, (16, 192)).astype('e')
    x[:6] = np.array([1, -1, 2**-16, 2**-14, 256, 0], 'e')[:, None]
else:
    with np.load(Path(__file__).with_name('m1_raw.npz')) as data:
        x, w, expected = data['x'], data['w'], data['y']
y = run(ctypes.CDLL(str(args.library.resolve())), w, x, raw=True)
print('prefixes vs cancellation:', y[0, :6], 'boundary:', y[0, 64:74])
if args.capture:
    with args.capture.open('xb') as f:
        np.savez_compressed(f, x=x, w=w, y=y)
else:
    bad = np.argwhere(y.view('H') != expected.view('H'))
    print(compare(y, expected))
    print('raw FP16 mismatches:', len(bad), '/', y.size)
    for i, j in bad[:6]:
        print(i, j, y[i,j], expected[i,j])
    if len(bad):
        raise SystemExit(1)
