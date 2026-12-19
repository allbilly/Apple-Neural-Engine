"""Asahi only: replay two reviewed single-task examples with new input bytes."""
import argparse
import hashlib
import os
from pathlib import Path
import runpy

import numpy as np

hashes = {
    'relu': 'c0c299321ce8157b799a32090692180991fdff6c123011d3e4f60a5322905da3',
    'sigmoid': '7b8a07d3930ffaeb595d93ddfe12e7eabded8f2b41ba7ccab7358c7e2f7418cd',
}


def capture_pair(name, examples, bits):
    script = examples/f'{name}.py'
    if hashlib.sha256(script.read_bytes()).hexdigest() != hashes[name]:
        raise RuntimeError(f'Unreviewed descriptor source: {script}')
    task = runpy.run_path(str(script))
    width = task['W']
    descriptor = task['BTSP_BUF']
    if width != 77 or len(descriptor) != 0x4000:
        raise ValueError('unexpected activation layout')
    fd = os.open('/dev/accel/accel0', os.O_RDWR)
    try:
        (out, dst), (src, inp), (boot, cmd) = [task['allocate_buffer'](fd, 0x4000) for _ in range(3)]
        cmd[:len(descriptor)] = descriptor
        results = []
        for poison in (0x55, 0xaa):
            y = np.empty_like(bits)
            for i in range(0, len(bits), width):
                chunk = bits[i:i+width]
                inp[:2*width] = chunk.tobytes().ljust(2*width, b'\0')
                dst[:2*width] = bytes([poison])*(2*width)
                task['submit_task'](fd, 0x274, 1, 0x274, [boot, 0, 0, 0, out, src, 0]+[0]*25, boot)
                y[i:i+width] = np.frombuffer(dst, 'H', len(chunk))
            results.append(y)
        return results
    finally:
        os.close(fd)


def capture(name, examples, bits):
    results = capture_pair(name, examples, bits)
    if not np.array_equal(*results):
        raise ValueError('incomplete writes or nondeterministic output')
    return results[0]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--examples', type=Path, default=Path.home()/'ane/examples')
    args = parser.parse_args()
    if b'apple,t8103\0' not in Path('/proc/device-tree/compatible').read_bytes():
        raise RuntimeError('base M1 required')
    tables = dict(x=np.arange(65536, dtype='H'))
    for name in hashes:
        y = tables[name] = capture(name, args.examples, tables['x'])
        with np.load(Path(__file__).parent/'vectors'/f'act_{name}.npz') as ref:
            assert np.array_equal(tables['x'], ref['x'])
            print(name, 'vs M2 standalone mismatches:', np.count_nonzero(y != ref['standalone']))
    with args.output.open('xb') as f:
        np.savez_compressed(f, **tables)
