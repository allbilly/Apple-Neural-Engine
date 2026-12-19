"""Base M1 controls using the existing 64-channel elementwise examples."""
import argparse
import contextlib
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np

from silicon.activation_probe import X, control, diff, reference

SOURCE = 'f6c79429f624141cf1b2ee734a5e3c52081cb635f947bbc9f36030b52b07bd87'


def square_model(bits):
    """Observed M1 PE square: round magnitude before denormalizing."""
    with np.errstate(all='ignore'):
        x = bits.view('<f2').astype('d')
        fraction, exponent = np.frexp(x*x)
        y = np.ldexp(np.floor(fraction*2048 + .5), exponent-11)
        subnormal = np.floor(y*2**24 + .5)*2**-24
        y = np.where(y < 2**-14, subnormal, y)
        return np.where(np.isfinite(x), y, np.inf).astype('<f2').view('<u2')


def capture_fills(script, mode, lhs, rhs):
    if any(a.dtype != X.dtype or a.shape != lhs.shape for a in (lhs, rhs)) or (
            lhs.ndim != 1 or not len(lhs) or len(lhs) % 64):
        raise ValueError('expected matching full 64-channel raw FP16 batches')
    if hashlib.sha256(script.read_bytes()).hexdigest() != SOURCE or mode not in ('mul', 'sq'):
        raise ValueError('unreviewed elementwise example')
    with patch('sys.argv', [str(script), mode]), contextlib.redirect_stdout(io.StringIO()):
        task = runpy.run_path(str(script))
    if task['ret'] or not np.array_equal(task['output'], task['expected']):
        raise RuntimeError('example failed')
    fd = os.open('/dev/accel/accel0', os.O_RDWR)
    try:
        (out, dest), (a, left), (b, right), (boot, cmd) = [
            task['allocate_buffer'](fd, 0x4000) for _ in range(4)]
        cmd[:] = task['BTSP_BUF']
        results = []
        for fill in (0x55, 0xaa):
            y = np.empty_like(lhs)
            for i in range(0, len(lhs), 64):
                for buf, values in ((left, lhs), (right, rhs)):
                    buf[:] = bytes(len(buf))
                    np.frombuffer(buf, '<u2', 2048)[::32] = values[i:i+64]
                dest[:] = bytes([fill]) * len(dest)
                if task['submit_task'](fd, 0x274, 1, 0x274, [boot, 0, 0, 0, out, a, b] + [0]*25, boot):
                    raise RuntimeError('submission failed')
                if cmd[:] != task['BTSP_BUF']:
                    raise RuntimeError('bootstrap changed')
                y[i:i+64] = np.frombuffer(dest, '<u2', 2048)[::32]
            results.append(y)
        if not np.array_equal(*results):
            raise RuntimeError('destination fills disagree')
        return np.stack(results), hashlib.sha256(cmd[:628]).hexdigest()
    finally:
        os.close(fd)


def capture(script, mode, rhs):
    return capture_fills(script, mode, X, rhs)[0][0]


def compare(data):
    if not np.array_equal(data['x'], X):
        raise ValueError('unexpected inputs')
    with np.errstate(all='ignore'):
        x = X.view('<f2').astype('d')
        square = (x*x).astype('<f2').view('<u2')
        silu = (x*control('sigmoid').view('<f2')).astype('<f2').view('<u2')
    return dict(sq_vs_model=diff(data['sq'], square_model(X)),
                mul_vs_half=diff(data['mul'], square), sq_vs_half=diff(data['sq'], square),
                sq_vs_mul=diff(data['sq'], data['mul']),
                composed_vs_half=diff(data['composed'], silu),
                composed_vs_m2_silu=diff(data['composed'], reference('silu')['standalone']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    if args.capture:
        if args.path.exists() or b'apple,t8103\0' not in Path('/proc/device-tree/compatible').read_bytes():
            raise RuntimeError('need new output path and base M1')
        script = Path.home() / 'ane/examples/elementwise.py'
        with (Path.home() / 'ane.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            arrays = dict(x=X, mul=capture(script, 'mul', X),
                          sq=capture(script, 'sq', np.zeros_like(X)),
                          composed=capture(script, 'mul', control('sigmoid')))
        with args.path.open('xb') as stream:
            np.savez_compressed(stream, **arrays)
    with np.load(args.path, allow_pickle=False) as data:
        print(json.dumps(compare(data)))
