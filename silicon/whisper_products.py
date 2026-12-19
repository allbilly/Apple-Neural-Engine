"""Discriminating synthetic products using the archived base encoder gains."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np

from silicon.m1_elementwise import SOURCE, capture_fills
from silicon.sum32 import MODULE, REV, replay_module
from silicon.whisper_scratch import PROFILES, digest, require


def vectors():
    with np.load(Path(__file__).with_name('m1_whisper_base_scratch.npz')) as data:
        affine = data['affine']
    require(digest(affine.tobytes()) == PROFILES['base']['affine'], 'base affine')
    bias, gain = affine.view('<f2').reshape(2, -1).astype('d')
    # Choose synthetic pre-affine values near cancellation. Only the exact
    # FP16 difference and the gain are submitted to the multiply example.
    bits = (-bias).astype('<f2').view('<u2').astype(int)[:, None] + np.arange(-512, 513)
    x = bits.astype('<u2').view('<f2').astype('d')
    delta = x+bias[:, None]
    product = delta*gain[:, None]
    units = abs(product)*2**24
    direct = np.floor(units+.5)
    step = np.exp2(np.frexp(units)[1]-11)
    extended = np.floor(np.floor(units/step+.5)*step+.5)
    i, j = np.where((units > 1) & (units < 1023) & (direct != extended)
                    & (delta == delta.astype('<f2').astype('d')))
    # Round-robin across channels before taking more examples of the same gain.
    order = sorted(range(len(i)), key=lambda k: np.count_nonzero(i[:k] == i[k]))[:64]
    i, j = i[order], j[order]
    require(len(i) == 64, 'insufficient discriminators')
    sign = np.signbit(product[i, j]).astype('<u2') << 15
    return dict(channel=i.astype('<u2'), synthetic_x=bits[i, j].astype('<u2'),
                lhs=delta[i, j].astype('<f2').view('<u2'), rhs=gain[i].astype('<f2').view('<u2'),
                direct=direct[i, j].astype('<u2') | sign,
                extended=extended[i, j].astype('<u2') | sign)


def verify(data):
    rows = vectors()
    for key, expected in rows.items():
        require(data[key].dtype == expected.dtype and np.array_equal(data[key], expected), key)
    require(str(data['module']) == MODULE and str(data['revision']) == REV and
            str(data['script']) == SOURCE and np.array_equal(data['fills'], [85, 170]), 'provenance')
    require(str(data['command']) == '6c8a659129a5e9d2b4750accff52b5ede472d971d3673f93bd0710303ecf48bf',
            'multiply command')
    pair = data['outputs']
    require(pair.dtype == '<u2' and pair.shape == (2, 64) and np.array_equal(*pair), 'fills')
    return dict(command=str(data['command']), channels=len(np.unique(rows['channel'])),
                negative=int((rows['lhs'] >= 0x8000).sum()),
                direct_matches=int((pair[0] == rows['direct']).sum()),
                extended_matches=int((pair[0] == rows['extended']).sum()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--capture', type=Path)
    args = parser.parse_args()
    if args.capture:
        require(not args.path.exists(), 'existing capture')
        root = args.capture.resolve()
        replay_module(root)
        rows = vectors()
        with (Path.home()/'ane.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            pair, command = capture_fills(root/'examples/elementwise.py', 'mul',
                                          rows['lhs'], rows['rhs'])
        with args.path.open('xb') as f:
            np.savez_compressed(f, **rows, outputs=pair, command=command, module=MODULE,
                                revision=REV, script=SOURCE, fills=[85, 170])
    with np.load(args.path) as data:
        print(json.dumps(verify(data)))
