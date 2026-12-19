"""Offline GPT-2 LayerNorm discriminator design. No driver or submission path."""
import argparse
from hashlib import sha256
import importlib.util
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from silicon.gpt2_epilogues import GRAPHS, inputs
from silicon.gpt2_scratch import require
from silicon.whisper_accum import merge
from silicon.whisper_center import half
from silicon.whisper_mean import partials
from silicon.whisper_scaling import FACTORS, accumulate, before_merge


NAME = 'layernorm_32_768_forward'
TEXT = '9400e79d050d8a5d9252ae4415e264588172826b942b63dda2c750195571e471'
SMALL = 'a6b2e23f42f45d017205afc9a8667ae5aa71e0708bb35a12fe487b970b1fde45'
RADIUS = 32
COUNT = 2*RADIUS+1


def checked(path, digest):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == digest, str(path))
    return raw


def compare(root):
    decoder = root/'gpt2/hwx.py'
    checked(decoder, '122a3d28810ff76dbf33e4f9a219591fb8bfa5daeee0a9dbe39662bfec2cc22d')
    spec = importlib.util.spec_from_file_location('hwx', decoder)
    hwx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hwx)
    folder = root/'gpt2/training/aneforge/kernels'/NAME
    checked(folder/'model.mil', '79679066593903a26497e3dd21aa6b7bb67eba4032b53c396a25d2e8978fff0e')
    raw = checked(folder/'hwx/model.hwx', GRAPHS[NAME])
    container = hwx.parse_container(raw)
    seg, = [s for s in container['segments'] if s['name'] == '__TEXT']
    text = raw[seg['fileoff']:seg['fileoff']+seg['filesize']]
    thread = container['thread']
    require(sha256(text).hexdigest() == TEXT and
            (thread['td_size'], thread['td_count']) == (504, 8), 'GPT-2 descriptors')
    commands = checked(root/'whisper/build/pr3905-asahi-small-20261008/payloads/commands.bin', SMALL)
    gpt = hwx.parse_tasks(text, 504, 8)
    small = hwx.parse_tasks(commands, 504, 10015)

    def stage(tasks, indices, expected):
        keys = (0, 0x8800, 0x8808, 0x880c, 0x17800)
        for i in indices:
            regs = tasks[i]['registers']
            require(tuple(regs[k] for k in keys) == (*expected, 0x3aaaaaab, 0xc0),
                    f'reduction task {i}')
        return list(indices)

    return dict(gpt_mean=stage(gpt, [0], (0x400c0, 0, 0x3c000000)),
                gpt_square=stage(gpt, [2], (0x400c0, 0x2010, 0x3c0000a8)),
                small_mean=stage(small, range(9993, 10001), (0x10300, 0, 0x3c000000)),
                small_square=stage(small, range(10001, 10009), (0x10300, 0x92010, 0x3c0000a8)))


def vectors():
    """Two independent sets of permutations, each with sign mirrors."""
    x, gain, bias = inputs(NAME)
    rows = x.reshape(32, 768)
    for group, seed in enumerate((67, 98)):
        rng = np.random.default_rng(seed)
        center = 1.5
        ladder = center+np.arange(-RADIUS, RADIUS+1)/1024
        delta = rng.integers(1, 1537, size=351)/16
        pool = np.r_[center+delta, center-delta, center]
        for i in range(8):
            row = 16*group+i
            rows[row] = np.r_[ladder, rng.permutation(pool)]
            rows[row+8] = -rows[row]
    return x, gain, bias


def models(x):
    p = partials(x, 1)
    factor = FACTORS['descriptor']
    yield 'wide', half(x.mean(1))
    yield 'four192', half(half(x.reshape(len(x), 4, 192).sum(2)).sum(1)/768)
    yield 'stride4', merge(partials(x, 4), 0)
    yield 'adjacent', merge(p, 0)
    for distance in (1, 8, 48):
        yield f'pair{distance}', merge(p, distance)
    for name, reciprocal in FACTORS.items():
        yield f'final_{name}', accumulate(p, 12, 4, reciprocal, 'float')
    for prefix in range(1, 5):
        yield f'prefix{prefix}', accumulate(p, 12, prefix, factor, 'half')
    for stage, values in before_merge(x, 1, factor, 'half'):
        yield stage, accumulate(values, 12, 4, 1., 'wide')


def design():
    x, gain, bias = vectors()
    rows = x.reshape(32, 768).astype('d')
    centers = dict(models(rows))
    matches = rows[None, :, :COUNT] == np.stack(list(centers.values()))[:, :, None]
    require(np.all(matches.sum(2) == 1), 'center outside ladder')
    require(np.all(rows.mean(1) == rows[:, RADIUS]), 'mean drift')
    return dict(x=x, gain=gain, bias=bias, names=np.array(list(centers)),
                zero_channels=matches.argmax(2).astype('u1'))


def readout(pair):
    """Read signed-zero positions from two final outputs, never infer a missing zero."""
    require(pair.shape == (2, 1, 1, 32, 768) and pair.dtype == '<f2' and
            np.array_equal(pair[0].view('<u2'), pair[1].view('<u2')) and
            np.isfinite(pair).all(), 'invalid dual-fill outputs')
    ladder = pair[0, 0, 0, :, :COUNT].astype('d')
    signs = np.sign(vectors()[0].reshape(32, 768)[:, RADIUS])
    require(np.all(np.diff(ladder*signs[:, None], axis=1) > 0), 'nonmonotonic ladder')
    require(np.all((ladder == 0).sum(1) == 1), 'missing or ambiguous zero')
    return (ladder == 0).argmax(1)


def report(data):
    zeros = data['zero_channels']
    pairs = list(combinations(range(len(zeros)), 2))
    distances = np.stack([(zeros[i] != zeros[j]).reshape(4, 8).sum(1) for i, j in pairs])
    require(np.all(distances >= 2), 'insufficient pair separation')
    return dict(rows=32, hypotheses=len(zeros), pairs=len(pairs),
                min_differences=distances.min(0).tolist(),
                input_sha256=sha256(data['x'].tobytes()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='pinned external ane repository')
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    chains = compare(args.root)
    data = design()
    summary = report(data)
    if args.save:
        with args.save.open('xb') as f:
            np.savez_compressed(f, **data, gpt_text=TEXT, whisper_commands=SMALL)
    print(json.dumps(dict(chains=chains, **summary)))
