"""Inspect completed, unmodified GPT-2 layer-zero prefill submissions."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
import tempfile

import numpy as np

from silicon.gpt2_scratch import classify, require
from silicon.sum32 import MODULE, REV, replay_module

NAME = 'prefill_attn_L0'
COMMAND = '04768539847f5f854eab3f2e47f5acf61d67c8da0e3a8588a30bb90682e9403b'
OUTPUTS = {4: 'hidden', 5: 'k_cache', 6: 'v_cache'}
BOOT = 'c63a2bb624a9e325faf37a63cb4c46932355bd94d0d0babcfb731710ab9ebbfc'
# Original macOS fixture digests: decode_proj_L0/q16 and prefill_attn_L0 outputs.
HASHES = {
    'q16': 'b84ddda883a7ccc1dba4010d807972b3abc80ed76cf842d1627dd49d210a15f0',
    'hidden': '223a33bff196d40007a11c121944bb0bfb34e84fca2e8bf5de134049f6cf021f',
    'k_cache': 'ab501ace429706d2626f4ebad9d92fbd8bde139626c178eb0e27239434f90949',
    'v_cache': '694c5daeeb6065e3e1d3c71a547a908d4898f8a2267f2e87c474352e736c9626',
}


def capture(root, checkpoint, path):
    replay_module(root)
    g = root/'gpt2'
    sys.path.insert(0, str(g))
    import replay
    from packing import PackedAssets
    from external_weights import verify_weights, load_weights

    verify_weights(checkpoint, g)
    fixture = g/'fixtures'/NAME
    x = (fixture/'input.bin').read_bytes()
    require(x == (g/'fixtures/decode_proj_L0/input.bin').read_bytes(), 'projection input')
    data = dict(module=MODULE, revision=REV, command=COMMAND)
    with tempfile.TemporaryDirectory(dir=path.parent) as cache, replay.Device(g) as device:
        device.assets = PackedAssets(g, load_weights(checkpoint), cache)
        k = device.kernel(NAME)
        b = k.buffers
        require({i: b[i].size for i in range(3, 8)} ==
                {3: 98304, 4: 49152, 5: 49152, 6: 49152, 7: len(x)}, 'layout')
        boot = k.bootstrap.map[:504]
        data['bootstrap'] = sha256(boot).hexdigest()
        require(data['bootstrap'] == BOOT, 'bootstrap')

        def unchanged():
            require(sha256(b[0].map[:49152]).hexdigest() == COMMAND and
                    k.bootstrap.map[:504] == boot, 'command or bootstrap changed')

        unchanged()
        expected = {i: (fixture/(name+'.bin')).read_bytes() for i, name in OUTPUTS.items()}
        result = k.run(np.frombuffer(x, '<f2').reshape(768, 32))
        unchanged()
        require(all(result[name].tobytes() == expected[i] for i, name in OUTPUTS.items()),
                'fixture mismatch')
        for fill in (85, 170):
            for i in range(3, 7):
                b[i].write(bytes([fill])*b[i].size)
            b[7].write(x)
            req = replay.Submit(tsk_size=49152, td_count=69, td_size=504,
                                btsp_handle=k.bootstrap.handle)
            for i, buf in b.items():
                req.handles[i] = buf.handle
            unchanged()
            replay.ioctl(device.fd, replay.SUBMIT, req)
            unchanged()
            for i in range(3, 7):
                raw = b[i].map[:b[i].size]
                require(i == 3 or raw == expected[i], f'BAR {i} fixture mismatch')
                data[f'b{i}_{fill}'] = np.frombuffer(raw, '<u2')
    np.savez_compressed(path, **data)


def verify(data):
    require(str(data['module']) == MODULE and str(data['revision']) == REV and
            str(data['command']) == COMMAND and str(data['bootstrap']) == BOOT, 'provenance')
    for i, name in OUTPUTS.items():
        for fill in (85, 170):
            require(sha256(data[f'b{i}_{fill}'].tobytes()).hexdigest() == HASHES[name], name)
    a = data['b3_85']
    stable = classify(a, data['b3_170'])
    require(a.shape == (49152,) and stable.all(), 'incomplete scratch')
    q = a[:24576].reshape(4, 768, 8).transpose(1, 0, 2)
    v = a[24576:].reshape(12, 8, 32, 8)[::-1].transpose(0, 1, 3, 2)
    require(sha256(q.tobytes()).hexdigest() == HASHES['q16'], 'query layout')
    require(v.tobytes() == data['b6_85'].tobytes(), 'value layout')
    return int(stable.sum()), int((~stable).sum())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--root', type=Path, default=Path.home()/'ane')
    parser.add_argument('--capture', type=Path, metavar='CHECKPOINT')
    args = parser.parse_args()
    if args.capture:
        capture(args.root.resolve(), args.capture, args.archive)
    with np.load(args.archive) as archive:
        print('stable, untouched:', verify(archive))
        print('Q: 24576 exact; V: 24576 exact; both fills: 73728 exact output words each')
