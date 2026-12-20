"""Replay one archived Batch B cancellation fixture; never accept custom commands."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import platform
from hashlib import sha256
import subprocess
import time
import numpy as np

from silicon.h13_capture import check, h13_loader, read_build_id, run_case

CASE = 'B_sum_ax3_1x2x2x1024'


def benchmark(root, binary):
    with np.load(Path(__file__).with_name('m1_reduce_batch_b.npz')) as z:
        meta = json.loads(str(z['metadata']))
        x = z[CASE+'__x'][0]
        expected = z[CASE+'__'+CASE][0]
    check(read_build_id() == meta['module_build_id'] and
          platform.release() == meta['kernel_release'], 'driver mismatch')
    h = h13_loader.reader(Path.home()/'ane/gpt2/hwx.py')
    inv = h13_loader.batch(root, h)
    check(not inv['failed'] and inv['decoded'] == 318, 'compiler inventory')
    receipt = next(c for c in meta['cases'] if c['case'] == CASE)
    rel = receipt['rel_path']
    report = inv['reports'][rel]
    image, = report['images']
    hwx = root/'batch'/'bundles'/CASE/'0.hwx'
    check(report['case'] == CASE and image['relocated_sha256'] == receipt['relocated_sha256']
          and sha256(hwx.read_bytes()).hexdigest() == receipt['hwx_sha256'], 'program mismatch')
    raw = x.view('<f2').astype('<f4')
    reference = raw.astype('d').sum(-1).ravel()
    result = dict(case=CASE, driver=meta['module_build_id'], input_sha256=sha256(x).hexdigest(),
                  fp64=reference.tolist(), native=expected.view('<f2').astype('d').ravel().tolist())
    timings = dict(cpu=[], projection=[], native_ioctl=[], pack=[], upload=[], readback=[],
                   f32_to_f16=[])
    for _ in range(20):
        start = time.monotonic_ns()
        converted = raw.astype('<f2')
        timings['f32_to_f16'].append(time.monotonic_ns()-start)
        np.testing.assert_array_equal(converted.view('<u2'), x)
    with open(Path.home()/'ane.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lines = subprocess.check_output([binary], input=raw.tobytes()).decode().splitlines()
        for line in lines:
            name, ns, *words = line.split()
            check(name in ('cpu', 'projection'), 'backend')
            timings[name].append(int(ns))
            values = list(map(float, words))
            np.testing.assert_array_equal(values, reference)
            result[name] = values
        fd = os.open('/dev/accel/accel0', os.O_RDWR)
        try:
            _, arrays = run_case(fd, h, root, rel, report, {CASE: list(enumerate([x]*10))},
                                 {}, timings=timings)
        finally:
            os.close(fd)
        for y in arrays[CASE+'__'+CASE]:
            np.testing.assert_array_equal(y, expected)
    warmup = {k: 2 if k in ('pack', 'upload') else 4 for k in timings}
    check(all(len(v) == 5*warmup[k] for k,v in timings.items()), 'missing samples')
    result.update(ns=timings, warmup=warmup,
                  median_ns={k: np.median(v[warmup[k]:]) for k,v in timings.items()})
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('binary', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with args.output.open('x') as f:
        json.dump(benchmark(args.root, args.binary), f, indent=2)
        print(file=f)
