"""Check archived T8103 receipt coverage. Only DRM_VERSION touches a live device."""
import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import platform
import re
import struct
import subprocess
import tempfile

from silicon import anec_activation as unary, anec_reduction as reduction
from silicon.audit_h13 import require

REV = '9765e6b4e773eaf7a96c8bac09fd37c5f022e79f'
RECEIPT = '2026-12-17-jwm1-m1-pipeline-crossover'
FIXTURES = {
    'add': '9a6a6a9a701ce207d4a8ea80ee1ca6d5ade076be2115b73a9aed6f4236aa56ab',
    'matvec': '3128f95559d3b758c416e34728aa534fc93d2b3d9e6c9875d64d75718daabd9a',
}


def check_log(name, text):
    match = re.fullmatch(r'(matvec|add)-s(42|1337)-([czpd]{3})\.txt', name)
    require(match and 'STUCK' not in text, 'unexpected run or stuck output')
    op, seed, order = match.groups()
    srcs, size = (2, 16384) if op == 'add' else (1, 32768)
    require(text.startswith(f'stream: 2000 requests, {srcs} srcs, 1 dsts, seed {seed}, order {order}\n'),
            'receipt run header')
    require(re.findall(r'  (src|dst)\[(\d+)\] (\d+) B', text) ==
            [('src', str(i), str(size)) for i in range(srcs)]+[('dst', '0', str(size))],
            'receipt allocations')
    expected = ', '.join(f'{"2000/2000" if key in order else "0/0"} {arm}'
                         for key, arm in [('z', 'zc'), ('p', 'pipeline'), ('d', 'pipe3')])
    require(text.splitlines()[-1] == f'parity: {expected} digests equal', 'receipt parity')
    return op, seed


def check_runs(logs):
    lines = (logs/'runs.txt').read_text().splitlines()
    require(len(lines) == 33 and lines[-1].endswith(' n=32'), 'receipt completion')
    expected = {f'{op}-s{seed}-{order}.txt' for op in FIXTURES for seed in ('42', '1337')
                for order in ('zdc', 'dzc', 'czd', 'dcz', 'zdp', 'dzp', 'pzd', 'pdz')}
    for index, line in enumerate(lines[:-1], 1):
        match = re.fullmatch(fr'run {index} (matvec|add) seed=(\d+) order=([czpd]+) rc=0', line)
        require(match, 'receipt exit status')
        op, seed, order = match.groups()
        name = f'{op}-s{seed}-{order}.txt'
        require(name in expected, 'unexpected or repeated receipt')
        expected.remove(name)
        check_log(name, (logs/name).read_text())
    require(not expected, 'missing run')
    return len(lines)-1


def abi(header, tmp):
    source = '''#include <stdio.h>
#include <stddef.h>
#include <drm.h>
#include "ane_accel.h"
#define FIELD(type, name, offset) _Static_assert(offsetof(struct drm_ane_##type, name)==offset, #name)
FIELD(bo_init, handle, 0);
FIELD(bo_init, size, 8);
FIELD(bo_init, offset, 16);
FIELD(submit, tsk_size, 0);
FIELD(submit, td_count, 8);
FIELD(submit, td_size, 12);
FIELD(submit, handles, 16);
FIELD(submit, btsp_handle, 144);
FIELD(submit, pad, 148);
int main(void) {
    printf("%lu %lu %u %u", (unsigned long)DRM_IOCTL_ANE_BO_INIT,
           (unsigned long)DRM_IOCTL_ANE_SUBMIT, ANE_FIFO_NID, ANE_CMD_GRAN);
}'''
    exe = tmp/'abi'
    subprocess.run(['cc', '-I/usr/include/drm', '-I/usr/include/libdrm', '-I'+str(header),
                    '-x', 'c', '-', '-o', exe], input=source.encode(), check=True)
    return list(map(int, subprocess.check_output([exe]).split()))


def inspect(exe, path):
    blob = path.read_bytes()
    size, td, count, task, constants, srcs, dsts = struct.unpack_from('<QIIQQII', blob)
    tiles = struct.unpack_from('<32I', blob, 40)
    require(len(blob) == 4096+size and count == 1 and task == td and
            (task+15)//16*16+constants == size and 0 < size <= tiles[0]*16384, 'task bounds')
    banks = [i for i, n in enumerate(tiles) if n]
    require(banks == [0, 4, 5]+([6] if srcs == 2 else []) and dsts == 1, 'banks')
    expected = unary.SUBMIT.pack(task, count, td, *[100+i if n else 0 for i,n in enumerate(tiles)], 99, 0)
    boot = bytearray(blob[4096:4096+td])
    boot[2] = 0x40
    require(boot == blob[4096:4096+td], 'missing command NID')
    actual = subprocess.check_output([exe, path])
    require(actual == expected+boot+bytes([5, 6, 4] if srcs == 2 else [5, 4]),
            'historical request, bootstrap or role mismatch')
    ports = {}
    for i in banks[1:]:
        n, c, h, w, plane, row = struct.unpack_from('<6Q', blob, 168+48*i)
        require(row >= w*2 and plane >= h*row and n*c*plane <= tiles[i]*16384, 'port bounds')
        ports[str(i)] = [n, c, h, w, plane, row, tiles[i]*16384]
    return dict(sha256=sha256(blob).hexdigest(), task_bytes=td, constants=constants,
                command_tiles=tiles[0], ports=ports, nid=boot[2], verified_request=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, default=Path.home()/'omarchy-ane')
    parser.add_argument('--kmod', type=Path, default=Path.home()/'ane_driver')
    args = parser.parse_args()
    root = args.runtime
    logs = root/'receipts'/RECEIPT/'out'
    runs = check_runs(logs)
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        def historical(name):
            return subprocess.check_output(['git', '-C', root, 'show', REV+':'+name])
        for name in ('ane.c', 'ane.h', 'ane_m2.h', 'ane_bind.h', 'ane_v3.h'):
            (tmp/name).write_bytes(historical('libane/'+name))
        (tmp/'ane_accel.h').write_bytes(historical('ane/src/uapi/drm/ane_accel.h'))
        codes = abi(tmp, tmp)
        require(codes == abi(args.kmod/'uapi/drm', tmp) ==
                [unary.INIT_IOCTL, unary.SUBMIT_IOCTL, 64, 16], 'ABI mismatch')
        exe = tmp/'probe'
        subprocess.run(['cc', '-O2', '-ffunction-sections', '-fdata-sections',
                        '-Wl,--gc-sections,--wrap=ioctl', '-I/usr/include/drm', '-I/usr/include/libdrm',
                        '-I'+temp, Path(__file__).with_name('receipt_request.c'), '-o', exe], check=True)
        fixtures, candidates = {}, {}
        for op, digest in FIXTURES.items():
            path = tmp/(op+'.anec')
            path.write_bytes(historical(f'fixtures/h13-anec/{op}/program-0.anec'))
            require(sha256(path.read_bytes()).hexdigest() == digest, 'fixture digest')
            fixtures[op] = inspect(exe, path)
        for module, folder, prefix in [(unary, 'activation', 'unary_'), (reduction, 'reduction', '')]:
            for op in module.PACKAGES:
                path = Path('build')/(folder+'-packages')/(prefix+op+'.anec')
                module.validate(op, path.read_bytes())
                row = candidates[op] = inspect(exe, path)
                row['matching_ports'] = [k for k,v in fixtures.items() if v['ports'] == row['ports']]
                row['receipt_match'] = row['sha256'] in FIXTURES.values()
    version = bytearray(64)
    with open('/dev/accel/accel0', 'r+b', buffering=0) as fd:
        fcntl.ioctl(fd, 0xc0406400, version)  # DRM_IOCTL_VERSION on aarch64
    drm_version = struct.unpack_from('<iii', version)
    print(json.dumps(dict(receipt=RECEIPT, revision=REV, runs=runs,
                          fixtures=fixtures, candidates=candidates, abi=codes,
                          kernel=platform.release(), drm_version=drm_version,
                          receipt_m1_abi_match=drm_version[0] == 1,
                          ane_stats=Path('/sys/class/accel/accel0/device/ane_stats').exists(),
                          hardware_submissions=0, replay_approved=[]), indent=2))


if __name__ == '__main__':
    main()
