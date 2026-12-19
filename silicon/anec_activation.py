"""Standalone base-M1 unary capture. Only previously audited ANEC bytes are accepted."""
import argparse
from contextlib import ExitStack, contextmanager
import fcntl
from hashlib import sha256
import json
import math
import mmap
from pathlib import Path
import struct

import numpy as np

from silicon.activation_probe import FILLS, X, diff, reference, validate_x
from silicon import anec_compat


# Pinned by the host-only compiler/libane sweep, not by a user-supplied manifest.
PACKAGES = {
    'exp_c512': 'e4d2b4eaa992b583e35847800dcd613fc5674940f4babed069d6adfb433b4972',
    'exp_c64': '59b69fe1af9c2b4fb56e3329d2b84cdd616d7fa3cb60b8e9642bc13c4c46235e',
    'gelu_c512': '24751b8a4b99db8228170cc66d948eacb46e3a7ac7e8f6a40ee21ceb169fb215',
    'gelu_c64': '00c760ba76ac50512b2b7805175f70a554ab3be05e2b2631199f9dbff8fda0f0',
    'rsqrt_c512': '3c9cd0a985426807955d3a49055c43e3ed023774df5140aa4b882ea62c66165d',
    'rsqrt_c64': '2e496428972ab1233c85e3e7652a1323f1945b42b73e757fb55fc39fbafbd27f',
    'silu_1x1024x375': '904d7c34f6b5c78cdd808d703100c8c08e7fbeb84d3794c5aad13db63b22d9d9',
    'silu_1x375x4096': 'acf4d5d9987749926e24fadce2f21c8920459855b422684f55b5bac71f957c18',
    'silu_c512': '4b3c1e4902e9503d437f1a06edc27e1052c6daf411355e9587e6b1518fc9bec9',
    'silu_c64': 'a1d7c1f69e0211883c4109bb22b64debbc78c469db65c95514c3d4bfa2082ecd',
    'tanh_c512': 'fcd9620cea5aace87096b3be3de1b28c66adf3d3d091eb69b79dd4e93399e8a2',
    'tanh_c64': '3b2bf65479e78c816b18c992eee06e35daa8b429e9b4083413d3dd3701be3209',
}
TILE = 16384
BO = struct.Struct('<IIQQ')
SUBMIT = struct.Struct('<QII32I2I')
INIT_IOCTL = 0xc0006441 | (BO.size << 16)
SUBMIT_IOCTL = 0xc0006443 | (SUBMIT.size << 16)


def layout(case):
    if case not in PACKAGES:
        raise ValueError('unreviewed unary case')
    shape = case.split('_')[1]
    c, h, w = (int(shape[1:]), 1, 1) if shape.startswith('c') else map(int, shape.split('x'))
    row = (w*2+63) & ~63
    return (1, c, h, w, h*row, row), math.ceil(c*h*row/TILE)*TILE


def validate(case, package):
    dims, alloc = layout(case)
    if sha256(package).hexdigest() != PACKAGES[case]:
        raise ValueError('ANEC digest mismatch')
    constants = 2048 if dims[1] > 1 else 128
    header = struct.unpack_from('<QIIQQII32I', package)
    tiles = [1, 0, 0, 0, alloc//TILE, alloc//TILE] + [0]*26
    if (len(package) != 4096+640+constants or
            header != (640+constants, 628, 1, 628, constants, 1, 1, *tiles)):
        raise ValueError('ANEC header mismatch')
    for ch in (4, 5):
        if struct.unpack_from('<6Q', package, 168+48*ch) != dims:
            raise ValueError('surface layout mismatch')
    words = struct.unpack_from('<157I', package, 4096)
    selector = 0x05024025 if dims[1] > 1 else 0x01024025
    if words[0] != 0x02400000 or words[7] or words[8] != selector or words[9] != 0x21:
        raise ValueError('bootstrap or BAR mismatch')
    regs = {}
    pos = 10
    for address, length in ((0x1f800, 62), (0, 16), (0x13800, 28), (0x4800, 18),
                            (0x8800, 4), (0xc800, 5), (0x17800, 7)):
        tag = words[pos]
        base, count = tag & 0x3ffffff, (tag >> 26)+1
        pos += 1
        if (base, count) != (address, length):
            raise ValueError('invalid task packet')
        for i in range(count):
            regs[base+i*4] = words[pos+i]
        pos += count
    span = dims[1]*dims[4]
    for base in (0x13808, 0x17804):
        if [regs.get(base+4*i) for i in range(5)] != [0, dims[5], dims[4], span, span]:
            raise ValueError('DMA geometry mismatch')
    if regs.get(0x13804) != 0x8880 or any(
            regs[0x1f848+4*i]+regs[0x1f888+4*i] > constants for i in range(16)):
        raise ValueError('secondary source or constant bounds')
    return dims, alloc


def view(buf, dims):
    _, c, h, w, plane, row = dims
    return np.ndarray((c, h, w), dtype='<u2', buffer=buf, strides=(plane, row, 2))


@contextmanager
def _mapped_task(device, package, alloc, task_size, *, check_commands=False):
    """Allocate the audited single-task ABI after operation-specific validation."""
    identity = anec_compat.require_compatible(device, package)
    with ExitStack() as stack:
        handles = [0]*32

        def allocate(size):
            args = bytearray(BO.pack(0, 0, size, 0))
            if fcntl.ioctl(device, INIT_IOCTL, args):
                raise RuntimeError('ANE buffer allocation failed')
            handle, _, actual, offset = BO.unpack(args)
            if not handle or actual != size:
                raise RuntimeError('unexpected BO allocation')
            return handle, stack.enter_context(mmap.mmap(device, size, offset=offset))

        command_size = ((len(package)-4096+TILE-1)//TILE)*TILE
        handles[0], cmd = allocate(command_size)
        bootstrap, boot = allocate(TILE)
        handles[4], dst = allocate(alloc)
        handles[5], src = allocate(alloc)
        if len({handles[0], bootstrap, handles[4], handles[5]}) != 4:
            raise RuntimeError('aliased ANE handles')
        cmd[:] = package[4096:].ljust(command_size, b'\0')
        boot[:] = cmd[:task_size].ljust(TILE, b'\0')
        request = SUBMIT.pack(task_size, 1, task_size, *handles, bootstrap, 0)

        def submit(fill):
            dst[:] = bytes([fill])*alloc
            if fcntl.ioctl(device, SUBMIT_IOCTL, bytearray(request)):
                raise RuntimeError('ANE submission failed')
            if check_commands and (cmd[:] != package[4096:].ljust(command_size, b'\0')
                                   or boot[:] != package[4096:4096+task_size].ljust(TILE, b'\0')):
                raise RuntimeError('ANE command or bootstrap modified')
            return identity

        yield src, dst, submit


def capture_pair(case, package, device):
    package = bytes(package)
    dims, alloc = validate(case, package)
    capacity = math.prod(dims[:4])
    pair = np.empty((2, len(X)), '<u2')
    with _mapped_task(device, package, alloc, 628) as (src, dst, submit):
        for i, fill in enumerate(FILLS):
            for start in range(0, len(X), capacity):
                chunk = X[start:start+capacity]
                src[:] = bytes(alloc)
                view(src, dims).flat[:len(chunk)] = chunk
                submit(fill)
                pair[i, start:start+len(chunk)] = view(dst, dims).flat[:len(chunk)]
    return pair


def compare(data):
    case = str(data['case'])
    dims, _ = layout(case)
    validate_x(data['x'])
    pair = data['standalone']
    if (str(data['source']) != 'apple,t8103/standalone' or str(data['anec_sha256']) != PACKAGES[case]
            or not np.array_equal(data['fills'], FILLS) or pair.shape != (2, len(X))):
        raise ValueError('invalid standalone capture')
    result = dict(case=case, fills=diff(*pair), submissions=2*math.ceil(len(X)/math.prod(dims[:4])))
    op = case.split('_')[0]
    if op == 'rsqrt':
        with np.errstate(all='ignore'):
            ref = (1/np.sqrt(X.view('<f2').astype('d')+1e-6)).astype('<f2').view('<u2')
        result['vs_fp64_epsilon_1e_6'] = diff(pair[0], ref)
    else:
        result['vs_m2_standalone'] = diff(pair[0], reference(op)['standalone'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest='command', required=True)
    cap = cmds.add_parser('capture')
    cap.add_argument('case', choices=PACKAGES)
    cap.add_argument('package', type=Path)
    cap.add_argument('path', type=Path)
    cmds.add_parser('compare').add_argument('path', type=Path)
    args = parser.parse_args()
    if args.command == 'capture':
        package = args.package.read_bytes()
        validate(args.case, package)
        if args.path.exists():
            parser.error('capture exists')
        with (Path.home()/'ane.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with open('/dev/accel/accel0', 'r+b', buffering=0) as device:
                try:
                    pair = capture_pair(args.case, package, device.fileno())
                except RuntimeError as exc:
                    parser.error(str(exc))
        with args.path.open('xb') as f:
            np.savez_compressed(f, case=args.case, anec_sha256=PACKAGES[args.case],
                                source='apple,t8103/standalone', x=X, fills=FILLS, standalone=pair)
    with np.load(args.path) as data:
        result = compare(data)
    print(json.dumps(result, indent=2))
    if result['fills']['count']:
        raise SystemExit('inconsistent destination writes')


if __name__ == '__main__':
    main()
