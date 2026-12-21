"""Bounded 4-submission T2 admission runner for the pinned Apple width-64 HWX.

Strictly limited to two rows x two destination fills (0x55, 0xaa) on
/dev/accel/accel0 using exact Apple BAR layout (BAR 4 input, BAR 5 output,
BAR 2 zero constants, BAR 0 49,152-byte command image, 16,384-byte bootstrap).
Stops immediately on any ioctl error, control mismatch, fill disagreement,
or unexpected tail overwrite. Never runs the 1,096-row sweep.
"""
import argparse
import ctypes
import fcntl
import hashlib
import json
import mmap
import os
from pathlib import Path
import platform
import struct
import sys
import time

PAGE = 16384
HWX_SHA256 = '9f8d514c00bc8040e97e4bd75487318a98c067a66a6e38001728ff2708ab288f'
TASK_SHA256 = '5fac9660457fb3fb0501e20049cf650e018ce3b7b8bc03ed64a33e766dfabb6e'
BOOT_SHA256 = '8dcdc3f3d9c3702e2e727ee2d03b5202621012b34028793fbf2ddd088eba5e01'
TASK_BYTES = 32768
TD_SIZE = 504
COMMAND_BYTES = 49152
ROW_BYTES = 128
OUT_ROW_BYTES = 64

# Linux _IOWR('d', 0x40 + nr, size) for uapi/drm/ane_accel.h
DRM_IOC_READ_WRITE = 3
def _iowr(nr, size):
    return (DRM_IOC_READ_WRITE << 30) | (size << 16) | (ord('d') << 8) | (0x40 + nr)

class BoInit(ctypes.Structure):
    _fields_ = [
        ('handle', ctypes.c_uint32),
        ('pad', ctypes.c_uint32),
        ('size', ctypes.c_uint64),
        ('offset', ctypes.c_uint64),
    ]

class BoFree(ctypes.Structure):
    _fields_ = [
        ('handle', ctypes.c_uint32),
        ('pad', ctypes.c_uint32),
    ]

class Submit(ctypes.Structure):
    _fields_ = [
        ('tsk_size', ctypes.c_uint64),
        ('td_count', ctypes.c_uint32),
        ('td_size', ctypes.c_uint32),
        ('handles', ctypes.c_uint32 * 32),
        ('btsp_handle', ctypes.c_uint32),
        ('pad', ctypes.c_uint32),
    ]

IOCTL_BO_INIT = _iowr(0x1, ctypes.sizeof(BoInit))
IOCTL_BO_FREE = _iowr(0x2, ctypes.sizeof(BoFree))
IOCTL_SUBMIT = _iowr(0x3, ctypes.sizeof(Submit))


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def load_pinned_hwx(path):
    raw = Path(path).read_bytes()
    if sha256(raw) != HWX_SHA256:
        raise ValueError(f'HWX SHA-256 mismatch: {sha256(raw)}')
    if len(raw) != 49152:
        raise ValueError(f'unexpected HWX size: {len(raw)}')
    text = raw[PAGE:PAGE + TASK_BYTES]
    task = text[:TD_SIZE]
    if sha256(task) != TASK_SHA256:
        raise ValueError(f'task SHA-256 mismatch: {sha256(task)}')
    boot = bytearray(task)
    boot[2] = 0x40
    if sha256(bytes(boot)) != BOOT_SHA256:
        raise ValueError(f'bootstrap SHA-256 mismatch: {sha256(bytes(boot))}')
    return text, bytes(boot)


def alloc_bo(fd, size):
    req = BoInit(size=size)
    fcntl.ioctl(fd, IOCTL_BO_INIT, req)
    buf = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=req.offset)
    return req.handle, buf


def free_bo(fd, handle, buf):
    buf.close()
    fcntl.ioctl(fd, IOCTL_BO_FREE, BoFree(handle=handle))


def read_sysfs_text(path):
    p = Path(path)
    return p.read_text().strip() if p.exists() else None


def read_build_id():
    p = Path('/sys/module/ane/notes/.note.gnu.build-id')
    if not p.exists():
        return None
    data = p.read_bytes()
    return data[16:].hex() if len(data) > 16 else data.hex()


def run_admission(hwx_path, out_path, device='/dev/accel/accel0'):
    text, boot = load_pinned_hwx(hwx_path)
    if Path(out_path).exists():
        raise FileExistsError(out_path)
    rows = [
        ('row_a_ones', struct.pack('<64H', *([0x3c00] * 64)), 0x5400),
        ('row_b_4096_ones', struct.pack('<64H', 0x6c00, *([0x3c00] * 63)), None),
    ]

    fd = os.open(device, os.O_RDWR)
    bos = []
    try:
        cmd_h, cmd_buf = alloc_bo(fd, COMMAND_BYTES)
        bos.append((cmd_h, cmd_buf))
        const_h, const_buf = alloc_bo(fd, PAGE)
        bos.append((const_h, const_buf))
        in_h, in_buf = alloc_bo(fd, PAGE)
        bos.append((in_h, in_buf))
        out_h, out_buf = alloc_bo(fd, PAGE)
        bos.append((out_h, out_buf))
        boot_h, boot_buf = alloc_bo(fd, PAGE)
        bos.append((boot_h, boot_buf))

        cmd_buf[:] = text + bytes(COMMAND_BYTES - len(text))
        const_buf[:] = bytes(PAGE)
        boot_buf[:] = boot + bytes(PAGE - len(boot))

        receipt = {
            'format': 't2-apple-sum64-admission-v1',
            'device': device,
            'kernel_release': platform.release(),
            'module_build_id': read_build_id(),
            'hwx_sha256': HWX_SHA256,
            'task_sha256': TASK_SHA256,
            'bootstrap_sha256': BOOT_SHA256,
            'bar_layout': {'cmd': 0, 'const': 2, 'input': 4, 'output': 5},
            'submissions': [],
            'summary': {},
        }

        for name, row_bytes, expected_word in rows:
            in_buf[:] = row_bytes + bytes([0x55]) * (PAGE - len(row_bytes))
            seen_scalars = {}
            seen_rows = {}
            for fill in (0x55, 0xaa):
                out_buf[:] = bytes([fill]) * PAGE
                req = Submit(tsk_size=TASK_BYTES, td_count=1, td_size=TD_SIZE, btsp_handle=boot_h)
                req.handles[0] = cmd_h
                req.handles[2] = const_h
                req.handles[4] = in_h
                req.handles[5] = out_h
                event = f'{os.getpid()}:{time.monotonic_ns()}'
                request = bytes(req)
                def check_buffers():
                    if (bytes(req) != request or cmd_buf[:] != text + bytes(COMMAND_BYTES-len(text))
                            or any(const_buf[:]) or boot_buf[:] != boot + bytes(PAGE-len(boot))
                            or in_buf[:] != row_bytes + b'\x55'*(PAGE-len(row_bytes))):
                        raise RuntimeError('request, command, constants, bootstrap or input changed')
                check_buffers()
                if out_buf[:] != bytes([fill])*PAGE:
                    raise RuntimeError('destination fill failed')
                print('T2_BEGIN', event, TASK_SHA256, sha256(row_bytes), fill, request.hex(),
                      file=sys.stderr, flush=True)
                start = time.monotonic_ns()
                rc = fcntl.ioctl(fd, IOCTL_SUBMIT, req)
                end = time.monotonic_ns()
                if rc != 0:
                    raise RuntimeError(f'unexpected submission result {rc}')
                check_buffers()

                raw_out = bytes(out_buf[:])
                out_row = raw_out[:OUT_ROW_BYTES]
                tail = raw_out[OUT_ROW_BYTES:]
                tail_untouched = tail == bytes([fill]) * len(tail)
                scalar_word = struct.unpack('<H', out_row[:2])[0]
                print('T2_END', event, rc, out_row.hex(), file=sys.stderr, flush=True)
                profile_last = read_sysfs_text('/sys/module/ane/parameters/profile_last')
                boot_intact = bytes(boot_buf[:TD_SIZE]) == boot

                entry = {
                    'case': name,
                    'fill': f'0x{fill:02x}',
                    'input_hex': row_bytes.hex(),
                    'output_row_hex': out_row.hex(),
                    'scalar_hex': f'0x{scalar_word:04x}',
                    'tail_untouched': tail_untouched,
                    'boot_intact': boot_intact,
                    'event_id': event,
                    'request_hex': request.hex(),
                    'start_ns': start,
                    'end_ns': end,
                    'ioctl_return': rc,
                    'profile_last': profile_last,
                }
                receipt['submissions'].append(entry)
                seen_scalars[fill] = scalar_word
                seen_rows[fill] = out_row

                # Write progress immediately so partial failures retain evidence.
                Path(out_path).parent.mkdir(parents=True, exist_ok=True)
                Path(out_path).write_text(json.dumps(receipt, indent=2) + '\n')

                if not tail_untouched:
                    raise RuntimeError(f'{name} fill=0x{fill:02x}: output tail overwritten')
                if not boot_intact:
                    raise RuntimeError(f'{name} fill=0x{fill:02x}: bootstrap mutated')
                if expected_word is not None and scalar_word != expected_word:
                    raise RuntimeError(
                        f'{name} fill=0x{fill:02x}: control mismatch got 0x{scalar_word:04x}, expected 0x{expected_word:04x}'
                    )

            if seen_scalars[0x55] != seen_scalars[0xaa]:
                raise RuntimeError(
                    f'{name}: fill disagreement 0x{seen_scalars[0x55]:04x} vs 0x{seen_scalars[0xaa]:04x}'
                )
            stable_bytes = [i for i in range(OUT_ROW_BYTES) if seen_rows[0x55][i] == seen_rows[0xaa][i]]
            receipt['summary'][name] = {
                'scalar_hex': f'0x{seen_scalars[0x55]:04x}',
                'stable_row_bytes': len(stable_bytes),
                'written_row_hex_55': seen_rows[0x55].hex(),
                'written_row_hex_aa': seen_rows[0xaa].hex(),
            }
            Path(out_path).write_text(json.dumps(receipt, indent=2) + '\n')

        row_b = receipt['summary']['row_b_4096_ones']['scalar_hex']
        receipt['summary']['classification'] = (
            'paper_mac' if row_b == '0x6c0f' else
            'wide_sum' if row_b == '0x6c10' else
            f'third_stable_value_{row_b}'
        )
        Path(out_path).write_text(json.dumps(receipt, indent=2) + '\n')
        return receipt
    finally:
        for h, buf in reversed(bos):
            try:
                free_bo(fd, h, buf)
            except Exception:
                pass
        os.close(fd)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('hwx', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--device', default='/dev/accel/accel0')
    args = p.parse_args()
    result = run_admission(args.hwx, args.out, args.device)
    print(json.dumps(result['summary'], indent=2))
