"""Fail closed before BO_INIT for experimental standalone ANEC commands."""
import ctypes
import fcntl
from hashlib import sha256
import os
from pathlib import Path
import platform
import stat
import struct


# (kernel release, driver build ID, DRM version, exact ANEC SHA-256).
# Populate only after device qualification. No receipt covers these commands.
QUALIFIED = frozenset()
DRM_VERSION = struct.Struct('<iii4x6Q')


def driver_identity(fd):
    dev = os.fstat(fd)
    node = Path('/sys/class/accel/accel0')
    if (platform.machine() != 'aarch64' or not stat.S_ISCHR(dev.st_mode)
            or (node/'dev').read_text().strip() != f'{os.major(dev.st_rdev)}:{os.minor(dev.st_rdev)}'
            or b'apple,t8103' not in Path('/proc/device-tree/compatible').read_bytes().split(b'\0')
            or b'apple,t8103-ane' not in (node/'device/of_node/compatible').read_bytes().split(b'\0')
            or (node/'device/driver').resolve(strict=True) != Path('/sys/bus/platform/drivers/ane')):
        raise RuntimeError('expected base M1 ANE on accel0')

    # DRM_VERSION on the same fd that will own the buffers, never a second open.
    name = ctypes.create_string_buffer(32)
    request = bytearray(DRM_VERSION.pack(0, 0, 0, len(name), ctypes.addressof(name), 0, 0, 0, 0))
    if fcntl.ioctl(fd, 0xc0406400, request):
        raise RuntimeError('DRM_VERSION failed')
    major, minor, patch, length, *_ = DRM_VERSION.unpack(request)
    if length != 3 or name.raw[:length] != b'ane':
        raise RuntimeError('unexpected DRM driver')
    if major != 1 or minor < 0 or patch < 0:
        raise RuntimeError(f'unsupported ANE DRM {major}.{minor}.{patch}; M1 ABI 1 required')
    note = (node/'device/driver/module/notes/.note.gnu.build-id').read_bytes()
    if len(note) != 36 or note[:16] != struct.pack('<III4s', 4, 20, 3, b'GNU\0'):
        raise RuntimeError('unrecognized driver build ID')
    return platform.release(), note[16:].hex(), (major, minor, patch)


def require_compatible(fd, package):
    try:
        identity = driver_identity(fd)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f'cannot verify ANE device identity: {exc}') from exc
    if (*identity, sha256(package).hexdigest()) not in QUALIFIED:
        raise RuntimeError('no hardware qualification for this ANE driver and package')
    return identity
