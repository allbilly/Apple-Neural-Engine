"""Exercise the shared safety gate without opening an accelerator."""
import ctypes
from hashlib import sha256
import os
from pathlib import Path
import stat
import struct
from types import SimpleNamespace

import pytest

from silicon import anec_compat as gate


@pytest.fixture
def host(monkeypatch):
    info = dict(version=(1, 1, 0), name=b'ane',
                note=struct.pack('<III4s', 4, 20, 3, b'GNU\0')+bytes(range(20)))

    def version(fd, op, request):
        assert fd == 42 and op == 0xc0406400
        _, _, _, capacity, address, *_ = gate.DRM_VERSION.unpack(request)
        assert capacity >= len(info['name'])
        ctypes.memmove(address, info['name'], len(info['name']))
        struct.pack_into('<iii4xQ', request, 0, *info['version'], len(info['name']))
        return 0

    def read(path):
        if path.name == 'compatible':
            return b'apple,t8103-ane\0' if 'of_node' in path.parts else b'apple,t8103\0'
        assert path.name == '.note.gnu.build-id'
        if info['note'] is None:
            raise FileNotFoundError('driver note')
        return info['note']

    # Darwin's dev_t truncates Linux major 261 to 5. Keep the fake node
    # and its sysfs entry in the range both platforms can represent.
    node = SimpleNamespace(st_mode=stat.S_IFCHR, st_rdev=os.makedev(42, 1))
    class FakePath(type(Path())):
        read_bytes = read

        def read_text(self):
            return '42:1\n'

        def resolve(self, strict):
            return Path('/sys/bus/platform/drivers/ane')

    monkeypatch.setattr(gate, 'os', SimpleNamespace(fstat=lambda fd: node, major=os.major, minor=os.minor))
    monkeypatch.setattr(gate, 'platform', SimpleNamespace(machine=lambda: 'aarch64', release=lambda: 'fixture'))
    monkeypatch.setattr(gate, 'Path', FakePath)
    monkeypatch.setattr(gate, 'fcntl', SimpleNamespace(ioctl=version))
    return info


@pytest.mark.parametrize('change,reason', [
    ({'version': (0, 0, 0)}, 'ABI 1 required'),
    ({'version': (2, 0, 0)}, 'ABI 1 required'),
    ({'name': b'ane_h18'}, 'unexpected DRM'),
    ({'note': None}, 'cannot verify'),
    ({'note': b'incomplete'}, 'unrecognized'),
    ({}, 'no hardware qualification'),
])
def test_denied_identity(host, change, reason):
    host.update(change)
    with pytest.raises(RuntimeError, match=reason):
        gate.require_compatible(42, b'fixture')


def test_exact_pair_only(host, monkeypatch):
    approved = ('fixture', bytes(range(20)).hex(), (1, 1, 0), sha256(b'fixture').hexdigest())
    monkeypatch.setattr(gate, 'QUALIFIED', frozenset([approved]))
    gate.require_compatible(42, b'fixture')
    with pytest.raises(RuntimeError, match='qualification'):
        gate.require_compatible(42, b'other')
    host['note'] = host['note'][:-1]+b'x'
    with pytest.raises(RuntimeError, match='qualification'):
        gate.require_compatible(42, b'fixture')
