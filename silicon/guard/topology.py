"""Read DT and supplier metadata only. No MMIO, power transitions or device opens."""
import json
from pathlib import Path
import struct

from silicon.audit_h13 import require


def inspect(device=Path('/sys/class/accel/accel0/device')):
    device = device.resolve(strict=True)
    node = (device/'of_node').resolve(strict=True)
    root = node.parent/'power-management@23b700000'
    require((node/'compatible').read_bytes() == b'apple,t8103-ane\0', 'ANE compatible')
    require(struct.unpack('>QQ', (root/'reg').read_bytes()) == (0x23b700000, 0x14000),
            'PMGR range')
    handles = []
    labels = ['ane_sys_cpu', 'ane_base'] + [f'ane_set{i}' for i in range(1, 6)]
    for i, label in enumerate(labels):
        offset = 0xc000 + 8*i
        child = root/f'power-controller@{offset:x}'
        provider = device.parent/'23b700000.power-management'/f'23b700000.power-management:{child.name}'
        require((provider/'of_node').resolve(strict=True) == child
                and (provider/'driver').resolve(strict=True).name == 'apple-pmgr-pwrstate',
                'unbound PMGR provider')
        require((child/'label').read_bytes() == label.encode()+b'\0'
                and (child/'compatible').read_bytes().split(b'\0')[0] == b'apple,t8103-pmgr-pwrstate'
                and (child/'#power-domain-cells').read_bytes() == bytes(4)
                and struct.unpack('>II', (child/'reg').read_bytes()) == (offset, 4),
                'PMGR word layout')
        handle, = struct.unpack('>I', (child/'phandle').read_bytes())
        require(0 < handle < 0xffffffff and handle not in handles, 'invalid phandle')
        if i:
            require((child/'power-domains').read_bytes() == struct.pack('>I', handles[min(i-1, 1)]),
                    'PMGR parent')
        handles.append(handle)
    require(struct.unpack('>5I', (node/'power-domains').read_bytes()) == tuple(handles[2:]),
            'ANE domain order')
    links = {p.name for p in device.glob('supplier:genpd:*') if p.resolve(strict=True).exists()}
    require(links == {f'supplier:genpd:genpd:{i}:{device.name}' for i in range(5)}, 'supplier links')
    return dict(words=labels, attached=labels[2:], outside_aurora_sample=labels[6:],
                actual_state_verified=False, submission_enabled=False)


if __name__ == '__main__':
    print(json.dumps(inspect(), indent=2))
