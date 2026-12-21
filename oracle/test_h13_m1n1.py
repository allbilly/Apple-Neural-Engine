import json
from types import SimpleNamespace

import pytest

from silicon import h13_m1n1 as h13


def test_guest_trace(tmp_path):
    hooks = []

    def register(zone, name, mode, read, write, region):
        assert mode == 'async' and name == 'H13:' + region
        hooks.append((zone, read, write, region))

    machine = SimpleNamespace(add_tracer=register, adt={
        '/chosen': SimpleNamespace(chip_id=0x8103),
        '/arm-io/ane': SimpleNamespace(get_reg=lambda i: (0x26a000000, 0x2000000)),
        '/arm-io/pmgr': SimpleNamespace(get_reg=lambda i: (0x23b700000, 0x8c000)),
    })
    path = tmp_path / 'trace.jsonl'
    with h13.install(machine, path, 'synthetic', 'async'):
        assert len(hooks) == 3
        for addr, write, width in [(h13.PMGR + 0x470, 1, 2), (h13.PMGR + 0xc008, 0, 2),
                                   (h13.CONFIG, 1, 3), (h13.CONFIG, 0, 3),
                                   (h13.CONFIG + 0xc0, 0, 3), (h13.CONFIG + 4, 0, 2)]:
            (zone, read, store, region), = [h for h in hooks if addr in h[0]]
            flags = SimpleNamespace(WRITE=write, WIDTH=width, MULTI=0, CPU=0)
            (store if write else read)(SimpleNamespace(flags=flags, pc=4, addr=addr,
                                                      data=0xfff00000fff), region=region)
    lines = path.read_text().splitlines()
    report = h13.summarize(lines)
    assert [e['op'] for e in report['config']] == ['W', 'R']
    assert report['dma_read_samples'] == 1
    assert report['unexpected_accesses'] == [6]
    assert json.loads(lines[1])['region'] == 'ane_sys'
    with pytest.raises(ValueError, match='invalid trace event'):
        h13.summarize(lines[:2] + lines[3:])
    with pytest.raises(FileExistsError):
        h13.install(machine, path, 'synthetic', 'async')
    machine.adt['/chosen'].chip_id = 0x8112
    with pytest.raises(ValueError, match='device tree'):
        h13.install(machine, tmp_path / 'other', 'synthetic', 'async')
