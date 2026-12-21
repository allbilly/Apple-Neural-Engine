"""Host-side m1n1 run_guest.py -m script. Observe guest MMIO only.

Standalone use: python3 silicon/h13_m1n1.py TRACE.jsonl
"""
import json
import os
from pathlib import Path
import time


CONFIG = 0x26b90c000
PMGR = 0x23b700000
ZONES = ((CONFIG, 0xd0, 'counter'), (PMGR + 0x470, 4, 'ane_sys'),
         (PMGR + 0xc000, 0x40, 'ane_power'))
SCHEMA = 't8103-ane-mmio-v1'


def install(machine, destination, guest, mode):
    if (machine.adt['/chosen'].chip_id != 0x8103 or
            machine.adt['/arm-io/ane'].get_reg(0) != (0x26a000000, 0x2000000) or
            machine.adt['/arm-io/pmgr'].get_reg(0) != (PMGR, 0x8c000)):
        raise ValueError('unexpected T8103 device tree')
    if not guest.strip():
        raise ValueError('record the guest build and kernel identity')
    out = Path(destination).open('x', buffering=1)
    seq = 0
    print(json.dumps(dict(schema=SCHEMA, guest=guest, zones=ZONES)), file=out)

    def record(evt, region):
        nonlocal seq
        seq += 1
        flags = evt.flags
        print(json.dumps(dict(seq=seq, host_ns=time.monotonic_ns(), region=region,
                              cpu=int(flags.CPU), pc=int(evt.pc), addr=int(evt.addr),
                              size=1 << flags.WIDTH, multi=bool(flags.MULTI),
                              op='W' if flags.WRITE else 'R', data=int(evt.data))),
              file=out)

    for base, size, region in ZONES:
        machine.add_tracer(range(base, base + size), 'H13:' + region, mode,
                           read=record, write=record, region=region)
    return out


def summarize(lines):
    """Report delivery order only. Async events have no guest timestamp."""
    rows = iter(lines)
    header = json.loads(next(rows, '{}'))
    if (header.get('schema') != SCHEMA or header.get('zones') != list(map(list, ZONES))
            or not header.get('guest')):
        raise ValueError('wrong trace header')
    counts = {name: 0 for _, _, name in ZONES}
    config = []
    reads = {}
    anomalies = []
    for seq, line in enumerate(rows, 1):
        event = json.loads(line)
        addr = event['addr']
        if (event['seq'] != seq or event['op'] not in ('R', 'W') or
                not any(base <= addr < base + size and event['region'] == name
                        for base, size, name in ZONES)):
            raise ValueError(f'invalid trace event {seq}')
        counts[event['region']] += 1
        if event['region'] != 'counter':
            continue
        offset = addr - CONFIG
        if event['size'] != 8 or event['multi'] or offset % 8:
            anomalies.append(seq)
        elif offset == 0:
            config.append(dict(seq=seq, op=event['op'], value=hex(event['data']),
                               pc=hex(event['pc'])))
        elif offset >= 0x80 and event['op'] == 'R':
            reads[hex(offset)] = reads.get(hex(offset), 0) + 1
        else:
            anomalies.append(seq)
    return dict(guest=header['guest'], counts=counts, config=config,
                descriptor_reads=reads, unexpected_accesses=anomalies,
                dma_read_samples=reads.get('0xc0', 0))


if __name__ == '<hv_script>':
    from m1n1.hv import TraceMode

    h13_log = install(hv, os.environ['H13_TRACE'], os.environ['H13_GUEST'],  # noqa: F821
                      TraceMode.ASYNC)
    print('H13 trace registered:', h13_log.name)
elif __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    with parser.parse_args().trace.open() as stream:
        print(json.dumps(summarize(stream), indent=2))
