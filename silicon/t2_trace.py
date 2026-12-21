"""Export unreviewed T2 placement records from a single-process strace log."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import struct

from silicon.audit_h13 import require
from silicon.import_sum64 import FIXED, unique_object
from silicon.reduction import FILLS
from silicon.t2_apple_sum64 import HWX_SHA256, TASK_SHA256, TD_SIZE, load_pinned_hwx


def export(folder, hwx):
    text, _ = load_pinned_hwx(hwx)
    record = json.loads((folder/'admission.json').read_bytes(), object_pairs_hook=unique_object)
    require(record['device'] == '/dev/accel/accel0' and record['hwx_sha256'] == HWX_SHA256
            and record['task_sha256'] == TASK_SHA256 and len(record['submissions']) == 4,
            'unexpected capture')
    lines = (folder/'syscalls.log').read_text().splitlines()
    trace = [(n, line) for n, line in enumerate(lines, 1)
             if ('write(2<' in line and '"T2_' in line) or
             ('ioctl(' in line and '/dev/accel/' in line and '0x64, 0x43,' in line)]
    require(len(trace) == 12, 'expected exactly four bracketed submits')
    events, rows = {}, []
    previous = 0
    markers = set()
    for i, run in enumerate(record['submissions']):
        (start, begin), (number, call), (end, finish) = trace[3*i:3*i+3]
        match = re.fullmatch(
            r'[\d.]+ ioctl\((\d+)</dev/accel/accel0<char 261:0>>, '
            r'_IOC\(_IOC_READ\|_IOC_WRITE, 0x64, 0x43, 0x98\), 0x[0-9a-f]+\) = 0 <[\d.]+>',
            call)
        require(match and start+1 == number == end-1, 'missing synchronous ANE completion')
        if i == 0:
            fd = match[1]
            request = run['request_hex']
            size, count, length, *handles = struct.unpack('<QII34I', bytes.fromhex(request))
            require((size, count, length) == (32768, 1, TD_SIZE) and
                    [j for j, h in enumerate(handles) if h] == [0, 2, 4, 5, 32] and
                    len(set(handles)) == 6, 'unexpected command layout')
        x = struct.pack('<64H', 0x3c00 if i < 2 else 0x6c00, *([0x3c00]*63))
        digest = sha256(x).hexdigest()
        fill = FILLS[i % 2]
        marker = run['event_id']
        require(re.fullmatch(r'\d+:\d+', marker) and marker not in markers, 'invalid marker')
        markers.add(marker)
        output = run['output_row_hex']
        require(i >= 2 or output[:4] == '0054', 'ones control mismatch')
        require(match[1] == fd and run['request_hex'] == request and
                previous < run['start_ns'] < run['end_ns'] and run['ioctl_return'] == 0 and
                run['tail_untouched'] and run['boot_intact'] and run['input_hex'] == x.hex()
                and run['fill'] == hex(fill) and len(bytes.fromhex(output)) == 64,
                'receipt mismatch')
        previous = run['end_ns']
        require(f'"T2_BEGIN {marker} {TASK_SHA256} {digest} {fill} {request}\\n"' in begin
                and f'"T2_END {marker} 0 {output}\\n"' in finish, 'trace marker mismatch')
        event = f'syscalls.log:{number}:{marker}'
        events[event] = dict(placement='ANE', op='reduce_sum', inputs=1, status='completed',
                             input_sha256=digest, fill=fill)
        if i % 2 == 0:
            rows.append(dict(input_hex=x.hex(), runs=[]))
        else:
            require(rows[-1]['runs'][0]['output_hex'] == output[:4], 'fill disagreement')
        rows[-1]['runs'].append(dict(fill=fill, submissions=1, input_sha256=digest,
                                     output_hex=output[:4], event_id=event))
    placement = dict(schema='freeane-placement-v1', device=FIXED['device'],
                     descriptor_sha256=TASK_SHA256, events=events)
    payload = (json.dumps(placement, indent=2)+'\n').encode()
    manifest = dict(FIXED, descriptor_sha256=TASK_SHA256,
                    placement_sha256=sha256(payload).hexdigest(), rows=rows)
    out = folder/'unreviewed'
    out.mkdir()
    (out/'descriptor.bin').write_bytes(text[:TD_SIZE])
    (out/'placement.json').write_bytes(payload)
    (out/'rows.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print('Four synchronous ANE submissions matched. Independent review pending.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('hwx', type=Path)
    export(**vars(p.parse_args()))
