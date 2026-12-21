"""Prepare the original T2 evidence for a reviewer. Never attest placement."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
from zipfile import ZipFile

import numpy as np

from silicon.audit_h13 import decode, require
from silicon.h13_sum64_review import BOOT, CASE, IMAGE, PAGE, TASK, check_task, check_text
from silicon.import_sum64 import FIXED
from silicon.reduction import FILLS, MODELS, predict_row


def digest(raw):
    return sha256(raw).hexdigest()


def prepare(artifact, receipt, out):
    raw = receipt.read_bytes()
    require(digest(raw) == '2ffa4e7107491bf7f65305fa9bd11e12c5dddffe5f640255a4096bc4fe71a337',
            'expected original T2 receipt')
    record = json.loads(raw)
    with np.load(Path(__file__).with_name('m1_reduce_w64.npz')) as archive:
        meta = json.loads(str(archive['metadata']))
        x = archive[CASE+'__x'].reshape(-1, 64)
        y = archive[CASE+'__'+CASE].ravel()
    case, = [c for c in meta['cases'] if c['case'] == CASE]
    require(record['hwx_sha256'] == case['hwx_sha256'] == IMAGE and
            record['task_sha256'] == TASK and record['bootstrap_sha256'] == BOOT and
            record['module_build_id'] == meta['module_build_id'] and
            record['kernel_release'] == meta['kernel_release'], 'capture identity')
    require(digest(artifact.read_bytes()) == meta['artifact_zip_sha256'], 'compiler ZIP')
    with ZipFile(artifact) as z:
        files = {name: z.read(f'bundles/{CASE}/{name}') for name in
                 ('0.hwx', '0.json', '0.callback.plist', 'model.mil', 'manifest.json')}
    require(digest(files['0.hwx']) == IMAGE, 'HWX')
    info = json.loads(files['0.json'])
    task, = info['task_descriptors']
    descriptor, regs, banks = decode(task, 0, 1)
    require(banks == [4, 5], 'bank order')
    ports = {name: dict(port, bank=bank) for name, bank, port in
             zip(('x', 'y'), banks, info['tensor_descriptors'], strict=True)}
    check_task(struct.unpack_from('<10I', descriptor), regs, ports, {4: PAGE, 5: PAGE})
    text = files['0.hwx'][PAGE:3*PAGE]
    check_text(text, descriptor, text[512:512+PAGE])
    rows = []
    profiles = {}
    require(len(record['submissions']) == 4, 'submission count')
    for i, first in enumerate((0x3c00, 0x6c00)):
        row = struct.pack('<64H', first, *([0x3c00]*63))
        require(x[i].tobytes() == row, 'Batch B input')
        runs = []
        for j, fill in enumerate(FILLS):
            index = 2*i+j
            entry = record['submissions'][index]
            output = bytes.fromhex(entry['output_row_hex'])
            require(entry['input_hex'] == row.hex() and int(entry['fill'], 16) == fill and
                    entry['tail_untouched'] and entry['boot_intact'] and entry['ioctl_return'] == 0
                    and output == struct.pack('<H', y[i])+bytes(62), 'submission mismatch')
            profile = entry['profile_last']
            fields = dict(item.split('=') for item in profile.split())
            require(fields['tasks'] == '1' and fields['result'] == '0' and
                    fields['irq0'] == fields['irq1'] == '3' and profile not in profiles.values(),
                    'missing, repeated or unsuccessful profile')
            key = f'submissions[{index}]'
            profiles[key] = profile
            runs.append(dict(fill=fill, submissions=1, input_sha256=digest(row),
                             output_hex=output[:2].hex(), event_id=key))
        rows.append(dict(input_hex=row.hex(), runs=runs))
        print(f'row {i}: observed={y[i]:04x}', *(f'{m}={predict_row(row,m):04x}' for m in MODELS))
    out.mkdir()
    files.update({'descriptor.bin': descriptor, 'admission.json': raw})
    for name, content in files.items():
        (out/name).write_bytes(content)
    # These are receipt indices, not driver-issued job identifiers.
    (out/'profiles.json').write_text(json.dumps(profiles, indent=2)+'\n')
    (out/'rows.draft.json').write_text(json.dumps(dict(FIXED, descriptor_sha256=TASK,
                                                       rows=rows), indent=2)+'\n')
    print('Unreviewed: profile_last is global; job attribution requires independent evidence.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('artifact', 'receipt', 'out'):
        parser.add_argument(name, type=Path)
    prepare(**vars(parser.parse_args()))
