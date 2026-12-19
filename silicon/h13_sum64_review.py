"""Offline T2 review of one Apple HWX and standalone driver source, never an admission."""
import argparse
import json
from pathlib import Path
import struct

from silicon import h13_loader
from silicon.audit_h13 import decode, require
from silicon.h13_bundle import digest

CASE = 'reduce_probe_sum_ax3_1x1x1x64'
MANIFEST = 'b4a7e33e0c164bdfd6a1340f5765d626d8d14ea714fac517f48292aa4147549b'
IMAGE = '9f8d514c00bc8040e97e4bd75487318a98c067a66a6e38001728ff2708ab288f'
TASK = '5fac9660457fb3fb0501e20049cf650e018ce3b7b8bc03ed64a33e766dfabb6e'
BOOT = '8dcdc3f3d9c3702e2e727ee2d03b5202621012b34028793fbf2ddd088eba5e01'
SOURCES = ('ane_drv.c', 'ane_tm.c', 'ane_submit.h', 'uapi/drm/ane_accel.h', 'ane.h', 'ane_tm.h')
DRIVER = '5a96995e4c2832eac8600a3051eb808b1eb2bb26312217903c02ee030e9a6975'
PAGE = 16384


def check_driver(root):
    require(digest(b''.join((root/name).read_bytes() for name in SOURCES)) == DRIVER,
            'driver sources changed; review required')


def check_task(header, regs, surfaces, capacities):
    # Direction matters. Checking only the unordered selector set also accepts
    # the reconstructed ANEC's opposite input/output allocation.
    require(tuple(header) == (0x02000000, 0, 0x42a, 0, 0xfff86a, 0, 0x30009800,
                              0, 0x25024, 0), 'task identity, termination or BAR selectors')
    require(set(surfaces) == {'x', 'y'} and set(capacities) == {4, 5}, 'port inventory')
    require((regs[0], regs[0x24], regs[0x4800], regs[0x8800], regs[0x880c]) ==
            (0x10040, 0x10001, 0, 0, 0x3f800000), 'width-64 sum operation')
    require((regs[0x13800], regs[0x13804], regs[0x17800]) ==
            (0x33881, 0x8880, 0x40000c1), 'DMA mode')
    for name, bank, binding, width, base, span in (
            ('x', 4, 1, 64, 0x13808, 128), ('y', 5, 2, 1, 0x17804, 64)):
        port = surfaces[name]
        require(port == dict(bank=bank, binding=binding, element_code=5,
                             shape=[1, 1, 1, width], strides=[span, span, span, 2],
                             total_bytes=span), 'direction or port geometry')
        require([regs[base+4*i] for i in range(5)] == [0, span, span, span, span]
                and span <= capacities[bank] == PAGE, 'declared DMA span or allocation')


def check_text(text, descriptor, constants):
    require(len(text) == 2*PAGE and text[:504] == descriptor and
            digest(descriptor) == TASK and not any(text[504:]), 'command image or padding')
    require(constants == bytes(PAGE), 'constant section')
    # The training loader copies the complete text and allocates one extra
    # byte when there are no coefficients. GEM rounds up to the next page.
    command = ((len(text)+1+PAGE-1)//PAGE)*PAGE
    require(((len(text)+15) & ~15) < command, 'synthesized BAR 1 outside command')
    bootstrap = bytearray(descriptor)
    bootstrap[2] = 0x40
    require(digest(bootstrap) == BOOT, 'bootstrap NID')
    return dict(task_bytes=len(text), first_bytes=len(descriptor), count=1,
                command_allocation=command, synthesized_bar1_offset=len(text),
                bootstrap_allocation=PAGE, constants_allocation=len(constants))


def review(folder, driver, parser):
    check_driver(driver)
    require(folder.name == CASE, 'wrong graph')
    report = h13_loader.audit(folder, MANIFEST, parser)
    image, = report['images']
    require(image.get('port_metadata') == '0.callback.plist' and len(image['ports']) == 2
            and image['task_sizes'] == [504] and image['coefficient_bytes'] == 0,
            'missing callback or unexpected task layout')
    data = (folder/'0.hwx').read_bytes()
    require(digest(data) == IMAGE, 'wrong image')
    c = parser.parse_container(data)
    t = c['thread']
    require(t['bars'] == [0x30008000, 0x30008200, 0, 0, 0x30000000, 0x30004000]+[0]*26
            and t['td_count'] == 1 and t['td_size'] == 504, 'thread layout')
    text, = [s for s in c['segments'] if s['name'] == '__TEXT']
    raw = data[text['fileoff']:text['fileoff']+text['filesize']]
    sections = {s['name']: s for s in c['sections'] if s['segment'] == '__TEXT'}
    for name, offset, size in [('__text', 0, 504), ('__const', 512, PAGE)]:
        section = sections[name]
        require(section['addr'] == text['vmaddr']+offset and section['size'] == size
                and section['offset'] == text['fileoff']+offset, 'section bounds')
    task, = parser.parse_tasks(raw, 504, 1)
    decoded, = json.loads((folder/'0.json').read_bytes())['task_descriptors']
    descriptor, regs, banks = decode(decoded, 0, 1)
    require(regs == task['registers'] and banks == [4, 5] and
            digest(raw) == image['relocated_sha256'], 'decoder or relocation disagreement')
    check_task(task['header'], regs, image['layout']['surfaces'], image['buffers'])
    envelope = check_text(raw, descriptor, raw[512:512+PAGE])
    return dict(hwx_sha256=IMAGE, driver_source_sha256=DRIVER, descriptor_sha256=TASK,
                bootstrap_sha256=BOOT, envelope=envelope, ports=image['layout']['surfaces'],
                training_loader_issues=image['issues'], hardware_execution=False, qualified=False,
                unresolved=['runtime buffer immutability and per-job DMA containment',
                            'completion identity and fault attribution',
                            'timeout quiescence and recovery before buffer release',
                            'independent physical placement and completion evidence'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--driver', type=Path, default=Path.home()/'ane_driver')
    p.add_argument('--reader', type=Path, default=Path.home()/'ane/gpt2/hwx.py')
    args = p.parse_args()
    print(json.dumps(review(args.folder, args.driver, h13_loader.reader(args.reader)), indent=2))
