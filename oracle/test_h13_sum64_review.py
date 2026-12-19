"""Offline checks only. Optional integration uses the reviewed compiler artifact."""
import os
from pathlib import Path
import subprocess

import pytest

from silicon import h13_sum64_review as review


def fields():
    header = [0x02000000, 0, 0x42a, 0, 0xfff86a, 0, 0x30009800, 0, 0x25024, 0]
    regs = {0: 0x10040, 0x24: 0x10001, 0x4800: 0, 0x8800: 0, 0x880c: 0x3f800000,
            0x13800: 0x33881, 0x13804: 0x8880, 0x17800: 0x40000c1}
    surfaces = {}
    for name, bank, width, base, span in [('x', 4, 64, 0x13808, 128), ('y', 5, 1, 0x17804, 64)]:
        regs.update({base+4*i: v for i, v in enumerate([0]+[span]*4)})
        surfaces[name] = dict(bank=bank, binding=bank-3, element_code=5, shape=[1, 1, 1, width],
                              strides=[span]*3+[2], total_bytes=span)
    return header, regs, surfaces, {4: 16384, 5: 16384}


@pytest.mark.parametrize('word,value', [(0, 0), (0, 0x02400000), (1, 125 << 16),
                                        (7, 512), (8, 0x24025), (9, 0x21)])
def test_header(word, value):
    header, *rest = fields()
    review.check_task(header, *rest)
    header[word] = value
    with pytest.raises(ValueError, match='termination'):
        review.check_task(header, *rest)


@pytest.mark.parametrize('addr', [0, 0x24, 0x880c, 0x13800, 0x17800,
                                  *range(0x13808, 0x1381c, 4), *range(0x17804, 0x17818, 4)])
def test_changed_register(addr):
    header, regs, *rest = fields()
    regs[addr] ^= 1
    with pytest.raises(ValueError):
        review.check_task(header, regs, *rest)


@pytest.mark.parametrize('change', ['reverse', 'short', 'compact', 'extra', 'alias'])
def test_buffers(change):
    header, regs, surfaces, sizes = fields()
    if change == 'reverse':
        surfaces['x']['bank'], surfaces['y']['bank'] = 5, 4
    elif change == 'short':
        sizes[4] = 127
    elif change == 'compact':
        surfaces['y']['strides'] = [2]*4
    elif change == 'extra':
        sizes[1] = 16384
    else:
        surfaces['y']['bank'] = 4
    with pytest.raises(ValueError):
        review.check_task(header, regs, surfaces, sizes)


def test_unreviewed_source(tmp_path):
    for name in review.SOURCES:
        file = tmp_path/name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b'changed')
    with pytest.raises(ValueError, match='driver sources'):
        review.check_driver(tmp_path)


@pytest.mark.skipif('H13_REVIEW_ROOT' not in os.environ, reason='requires pinned macOS artifact')
def test_exact_apple_image_and_host_envelope(tmp_path):
    folder = Path(os.environ['H13_REVIEW_ROOT'])/'bundles'/review.CASE
    driver = Path.home()/'ane_driver'
    h = review.h13_loader.reader(Path.home()/'ane/gpt2/hwx.py')
    report = review.review(folder, driver, h)
    assert not report['qualified'] and not report['hardware_execution']
    assert len(report['unresolved']) == 4
    data = (folder/'0.hwx').read_bytes()
    text = data[16384:]
    for pos in (0, 503, 504, 512, 32767):
        bad = bytearray(text)
        bad[pos] ^= 1
        with pytest.raises(ValueError):
            review.check_text(bad, bad[:504], bad[512:16896])
    with pytest.raises(ValueError, match='constant'):
        review.check_text(text, text[:504], bytes(16383))
    # Compile only the pinned pure size predicate, without a kernel or device.
    for name in ('ane_submit.h', 'uapi/drm/ane_accel.h'):
        (tmp_path/Path(name).name).write_bytes((driver/name).read_bytes())
    source = tmp_path/'sizes.c'
    source.write_text('''
#include <errno.h>
#include <stdint.h>
typedef uint32_t u32, __u32;
typedef uint64_t u64, __u64;
#include "ane_accel.h"
#include "ane_submit.h"
int main(void) {
    if (ane_check_sizes(%(count)d, %(first_bytes)d, %(task_bytes)d,
                        %(command_allocation)d, %(bootstrap_allocation)d)) return 1;
    if (!ane_check_sizes(1, 504, 32768, 32768, 16384)) return 2;
    if (!ane_check_sizes(1, 504, 32768, 49152, 503)) return 3;
    if (!ane_check_sizes(1, 504, 503, 49152, 16384)) return 4;
    return 0;
}
''' % report['envelope'])
    binary = tmp_path/'sizes'
    subprocess.run(['cc', '-std=c11', '-Wall', '-Werror', source, '-o', binary], check=True)
    subprocess.run([binary], check=True)
