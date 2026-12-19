"""Exercise the Asahi last-submission interface without loading a kernel module."""
import ctypes as c

import numpy as np
import pytest

from silicon.driver_timing import measure, parse_profile, status


# Driver snapshot from allbilly/ane ec00e48, Whisper diagnostic context 1
# (whisper/results/pr3905-asahi-tiny-profiled-20261008.json). Parser fixture only.
ARCHIVED = ('tasks=1779 poll_sleep_us=1 enqueue_ns=7625 push_ns=709 '
            'wait_ns=14218992 irq_ns=9000 release_ns=41 irq0=3 irq1=5 result=0')


def test_driver_snapshot():
    record = parse_profile(ARCHIVED, tasks=1779)
    assert (record['submission_ns'], record['wait_ns'], record['cleanup_ns']) == (
        8334, 14218992, 9041)
    with pytest.raises(ValueError, match='task count'):
        parse_profile(ARCHIVED)
    with pytest.raises(ValueError, match='host interval'):
        parse_profile(ARCHIVED, tasks=1779, host_ns=14218992)


@pytest.mark.parametrize('bad', [
    'no submissions profiled', ARCHIVED + ' irq0=3', ARCHIVED.replace('push_ns=709', ''),
    ARCHIVED.replace('result=0', 'result=-110'), ARCHIVED.replace('irq0=3 irq1=5', 'irq0=0 irq1=0'),
    ARCHIVED.replace('enqueue_ns=7625', 'enqueue_ns=-1'),
])
def test_bad_snapshot(bad):
    with pytest.raises(ValueError):
        parse_profile(bad, tasks=1779)


def test_driver_capabilities(tmp_path):
    assert status(tmp_path) == 'unavailable'
    enabled = tmp_path/'profile_submit'
    enabled.write_text('N\n')
    assert status(tmp_path) == 'disabled'
    enabled.write_text('Y\n')
    with pytest.raises(RuntimeError):
        status(tmp_path)
    (tmp_path/'profile_last').touch()
    assert status(tmp_path) == 'enabled'


def test_last_snapshot_per_batch(tmp_path):
    (tmp_path/'profile_submit').write_text('Y')
    last = tmp_path/'profile_last'

    class Runtime:
        count = 0

        def freeane_prepare(self, device, n, k, weights):
            return 1

        def observe_submit(self, callback):
            self.callback = callback

        def freeane_submissions(self, device):
            return self.count

        def freeane_run(self, plan, m, x, y):
            np.ctypeslib.as_array((c.c_float*(m*192)).from_address(y)).fill(192/2048)
            for wait in (12000, 17000):
                last.write_text(f'tasks=4 poll_sleep_us=1 enqueue_ns=800 push_ns=200 '
                                f'wait_ns={wait} irq_ns=900 release_ns=0 irq0=1 irq1=0 result=0')
                self.callback(wait+2000)
                self.count += 1
            return 1

        def phase_us(self, phase):
            return 33

        def freeane_weight_free(self, plan):
            self.freed = True

    lib = Runtime()
    case = measure(lib, None, 33, 192, 192, 2, tmp_path, 'enabled')
    assert lib.freed and not lib.callback
    assert case['submissions'] == 4
    assert [s['wait_ns'] for s in case['samples']] == [12000, 17000]*2
    assert case['percentiles']['submission_ns']['p50'] == 1000
    assert case['percentiles']['unaccounted_ns']['p99'] == 100
