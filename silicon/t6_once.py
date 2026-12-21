"""One local J313 DMA experiment. Run only with /usr/bin/python3 -I.

The config attempt is spent. --check-dma verifies the candidate and baseline
without module changes or counter access. --dma-once can freeze the machine.
"""
import ctypes as c
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time


KERNEL = '7.3.8+'
BASE = Path('/lib/modules/7.3.8+/extra/ane.ko')
TRIAL = Path('/home/asahi/Apple-Neural-Engine/build/t6-config-once/ane.ko')
BASE_HASH = 'c9eb50596b2edc56b5fa07ae3a40200bb3e2be670457f978fde48aba080ae851'
TRIAL_HASH = '46e21f316cfbbad7a550ac678565abaaadb977ee6b6e142da19be305f8f036f3'
BASE_ID = 'cd09b7fd8759cb78923dfe7e04f44b23609347a5'
TRIAL_ID = '882018eaa1589d843d8a91d2512b9235569317bd'
DMA = TRIAL.parent.parent / 't6-dma-probe/ane.ko'
DMA_HASH = 'dcb22d677757469091f78167a5dc3ea0b49bb8cc8e959426639db17765da91aa'
DMA_ID = '7aea33be384e410e757375731e796e93fc5dddcb'
CAPPED_HASH = '183bb2b01c599014b535e3e12625ebc28ebe8374695065ce3c1179f3adcb2ef9'
DMA_LOG = Path('/var/lib/ane-t6-dma.log')
FIXTURE_HASH = '3b3cf2fae6387b8288aae558b945e79b40517e380217d1d6cecff16cd512e9cf'
OUTPUT_HASH = '68c15852376b694cd40ae08dae62e93623a27f28ea01d456a7fe705e59e73c59'
MOD = Path('/sys/module/ane')
PARAMS = MOD / 'parameters'
DEV = Path('/sys/bus/platform/devices/26bc04000.ane')
CONTROL = DEV / 'power/control'
DEBUG = Path('/sys/kernel/debug')
TM = DEBUG / 'ane_tm_26bc04000.ane'
PERF = DEBUG / 'ane_perf_26bc04000.ane'
PAIR = DEBUG / 'ane_perf_pair_26bc04000.ane'
LOG = Path('/var/lib/ane-t6-once.log')
LOCK = Path('/home/asahi/ane.lock')
ENV = {'PATH': '/usr/sbin:/usr/bin', 'LC_ALL': 'C'}
TRIAL_ARGS = dict(profile_events='N', profile_submit='Y', stats='Y',
                  poll_sleep_us='1', perf_snapshot='N', perf_mask='0')


def check(ok, why):
    if not ok:
        raise RuntimeError(why)


def text(path):
    return Path(path).read_text().strip()


def identity():
    return (MOD / 'notes/.note.gnu.build-id').read_bytes()[16:].hex()


def bound(expected):
    check(identity() == expected and text(MOD / 'initstate') == 'live' and
          (DEV / 'driver/module').samefile(MOD) and
          Path('/sys/class/accel/accel0/device').samefile(DEV), 'wrong driver binding')
    check(text(MOD / 'refcnt') == '0', 'ANE in use; close all ANE clients')


def baseline():
    bound(BASE_ID)
    args = {k: text(PARAMS / k) for k in
            ('stats', 'profile_events', 'profile_submit', 'poll_sleep_us')}
    check(all(args[k] in ('Y', 'N') for k in ('stats', 'profile_events', 'profile_submit'))
          and 0 <= int(args['poll_sleep_us']) <= 1000, 'invalid parameters')
    return args


def check_page(iomem, mapped):
    spans = [(int(a, 16), int(b, 16)) for a, b in
             re.findall(r'^\s*([0-9a-f]+)-([0-9a-f]+) :', iomem, re.M)]
    check((0x26bc04000, 0x26bc27fff) in spans, 'engine range absent or hidden')
    overlaps = [(a, b) for a, b in spans if a <= 0x26b90ffff and b >= 0x26b90c000]
    check(overlaps == ([(0x26b90c000, 0x26b90ffff)] if mapped else []),
          f'unexpected counter page reservations: {overlaps}')


def image(source, digest, build_id, dest):
    blob = source.read_bytes()
    check(sha256(blob).hexdigest() == digest, f'wrong SHA-256: {source}')
    dest.write_bytes(blob)  # Private root-owned directory; load only verified bytes.
    notes = subprocess.check_output(['/usr/bin/readelf', '-n', dest], env=ENV, text=True)
    check(re.findall(r'Build ID: ([0-9a-f]+)', notes) == [build_id], 'wrong ELF ID')
    magic = subprocess.check_output(['/usr/bin/modinfo', '-F', 'vermagic', dest],
                                    env=ENV, text=True)
    check(magic.split()[0] == KERNEL, 'wrong vermagic')


def preflight():
    check(os.uname().release == KERNEL and os.sysconf('SC_PAGE_SIZE') == 16384,
          'kernel or page size changed')
    check(b'apple,j313' in Path('/proc/device-tree/compatible').read_bytes().split(b'\0')
          and (DEV / 'of_node/compatible').read_bytes() == b'apple,t8103-ane\0',
          'wrong machine')
    check(text('/proc/sys/kernel/modules_disabled') == '0' and
          text('/sys/module/module/parameters/sig_enforce') == 'N' and
          '[none]' in text('/sys/kernel/security/lockdown'), 'module policy changed')
    check(text('/sys/module/ane_dt/initstate') == 'live', 'missing ane_dt')
    check(os.path.ismount(DEBUG) and (DEBUG / 'ane_tm_26bc04000.ane').exists()
          and not PAIR.exists(), 'unexpected debugfs layout')
    check_page(text('/proc/iomem'), False)
    check(text(CONTROL) == 'auto' and text(DEV / 'power/runtime_status') == 'suspended',
          'expected idle autosuspended device')
    return baseline()


def insert(path, args):
    subprocess.run(['/usr/sbin/insmod', path, *(f'{k}={v}' for k, v in args.items())],
                   check=True, env=ENV)


def remove():
    subprocess.run(['/usr/sbin/rmmod', 'ane'], check=True, env=ENV)


def kernel_messages(fd, log):
    fault = False
    while True:
        try:
            row = os.read(fd, 65536).decode(errors='replace')
        except BlockingIOError:
            break
        check(row, 'lost kernel log')
        if re.search(r'26bc04000|ane[_ :]|dart|SError|wedge|oops|BUG:|WARNING:|fault',
                     row, re.I):
            log(row.rstrip())
            fault |= bool(re.search(r'SError|wedg|oops|BUG:|WARNING:|\bfault|timeout|\bstall',
                                    row, re.I))
    check(not fault, 'possible kernel fault; inspect log')


def experiment(folder, original, log, drain):
    remove()
    safe = True
    try:
        insert(folder / 'trial.ko', TRIAL_ARGS)
        bound(TRIAL_ID)
        check(all(text(PARAMS / k) == v for k, v in TRIAL_ARGS.items()),
              'trial parameter mismatch')
        check_page(text('/proc/iomem'), True)
        check(PAIR.is_file() and 'in_flight 0' in text(DEV / 'ane_stats').splitlines(),
              'trial debugfs/stats unavailable or busy')
        CONTROL.write_text('on\n')
        check(text(DEV / 'power/runtime_status') == 'active', 'runtime PM inactive')
        safe = False
        drain()
        safe = True
        log('Reserved 0x26b90c000-0x26b90ffff. About to attempt one config read.')
        os.sync()
        safe = False
        (PARAMS / 'perf_snapshot').write_text('Y\n')
        check(text(PARAMS / 'perf_snapshot') == 'Y', 'snapshot did not arm')
        with PAIR.open('rb', buffering=0) as pair:
            data = pair.read(512)
        (PARAMS / 'perf_snapshot').write_text('N\n')
        log(f'Raw response: {data!r}')
        drain()
        check(text(DEV / 'power/runtime_status') == 'active' and
              text(PARAMS / 'perf_snapshot') == 'N', 'unexpected post-read state')
        safe = True
        match = re.fullmatch(rb'# mask=0(?:x0)? status=0x8\ncfg ANE_PERF_CONFIG ([0-9a-f]{1,16})\n', data)
        check(match, 'no valid config response; do not retry')
        value = int(match[1], 16)
        label = {0: 'zero', 0xfff: 'Stop-like', 0xfff00000fff: 'Start-like'}.get(
            value, 'unexpected')
        log(f'Config {value:#018x} ({label}, unverified). No further reads.')
    finally:
        if not safe:
            log('Read state uncertain. Do not unload or retry. Reboot to baseline.')
        else:
            if MOD.exists():
                check(identity() == TRIAL_ID, 'unexpected module; reboot to baseline')
                if text(CONTROL) != 'auto':
                    CONTROL.write_text('auto\n')
                remove()
            insert(folder / 'baseline.ko', original)
            check(baseline() == original and text(CONTROL) == 'auto', 'rollback mismatch')
            check_page(text('/proc/iomem'), False)
            log('Baseline driver, parameters and power policy restored.')


def check_dma(folder):
    image(DMA, DMA_HASH, DMA_ID, folder / 'dma.ko')
    library = DMA.parent.parent / 'cliff-capped.so'
    check(sha256(library.read_bytes()).hexdigest() == CAPPED_HASH, 'wrong capped library')
    original = preflight()
    check(original == dict(stats='N', profile_submit='N', profile_events='N',
                              poll_sleep_us='1'), 'baseline settings changed')
    check(LOG.is_file() and not DMA_LOG.exists(),
          'missing earlier log or DMA attempt already recorded')
    print(f'Baseline {BASE_ID} idle; counter page unreserved.', flush=True)
    print(f'DMA candidate {DMA_ID} and capped library verified on disk.', flush=True)
    return original


def load_inputs(folder):
    # No imports from the checkout or virtual environment as root.
    build = DMA.parent.parent
    blob = (build / 'cliff-capped.so').read_bytes()
    check(sha256(blob).hexdigest() == CAPPED_HASH, 'library changed')
    private = folder / 'capped.so'
    private.write_bytes(blob)
    data = (build / 't6-dma-probe.bin').read_bytes()
    check(len(data) == 8912896 and sha256(data).hexdigest() == FIXTURE_HASH,
          'wrong discovery T fixture')
    lib = c.CDLL(str(private))
    p, i = c.c_void_p, c.c_int
    for name, result, args in [
            ('open', p, []), ('close', None, [p]), ('weight_free', None, [p]),
            ('prepare', p, [p, i, i, p]), ('plan_info', i, [p, p, i]),
            ('submissions', c.c_uint64, [p]), ('run', i, [p, i, p, p])]:
        fn = getattr(lib, 'freeane_' + name)
        fn.restype, fn.argtypes = result, args
    return lib, c.create_string_buffer(data, len(data))


def one_job(lib, data, arm):
    out = c.create_string_buffer(32 * 1024 * 4)
    c.memset(out, 255, len(out))
    info = (c.c_longlong * 13)()
    device = lib.freeane_open()
    check(device, 'open failed')
    plan = None
    try:
        plan = lib.freeane_prepare(device, 1024, 4096, data)
        check(plan and lib.freeane_plan_info(plan, info, len(info)) == 13 and
              list(info) == [1024, 4096, 1, 1, 0, 0, 1024, 4096, 1024, 4096,
                             0, 8388608, 8388608], 'unexpected T plan')
        check(lib.freeane_submissions(device) == 0, 'unexpected prior submission')
        arm()
        ok = lib.freeane_run(plan, 32, c.byref(data, 8388608), out)
        check(ok == 1 and lib.freeane_submissions(device) == 1, 'submission failed')
        return sha256(out.raw).hexdigest()
    finally:
        if plan:
            lib.freeane_weight_free(plan)
        lib.freeane_close(device)


def validate_dma(record):
    check(record['output_sha256'] == OUTPUT_HASH, 'incorrect projection output')
    match = re.fullmatch(
        r'# captured=1 lost=0 capacity=64 head=1\nsample 0 id 1 ns (\d+) mask 0x100 status 0x8 paired 1\n'
        r's8 ANE_DMA_READ_BYTES ([0-9a-f]{1,16})\nd8 ANE_DMA_READ_BYTES ([0-9a-f]{1,16})',
        record['counters'])
    check(match, 'invalid DMA ring')
    end_ns, a, b = int(match[1]), int(match[2], 16), int(match[3], 16)
    lines = record['events'].splitlines()
    rows = [line.split() for line in lines[2:]]
    check(len(rows) >= 7 and lines[0] == f'# overwritten=0 head={len(rows)}' and
          lines[1] == '# seq id ns nid tasks kind line info tick rc' and
          [r[5] for r in rows] == ['B', 'P'] + ['E']*(len(rows)-3) + ['F'] and
          all(len(r) == 10 and r[:2] == [str(j), '1'] and r[3:5] == ['64', '4']
              and r[9] == '0' for j, r in enumerate(rows)), 'unexpected TM trace')
    times = [int(r[2]) for r in rows]
    check(times == sorted(times) and times[0] <= record['start_ns'] <= times[1]
          and times[-2] <= end_ns <= times[-1], 'counter timing')
    for info in (0x03400000, 0x05400003):
        hits = [r for r in rows if int(r[7]) == info]
        check(len(hits) == 2 and {r[6] for r in hits} == {'0', '1'} and
              hits[0][8] == hits[1][8], 'IRQ mismatch')
    check(max(a, b) < 2**64-1, 'suspect all-ones')
    verdict = ('increase' if b > a else 'decrease' if b < a else
               'equal-nonzero' if a else 'both-zero')
    return f'DMA read raw: {a} -> {b}; {verdict}; prediction_met={b > a}; uncalibrated.'


def dma_swap(folder, original, inputs, log, drain):
    args = dict(stats='Y', profile_submit='Y', profile_events='Y',
                poll_sleep_us='1', probe_pid=str(os.getpid()))
    safe = True

    def arm():
        nonlocal safe
        safe = False
        check(text(TM) == '# overwritten=0 head=0\n# seq id ns nid tasks kind line info tick rc'
              and text(PERF) == '# captured=0 lost=0 capacity=64 head=0'
              and text(DEV/'ane_stats') == 'busy_ns 0\njobs 0\nin_flight 0'
              and text(PARAMS/'probe_start_ns') == '0', 'unexpected initial rings or stats')
        check(text(DEV/'power/runtime_status') == 'active', 'inactive before launch')
        drain()
        log('T verified. One submission now; at most two DMA reads. Never retry.')

    remove()
    try:
        insert(folder/'dma.ko', args)
        bound(DMA_ID)
        check(not PAIR.exists() and all(text(PARAMS/k) == v for k, v in args.items()),
              'unexpected probe interface')
        check_page(text('/proc/iomem'), True)
        CONTROL.write_text('on\n')
        safe = False
        drain()
        check(text(DEV/'power/runtime_status') == 'active', 'runtime PM unavailable')
        safe = True  # A rejected plan can roll back before arm() starts.
        output = one_job(*inputs, arm)
        record = dict(output_sha256=output, events=text(TM), counters=text(PERF),
                      start_ns=int(text(PARAMS/'probe_start_ns')), stats=text(DEV/'ane_stats'))
        log(json.dumps(record, sort_keys=True))
        drain()
        bound(DMA_ID)
        check(re.fullmatch(r'busy_ns \d+\njobs 1\nin_flight 0', record['stats'])
              and text(DEV/'power/runtime_status') == 'active', 'unexpected job or power state')
        summary = validate_dma(record)
        safe = True
        log(summary)
    finally:
        if not safe:
            log('Uncertain probe state. Reboot to baseline; do not retry or unload.')
        else:
            if MOD.exists():
                drain()
                bound(DMA_ID)
                CONTROL.write_text('auto\n')
                remove()
            insert(folder/'baseline.ko', original)
            for _ in range(50):
                if text(DEV/'power/runtime_status') == 'suspended':
                    break
                time.sleep(0.1)
            check(preflight() == original, 'baseline restoration failed')
            drain()
            log('Rollback verified: baseline driver, parameters, auto and suspended. STOP.')


def dma_once(folder, original, inputs):
    for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, signal.SIG_IGN)
    with open('/dev/kmsg', 'rb', buffering=0, opener=lambda p, f:
              os.open(p, f | os.O_NONBLOCK)) as messages, DMA_LOG.open('x') as out:
        def log(line):
            print(line, file=out, flush=True)
            os.fsync(out.fileno())
            print(line, flush=True)

        fd = messages.fileno()
        os.lseek(fd, 0, os.SEEK_END)
        log(f'Attempt consumed: {KERNEL} baseline={BASE_HASH} probe={DMA_HASH} '
            f'library={CAPPED_HASH} fixture={FIXTURE_HASH} pid={os.getpid()}')
        os.sync()
        check(preflight() == original, 'state changed before swap')
        dma_swap(folder, original, inputs, log, lambda: kernel_messages(fd, log))


def main():
    check(os.geteuid() == 0 and sys.flags.isolated, 'use sudo /usr/bin/python3 -I')
    check(sys.argv[1:] in (['--check-dma'], ['--dma-once']), 'config trial retired')
    os.umask(0o077)
    with os.fdopen(os.open(LOCK, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as lock, \
            tempfile.TemporaryDirectory(dir='/run') as temp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder = Path(temp)
        image(BASE, BASE_HASH, BASE_ID, folder / 'baseline.ko')
        original = check_dma(folder)
        inputs = load_inputs(folder)
        if sys.argv[1] == '--check-dma':
            print('No swap or counter access. Clock and firmware readiness unverified.')
            return
        dma_once(folder, original, inputs)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        sys.exit(f'STOP: {exc}. If swap began without verified rollback, reboot. Never retry.')
