"""One local J313 config experiment. Run only with /usr/bin/python3 -I.

The config attempt is spent. --check-dma verifies the candidate and baseline
without module changes or counter access. There is no live DMA command.
"""
import fcntl
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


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
MOD = Path('/sys/module/ane')
PARAMS = MOD / 'parameters'
DEV = Path('/sys/bus/platform/devices/26bc04000.ane')
CONTROL = DEV / 'power/control'
DEBUG = Path('/sys/kernel/debug')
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
    check(preflight() == dict(stats='N', profile_submit='N', profile_events='N',
                              poll_sleep_us='1'), 'baseline settings changed')
    check(LOG.is_file() and not DMA_LOG.exists(),
          'missing earlier log or DMA attempt already recorded')
    print(f'Baseline {BASE_ID} idle; counter page unreserved.')
    print(f'DMA candidate {DMA_ID} and capped library verified on disk.')
    print('STOP: no module swap or counter access. Clock and firmware readiness unverified.')


def main():
    check(os.geteuid() == 0 and sys.flags.isolated, 'use sudo /usr/bin/python3 -I')
    check(sys.argv[1:] == ['--check-dma'], 'only --check-dma is available; config trial retired')
    os.umask(0o077)
    with os.fdopen(os.open(LOCK, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as lock, \
            tempfile.TemporaryDirectory(dir='/run') as temp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder = Path(temp)
        image(BASE, BASE_HASH, BASE_ID, folder / 'baseline.ko')
        check_dma(folder)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        sys.exit(f'STOP: {exc}. No module swap attempted.')
