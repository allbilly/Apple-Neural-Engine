"""Read-only T8103 driver assessment. Never load a module or submit work."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import re
import struct
import subprocess
import tempfile

from silicon import anec_compat


BASE = 'b045eb2fe1f1067795cc571de4e3bf10192a7c88'
PROFILE = 'ec00e48bb3312b5df4a63dfd2fa48a9a42334ac2'
NODE = Path('/sys/class/accel/accel0/device')


def run(*args):
    return subprocess.check_output(args)


def build_id(note):
    if len(note) != 36 or note[:16] != struct.pack('<III4s', 4, 20, 3, b'GNU\0'):
        raise ValueError('unexpected module note')
    return note[16:].hex()


def module(path):
    dis = run('objdump', '-dr', path).split(b'Disassembly of section', 1)[1]
    note = run('readelf', '-n', path)
    ident, = re.findall(rb'Build ID: ([0-9a-f]{40})\n', note)
    return dict(path=str(path), sha256=sha256(path.read_bytes()).hexdigest(),
                build_id=ident.decode(), disassembly_sha256=sha256(dis).hexdigest(),
                vermagic=run('modinfo', '-F', 'vermagic', path).decode().strip(),
                compilers=run('readelf', '-p', '.comment', path).decode().strip().splitlines()[1:],
                profile_submit=b'profile_submit:' in run('modinfo', '-F', 'parm', path))


def rebuild(repo, rev, reference, kernel):
    if rev not in (BASE, PROFILE):
        raise ValueError('unreviewed source')
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)/'kmod'
        for name in ('Makefile', 'ane.h', 'ane_drv.c', 'ane_tm.c', 'ane_tm.h',
                     'uapi/drm/ane_accel.h'):
            path = src/name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(run('git', '-C', repo, 'show', f'{rev}:kmod/{name}'))
        evidence = {}
        for name, markers in {
            'ane_drv.c': ('args->tsk_size >=', 'btsp = bo_lookup', 'ane_tm_execute(ane',
                          'iommu_map(ane->domain', 'ane_iommu_map_pages(ane, bo)',
                          'ane_iommu_unmap_pages(ane, bo)'),
            'ane_tm.c': ('status & TM_IS_IDLE', 'err = ane_tm_get_status(', 'ane_tm_handle_irq(ane'),
        }.items():
            lines = (src/name).read_text().splitlines()
            for marker in markers:
                hits = [f'{name}:{i}: {line.strip()}' for i, line in enumerate(lines, 1)
                        if marker in line]
                if not hits:
                    raise ValueError(f'missing review anchor: {marker}')
                evidence[marker] = hits
        # Keep the absolute source path in debug records stable across runs.
        run('make', '-s', '-C', kernel, f'M={src}',
            f'KCFLAGS=-ffile-prefix-map={src}={repo}/kmod', 'ane.ko')
        rebuilt = module(src/'ane.ko')
        del rebuilt['path']
        return dict(revision=rev, reference=reference, rebuilt=rebuilt, evidence=evidence,
                    byte_match=rebuilt['sha256'] == reference['sha256'],
                    instruction_match=rebuilt['disassembly_sha256'] == reference['disassembly_sha256'])


def assess(loaded, release, installed, profile, abi_error, group_type):
    blocks = []
    if installed['reference']['build_id'] != loaded:
        blocks.append('installed module differs from loaded module')
    if installed['reference']['vermagic'].split()[0] != release:
        blocks.append('kernel release mismatch')
    if profile['reference']['build_id'] != loaded:
        blocks.append('profiling module is not loaded')
    if not installed['byte_match']:
        blocks.append('pre-profile rebuild did not reproduce installed module')
    if abi_error:
        blocks.append(abi_error)
    if group_type != 'DMA':
        blocks.append('unverified IOMMU domain')
    # Manual findings scoped to these two immutable revisions. Neither
    # instruction similarity nor a matching build ID upgrades this review.
    if (installed['revision'], profile['revision']) != (BASE, PROFILE):
        raise ValueError('unreviewed source')
    review = {
        'submission': 'No checked descriptor-count product or bootstrap capacity check',
        'completion': 'Idle poll and IRQ drain lack matching final events and queue NID verification',
        'dma': 'BO lifetime mappings lack per-job DART isolation and fault containment',
    }
    blocks.extend(review.values())
    return dict(loaded_build_id=loaded, release=release, iommu_type=group_type,
                installed=installed, profiling=profile, source_review=review,
                blockers=blocks, qualified=False, hardware_submissions=0)


def inspect():
    repo = Path.home()/'ane'
    release = platform.release()
    kernel = Path('/lib/modules')/release/'build'
    note = NODE/'driver/module/notes/.note.gnu.build-id'
    installed = module(Path(run('modinfo', '-n', 'ane').decode().strip()))
    profile = module(repo/'kmod/ane.ko')
    base = rebuild(repo, BASE, installed, kernel)
    candidate = rebuild(repo, PROFILE, profile, kernel)
    with open('/dev/accel/accel0', 'r+b', buffering=0) as fd:
        loaded = build_id(note.read_bytes())
        abi_error = None
        try:
            anec_compat.driver_identity(fd.fileno())
        except RuntimeError as exc:
            abi_error = str(exc)
        domain = (NODE/'iommu_group/type').read_text().strip()
        return assess(loaded, release, base, candidate, abi_error, domain)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        report = inspect()
    except (OSError, ValueError, subprocess.CalledProcessError, IndexError) as exc:
        report = dict(qualified=False, blockers=[f'incomplete assessment: {exc}'])
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report['qualified'] else 1)
