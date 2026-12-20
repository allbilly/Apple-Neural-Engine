"""Hardware capture runner for all 318 audited Apple H13 HWX graphs.

Executes compiled macOS ANECompiler bundles on /dev/accel/accel0 using the
per-job DART-confined 7.1.13+ ane_driver backend. Verifies dual destination
fills (0x55, 0xaa), tail integrity, row-padding integrity (0x00 or fill),
and input/bootstrap immutability on every single tile. Stops immediately on
any error, mismatch, or unexpected overwrite.
"""
import argparse
from collections import Counter, defaultdict
import fcntl
from hashlib import sha256
from itertools import chain
import json
import os
from pathlib import Path
import platform
import time

import numpy as np

from silicon import h13_io, h13_loader, norm_probe, reduction, reduction_batch
from silicon.h13_surfaces import check, pack
from silicon.t2_apple_sum64 import (
    IOCTL_SUBMIT,
    PAGE,
    Submit,
    alloc_bo,
    free_bo,
    read_build_id,
)

FILLS = (0x55, 0xaa)
ARTIFACT_ZIP_SHA256 = 'd2e2624a3205409dc9e0f853038065513dab7585d6e9718ae0fd97ad1a80ceb9'

GROUP_OUTPUTS = {
    'b1': ('silicon/m1_reduce_w64.npz', 'build/capture-b1.json'),
    'b2': ('silicon/m1_reduce_widths.npz', 'build/capture-b2.json'),
    'b3': ('silicon/m1_reduce_batch_b.npz', 'build/capture-b3.json'),
    'c': ('silicon/m1_activations_batch_c.npz', 'build/capture-c.json'),
    'd': ('silicon/m1_norm_batch_d.npz', 'build/capture-d.json'),
}


def round_up(n, align=PAGE):
    return ((n + align - 1) // align) * align


def classify_case(case):
    if case.startswith('reduce_probe_'):
        return 'b1'
    if case.startswith(('sum_w', 'mean_w', 'max_w')):
        return 'b2'
    if case.startswith('B_'):
        return 'b3'
    if case.startswith(('C_', 'erf_', 'softplus_', 'matmul_')):
        return 'c'
    if case.startswith(('D_', 'rsqrt', 'square_')):
        return 'd'
    raise ValueError(f'unclassified case: {case}')


def build_inputs_map():
    groups = defaultdict(list)
    for meta, x in chain(reduction.cases(), reduction_batch.supplemental_cases()):
        case = f"B_sum_ax{meta['axis']+1}_1x" + 'x'.join(map(str, meta['shape']))
        check(sha256(x.tobytes()).hexdigest() == meta['input_sha256'], 'reduction input')
        groups[case].append((meta['name'], x))
    norm = dict(norm_probe.inputs())
    return groups, norm


def prepare_program(h, hwx_path, image):
    data = hwx_path.read_bytes()
    c = h.parse_container(data)
    t = c['thread']
    bars = t['bars']
    text, = [s for s in c['segments'] if s['name'] == '__TEXT']
    const, = [s for s in c['sections'] if (s['segment'], s['name']) == ('__TEXT', '__const')]
    raw_text = data[text['fileoff']:text['fileoff'] + text['filesize']]
    tasks = h.parse_tasks(raw_text, t['td_size'], t['td_count'])
    banks = {i: i for i, addr in enumerate(bars) if addr}
    banks[1] = 2
    coeff = [s for s in c['segments'] if s['name'].startswith('__KERN')]
    check(len(coeff) <= 1, 'multiple coefficient banks')
    kern_bytes = b''
    if coeff:
        kbank = bars.index(coeff[0]['vmaddr'])
        banks[kbank] = 1
        kern_bytes = data[coeff[0]['fileoff']:coeff[0]['fileoff'] + coeff[0]['filesize']]
    program = h.relocate(raw_text, tasks, banks)
    check(len(program) == image['command_bytes'] and
          sha256(program).hexdigest() == image['relocated_sha256'],
          'relocated command mismatch')
    const_raw = data[const['offset']:const['offset'] + const['size']]
    cmd_payload = program + (kern_bytes if kern_bytes else b'\x00')
    cmd_size = round_up(len(cmd_payload), PAGE)
    const_size = round_up(len(const_raw), PAGE)
    td_size = t['td_size']
    td_count = t['td_count']
    boot_raw = bytearray(program[:td_size])
    boot_raw[2] = 0x40
    boot_size = round_up(len(boot_raw), PAGE)
    return dict(
        hwx_sha256=sha256(data).hexdigest(),
        relocated_sha256=image['relocated_sha256'],
        td_count=td_count,
        td_size=td_size,
        tsk_size=len(program),
        cmd_bytes=cmd_payload.ljust(cmd_size, b'\x00'),
        const_bytes=const_raw.ljust(const_size, b'\x00'),
        boot_bytes=bytes(boot_raw).ljust(boot_size, b'\x00'),
        boot_head=bytes(boot_raw),
    )


def unpack_allow_zero_pad(shape, surface, fill):
    width = shape[-1] * 2
    b, c, h, w = shape
    pitch = (width + 63) // 64 * 64
    check(len(surface) == b * c * h * pitch, 'unexpected output surface size')
    out = bytearray()
    modes = set()
    zero_pad = bytes(pitch - width)
    fill_pad = bytes([fill]) * (pitch - width)
    for pos in range(0, len(surface), pitch):
        if pitch > width:
            pad = surface[pos + width:pos + pitch]
            if pad == zero_pad:
                modes.add('zero')
            elif pad == fill_pad:
                modes.add('fill')
            else:
                raise ValueError(
                    f'unexpected padding bytes at {pos + width} for fill=0x{fill:02x}: {pad[:16].hex()}'
                )
        out.extend(surface[pos:pos + width])
    return bytes(out), modes


def run_case(fd, h, root, rel_path, report, groups, norm, *, timings=None):
    case = report['case']
    image, = report['images']
    layout = image['layout']
    surfaces = layout['surfaces']
    stage_map = h13_io.stages(case, layout)
    src = surfaces['x']
    src_bank = src['bank']
    src_shape = src['shape']
    hwx_path = root / Path(rel_path).parent / 'bundles' / Path(rel_path).stem / '0.hwx'
    prog = prepare_program(h, hwx_path, image)

    tile_list = list(h13_io.inputs(case, src_shape, groups, norm))
    check(len(tile_list) > 0, f'no inputs for {case}')

    bos = []
    try:
        cmd_h, cmd_buf = alloc_bo(fd, len(prog['cmd_bytes']))
        bos.append((cmd_h, cmd_buf))
        const_h, const_buf = alloc_bo(fd, len(prog['const_bytes']))
        bos.append((const_h, const_buf))
        boot_h, boot_buf = alloc_bo(fd, len(prog['boot_bytes']))
        bos.append((boot_h, boot_buf))

        cmd_buf[:] = prog['cmd_bytes']
        const_buf[:] = prog['const_bytes']
        boot_buf[:] = prog['boot_bytes']

        bank_bos = {}
        for bank, size in sorted(image['buffers'].items()):
            bo_size = round_up(size, PAGE)
            bh, bbuf = alloc_bo(fd, bo_size)
            bos.append((bh, bbuf))
            bank_bos[bank] = (bh, bbuf, bo_size)

        non_input_banks = [b for b in sorted(bank_bos) if b != src_bank]
        src_h, src_buf, src_bo_size = bank_bos[src_bank]

        # Precompute fill buffers per bank size to avoid repeated allocations.
        fill_cache = {}
        for b in non_input_banks:
            bo_size = bank_bos[b][2]
            for fill in FILLS:
                if (bo_size, fill) not in fill_cache:
                    fill_cache[(bo_size, fill)] = bytes([fill]) * bo_size

        in_tiles = []
        stage_tiles = {stage: [] for stage in stage_map}
        tile_names = []
        pad_modes = set()
        submissions = 0

        for tile_name, x in tile_list:
            if timings is not None:
                start = time.monotonic_ns()
            raw_x = h13_io.raw_words(x).copy()
            packed_x = pack(src_shape, raw_x.tobytes(), FILLS[0]).ljust(src_bo_size, bytes([FILLS[0]]))
            check(len(packed_x) == src_bo_size, 'input BO size mismatch')
            if timings is not None:
                packed = time.monotonic_ns()
            src_buf[:] = packed_x
            if timings is not None:
                timings['pack'].append(packed-start)
                timings['upload'].append(time.monotonic_ns()-packed)

            per_fill = {}
            for fill in FILLS:
                for b in non_input_banks:
                    _, bbuf, bo_size = bank_bos[b]
                    bbuf[:] = fill_cache[(bo_size, fill)]

                req = Submit(
                    tsk_size=prog['tsk_size'],
                    td_count=prog['td_count'],
                    td_size=prog['td_size'],
                    btsp_handle=boot_h,
                )
                req.handles[0] = cmd_h
                req.handles[2] = const_h
                for b, (bh, _, _) in bank_bos.items():
                    req.handles[b] = bh

                if timings is not None:
                    start = time.monotonic_ns()
                fcntl.ioctl(fd, IOCTL_SUBMIT, req)
                if timings is not None:
                    timings['native_ioctl'].append(time.monotonic_ns() - start)
                submissions += 1

                check(bytes(boot_buf[:prog['td_size']]) == prog['boot_head'],
                      f'{case}/{tile_name}: bootstrap mutated')
                check(bytes(src_buf[:]) == packed_x,
                      f'{case}/{tile_name}: input mutated')

                snap = {}
                for stage, sym in stage_map.items():
                    port = surfaces[sym]
                    bank = port['bank']
                    total = port['total_bytes']
                    _, bbuf, bo_size = bank_bos[bank]
                    if timings is not None:
                        start = time.monotonic_ns()
                    raw_bank = bytes(bbuf[:])
                    if timings is not None:
                        timings['readback'].append(time.monotonic_ns()-start)
                    if bo_size > total:
                        tail = raw_bank[total:]
                        check(tail == bytes([fill]) * (bo_size - total),
                              f'{case}/{tile_name}/{stage}: tail overwritten (fill=0x{fill:02x})')
                    logical, modes = unpack_allow_zero_pad(port['shape'], raw_bank[:total], fill)
                    pad_modes |= modes
                    snap[stage] = np.frombuffer(logical, '<u2').reshape(port['shape']).copy()
                per_fill[fill] = snap

            for stage in stage_map:
                check(np.array_equal(per_fill[FILLS[0]][stage], per_fill[FILLS[1]][stage]),
                      f'{case}/{tile_name}/{stage}: dual fill mismatch')
                stage_tiles[stage].append(per_fill[FILLS[0]][stage])
            in_tiles.append(raw_x.reshape(src_shape))
            tile_names.append(tile_name)

        meta = dict(
            case=case,
            rel_path=rel_path,
            hwx_sha256=prog['hwx_sha256'],
            relocated_sha256=prog['relocated_sha256'],
            td_count=prog['td_count'],
            td_size=prog['td_size'],
            tiles=len(tile_list),
            tile_names=tile_names,
            submissions=submissions,
            src_shape=src_shape,
            stages={s: surfaces[sym]['shape'] for s, sym in stage_map.items()},
            pad_modes=sorted(pad_modes),
            output_words=sum(int(np.stack(v).size) for v in stage_tiles.values()),
        )
        arrays = {f'{case}__x': np.stack(in_tiles).astype('<u2')}
        for stage, v in stage_tiles.items():
            arrays[f'{case}__{stage}'] = np.stack(v).astype('<u2')
        return meta, arrays
    finally:
        for bh, bbuf in reversed(bos):
            try:
                free_bo(fd, bh, bbuf)
            except Exception:
                pass


def summarize_group(group, metas, arrays):
    lines = []
    if group in ('b1', 'b2', 'b3'):
        exact_wide = 0
        mismatched = 0
        for m in metas:
            case = m['case']
            x = arrays[f'{case}__x']
            out_stages = [s for s in m['stages'] if s in ('reduce_sum', 'reduce_mean', 'reduce_max', 'sum', 'mean', 'max') or case.startswith(('B_sum_', 'sum_w', 'mean_w', 'max_w', 'reduce_probe_'))]
            if not out_stages:
                continue
            stage = list(m['stages'])[0]
            y = arrays[f'{case}__{stage}']
            if case.startswith('B_sum_ax'):
                ax = int(case.split('_')[2][2:]) - 1
                with np.errstate(all='ignore'):
                    ref = x.view('<f2').astype('d').sum(axis=ax + 2, keepdims=True).astype('<f2').view('<u2')
            else:
                op = 'sum' if 'sum' in case else 'mean' if 'mean' in case else 'max'
                with np.errstate(all='ignore'):
                    ref = getattr(x.view('<f2').astype('d'), op)(axis=-1, keepdims=True).astype('<f2').view('<u2')
            diff = int((y != ref).sum())
            if diff == 0:
                exact_wide += 1
            else:
                mismatched += 1
                if len(lines) < 15:
                    lines.append(f'  DIFF {case}: {diff}/{y.size} vs wide')
        lines.insert(0, f'  wide-exact graphs: {exact_wide}/{exact_wide + mismatched} (mismatched={mismatched})')
        if group == 'b2':
            for case in ('sum_w48', 'sum_w1025', 'mean_w48', 'mean_w1025'):
                if f'{case}__x' in arrays:
                    m = next(mm for mm in metas if mm['case'] == case)
                    stage = list(m['stages'])[0]
                    y = arrays[f'{case}__{stage}']
                    lines.append(f'  {case}: { {n: f"0x{int(y[i].ravel()[0]):04x}" for i, n in enumerate(m["tile_names"])} }')
    elif group == 'c':
        for m in metas:
            case = m['case']
            stage = list(m['stages'])[0]
            y = arrays[f'{case}__{stage}'].ravel()
            lines.append(f'  {case}: words={y.size} unique={len(np.unique(y))} sha={sha256(y.tobytes()).hexdigest()[:12]}')
    elif group == 'd':
        for m in metas:
            case = m['case']
            if case.startswith(('rsqrt', 'D_layernorm_', 'D_inverse_')):
                info = {s: f'{arrays[f"{case}__{s}"].size}w' for s in m['stages']}
                lines.append(f'  {case}: {info}')
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--group', choices=sorted(GROUP_OUTPUTS))
    p.add_argument('--audit-groups', action='store_true')
    p.add_argument('--reader', type=Path, default=Path.home() / 'ane/gpt2/hwx.py')
    p.add_argument('--device', default='/dev/accel/accel0')
    args = p.parse_args()

    h = h13_loader.reader(args.reader)
    inv = h13_loader.batch(args.root, h)
    check(not inv['failed'] and inv['decoded'] == 318, 'expected 318 decoded graphs')
    groups, norm = build_inputs_map()

    partition = defaultdict(list)
    for rel_path, report in sorted(inv['reports'].items()):
        g = classify_case(report['case'])
        partition[g].append((rel_path, report))

    counts = {g: len(partition[g]) for g in sorted(GROUP_OUTPUTS)}
    check(sum(counts.values()) == 318, f'partition mismatch: {counts}')
    if args.audit_groups:
        tile_counts = Counter()
        for g in sorted(GROUP_OUTPUTS):
            for _, report in partition[g]:
                image, = report['images']
                src_shape = image['layout']['surfaces']['x']['shape']
                n = sum(1 for _ in h13_io.inputs(report['case'], src_shape, groups, norm))
                check(n > 0, f'no inputs for {report["case"]}')
                tile_counts[g] += n
        print(json.dumps(dict(graphs=counts, tiles=dict(tile_counts), total_graphs=318,
                              total_tiles=sum(tile_counts.values())), indent=2))
        return

    if not args.group:
        p.error('--group or --audit-groups required')

    selected = partition[args.group]
    npz_path, report_path = [Path(x) for x in GROUP_OUTPUTS[args.group]]
    t0 = time.monotonic()
    metas = []
    all_arrays = {}
    total_subs = 0
    total_words = 0

    fd = os.open(args.device, os.O_RDWR)
    try:
        for idx, (rel_path, report) in enumerate(selected, 1):
            meta, arrays = run_case(fd, h, args.root, rel_path, report, groups, norm)
            metas.append(meta)
            all_arrays.update(arrays)
            total_subs += meta['submissions']
            total_words += meta['output_words']
            if idx % 20 == 0 or idx == len(selected):
                print(f'[{args.group}] {idx}/{len(selected)} graphs done ({total_subs} subs, {total_words} words, {time.monotonic()-t0:.1f}s)', flush=True)
    finally:
        os.close(fd)

    elapsed = time.monotonic() - t0
    header = dict(
        format='h13-capture-v1',
        group=args.group,
        artifact_zip_sha256=ARTIFACT_ZIP_SHA256,
        kernel_release=platform.release(),
        module_build_id=read_build_id(),
        graphs=len(metas),
        submissions=total_subs,
        output_words=total_words,
        elapsed_seconds=round(elapsed, 3),
        pad_modes=sorted({pm for m in metas for pm in m['pad_modes']}),
        cases=metas,
    )
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    all_arrays['metadata'] = np.array(json.dumps(header))
    np.savez_compressed(npz_path, **all_arrays)
    Path(report_path).write_text(json.dumps(header, indent=2) + '\n')

    summary = summarize_group(args.group, metas, all_arrays)
    print(f'SAVED {npz_path} ({npz_path.stat().st_size} bytes) | graphs={len(metas)} subs={total_subs} words={total_words} pad={header["pad_modes"]} time={elapsed:.1f}s')
    if summary:
        print(summary)


if __name__ == '__main__':
    main()
