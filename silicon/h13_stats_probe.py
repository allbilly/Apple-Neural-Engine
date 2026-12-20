"""Compile one H13 graph once per compiler mode and diff the HWX sections.

The Apple compiler only exists on macOS, so this runs from the h13-compiler
workflow. Each mode passes extra flag names to the bridge, which maps them to
ANECCompile flags (debug, debug-mask, summary, dump-status, static-analytics,
analytics-buffer). The comparison walks LC_SEGMENT_64 section records because
__DEBUG,__debug_info (the section initStatsBufferSection sizes the ANE stats
buffer from) is only visible there. With --keep-hwx every compiled image is
copied into the reports directory for offline parsing. No HWX image is loaded
into a device.

Exit status is nonzero only when the default control compile fails; every
other outcome, including a rejected flag or a missing __DEBUG,__debug_info
section, is reported as a finding in stats_probe.json.
"""
import argparse
from hashlib import sha256
import json
import secrets
import shutil
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from silicon.h13_candidates import weights_for

MAGIC = 0xBEEFFACE
LC_SEGMENT_64 = 0x19
DEBUG_SECTION = ('__DEBUG', '__debug_info')
DEFAULT_CASE = 'reduce_probe_sum_ax3_1x1x1x64'
MODES = {
    'default': (),
    'debug': ('debug',),
    'debug-mask': ('debug-mask',),
    'summary': ('summary',),
    'debug-summary': ('debug', 'summary'),
    'dump-status': ('dump-status',),
    'static-analytics': ('static-analytics',),
    'analytics-buffer': ('analytics-buffer',),
}


def cstring(raw):
    return raw.split(b'\0', 1)[0].decode('ascii', 'replace')


def sections(data):
    """Return the [(segment, name, size, offset)] records of an HWX image."""
    if len(data) < 32:
        raise ValueError('HWX header truncated')
    magic, _, _, _, count, command_bytes, _, _ = struct.unpack_from('<8I', data)
    if magic != MAGIC:
        raise ValueError(f'invalid HWX magic 0x{magic:08x}')
    cursor = 32
    end = cursor + command_bytes
    if end > len(data):
        raise ValueError('HWX load commands truncated')
    found = []
    for index in range(count):
        if cursor + 8 > end:
            raise ValueError(f'load command {index} truncated')
        command, size = struct.unpack_from('<2I', data, cursor)
        if size < 8 or cursor + size > end:
            raise ValueError(f'load command {index} has invalid size')
        if command == LC_SEGMENT_64:
            if size < 72:
                raise ValueError('LC_SEGMENT_64 truncated')
            fields = struct.unpack_from('<2I16s4Q4I', data, cursor)
            segment = cstring(fields[2])
            if fields[-2] * 80 > size - 72:
                raise ValueError('LC_SEGMENT_64 section table truncated')
            at = cursor + 72
            for _ in range(fields[-2]):
                entry = struct.unpack_from('<16s16s2Q8I', data, at)
                found.append(dict(segment=segment, name=cstring(entry[0]),
                                  size=entry[3], offset=entry[4]))
                at += 80
        cursor += size
    if cursor != end:
        raise ValueError('HWX load command sizes disagree with the header')
    return found


def section_image(data, segment, name, table=None):
    """Return one section's bytes using its recorded file offset and size."""
    for entry in (sections(data) if table is None else table):
        if (entry['segment'], entry['name']) != (segment, name):
            continue
        end = entry['offset'] + entry['size']
        if end > len(data):
            raise ValueError('section extends past the end of the image')
        return data[entry['offset']:end]
    return None


def compile_once(bridge, root, out, mode, parse=None, keep=None):
    command = [str(bridge), str(root), str(out), 'h13', *MODES[mode]]
    result = dict(mode=mode, command=command)
    try:
        run = subprocess.run(command, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired as exc:
        result['error'] = f'timeout after {exc.timeout}s'
        return result
    result['exit_code'] = run.returncode
    result['log'] = (run.stdout + run.stderr)[-2000:]
    image = out / 'model.hwx'
    if run.returncode:
        result['error'] = f'bridge exited {run.returncode}'
        return result
    if not image.is_file():
        result['error'] = 'bridge reported success but wrote no model.hwx'
        return result
    raw = image.read_bytes()
    result.update(hwx_bytes=len(raw), hwx_sha256=sha256(raw).hexdigest())
    if keep is not None:
        keep.parent.mkdir(parents=True, exist_ok=True)
        keep.write_bytes(raw)
        result['hwx_path'] = str(keep)
    try:
        table = sections(raw)
        result['debug_info'] = any((s['segment'], s['name']) == DEBUG_SECTION
                                   for s in table)
        result['sections'] = table
        payload = section_image(raw, *DEBUG_SECTION, table=table)
        if payload is not None:
            result['debug_info_bytes'] = len(payload)
            result['debug_info_sha256'] = sha256(payload).hexdigest()
    except (ValueError, struct.error) as exc:
        result['error'] = f'section table: {exc}'
    if parse is not None:
        try:
            decoded = parse(raw, 'h13')
            result['decoded'] = dict(program_count=decoded['program_count'],
                                     task_count=len(decoded['task_descriptors']),
                                     task_decode_errors=decoded['task_decode_errors'],
                                     constant_bytes=decoded['constant_section']['size'])
        except (ValueError, KeyError, struct.error) as exc:
            result['decode_error'] = str(exc)
    return result


def compare(default, other):
    tables = {label: {(s['segment'], s['name']): s
                      for s in result.get('sections', [])}
              for label, result in (('default', default), ('mode', other))}
    names = list(tables['default'])
    names.extend(name for name in tables['mode']
                 if name not in tables['default'])
    rows = []
    for name in names:
        before, after = tables['default'].get(name), tables['mode'].get(name)
        rows.append(dict(segment=name[0], name=name[1],
                         default_size=before['size'] if before else None,
                         mode_size=after['size'] if after else None,
                         size_delta=(after['size'] if after else 0) -
                                    (before['size'] if before else 0)))
    finding = dict(debug_info=dict(default=default.get('debug_info'),
                                   mode=other.get('debug_info')),
                   sections=rows,
                   added_sections=[f'{s},{n}' for s, n in tables['mode']
                                   if (s, n) not in tables['default']],
                   removed_sections=[f'{s},{n}' for s, n in tables['default']
                                     if (s, n) not in tables['mode']])
    if 'hwx_bytes' in default and 'hwx_bytes' in other:
        finding['hwx_size_delta'] = other['hwx_bytes'] - default['hwx_bytes']
    if DEBUG_SECTION in tables['mode']:
        finding['debug_info_bytes'] = tables['mode'][DEBUG_SECTION]['size']
    return finding


def cache_probe(bridge, root, mil, baseline, reports):
    """Keep the paths fixed and remove previous compiler output before reuse."""
    key = 'debug_info_sha256'
    if not baseline.get(key):
        return {'status': 'no baseline payload'}
    result = {}
    for label in ('repeat', 'salted-1', 'salted-2'):
        source = mil
        if label != 'repeat':
            # Encode a random nonce in trailing MIL whitespace.
            bits = format(secrets.randbits(64), '064b')
            source += '\n' + bits.translate(str.maketrans('01', ' \t')) + '\n'
        (root / 'model.mil').write_text(source)
        out = root / 'debug'
        if out.exists():
            shutil.rmtree(out)
        run = compile_once(bridge, root, out, 'debug',
                           keep=reports / f'debug-{label}.hwx' if reports else None)
        run['mil_sha256'] = sha256(source.encode()).hexdigest()
        result[label] = run
        if not run.get(key):
            return dict(result, status=f'{label} missing payload')
        run['matches_baseline'] = run[key] == baseline[key]
        if label == 'repeat' and not run['matches_baseline']:
            return dict(result, status='repeat differs')
    return dict(result, status='salted trials complete')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('bridge', type=Path)
    parser.add_argument('reports', type=Path)
    parser.add_argument('--case', default=DEFAULT_CASE)
    parser.add_argument('--check-cache', action='store_true')
    parser.add_argument('--modes', default=','.join(MODES),
                        help='comma-separated subset of ' + ', '.join(MODES))
    parser.add_argument('--keep-hwx', action='store_true',
                        help='copy every compiled HWX into the reports '
                             'directory')
    args = parser.parse_args(argv)
    selected = tuple(args.modes.split(','))
    if (len(set(selected)) != len(selected) or
            any(mode not in MODES for mode in selected)):
        parser.error(f'--modes must be a unique subset of {", ".join(MODES)}')
    if 'default' not in selected:
        parser.error('--modes must include the default control')
    if args.check_cache and 'debug' not in selected:
        parser.error('--check-cache requires debug mode')
    source = args.reference / 'research' / 'oracles' / 'h13' / f'{args.case}.json'
    mil = json.loads(source.read_bytes())['mil']
    weights = weights_for(mil, apple=True)
    parse = None
    sys.path.insert(0, str((args.reference / 'research').resolve()))
    try:
        from mint_oracles import parse_hwx
        parse = parse_hwx
    except ImportError:
        pass
    args.reports.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / 'model.mil').write_text(mil)
        (root / 'weights.bin').write_bytes(weights)
        bridge = args.bridge.resolve()
        runs = {}
        for mode in selected:
            keep = args.reports / f'{mode}.hwx' if args.keep_hwx else None
            runs[mode] = compile_once(bridge, root, root / mode, mode,
                                      parse, keep)
        if args.check_cache:
            cache = cache_probe(bridge, root, mil, runs['debug'],
                                args.reports if args.keep_hwx else None)
    report = dict(schema='freeane-h13-stats-probe-v2', case=args.case,
                  requested_target='h13', hardware_execution=False,
                  mil_sha256=sha256(mil.encode()).hexdigest(),
                  weights_bytes=len(weights), modes=list(selected),
                  runs=runs,
                  comparisons={mode: compare(runs['default'], runs[mode])
                               for mode in selected if mode != 'default'})
    if args.check_cache:
        report['cache_probe'] = cache
    text = json.dumps(report, indent=2)
    (args.reports / 'stats_probe.json').write_text(text + '\n')
    print(text)
    if (runs['default'].get('exit_code') != 0 or
            'hwx_bytes' not in runs['default']):
        print('default compile failed', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
