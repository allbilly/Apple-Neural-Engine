"""Compile one H13 graph twice and diff the HWX section tables.

The Apple compiler only exists on macOS, so this runs from the h13-compiler
workflow. The first compile is unchanged; the second passes "debug" to the
bridge, which adds CompileANEProgramForDebugging and DebugMask to the
ANECCompile options. The comparison walks LC_SEGMENT_64 section records because
__DEBUG,__debug_info (the section initStatsBufferSection sizes the ANE stats
buffer from) is only visible there. No HWX image is loaded into a device.

Exit status is nonzero only when the debug compile itself fails; everything
else, including a missing __DEBUG,__debug_info section, is reported as a
finding in stats_probe.json.
"""
import argparse
from hashlib import sha256
import json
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


def compile_once(bridge, root, out, debug, parse=None):
    command = [str(bridge), str(root), str(out), 'h13'] + (['debug'] if debug else [])
    result = dict(mode='debug' if debug else 'default', command=command)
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
    try:
        table = sections(raw)
        result['debug_info'] = any((s['segment'], s['name']) == DEBUG_SECTION for s in table)
        result['sections'] = table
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


def compare(default, debug):
    tables = {mode: {(s['segment'], s['name']): s
                     for s in result.get('sections', [])}
              for mode, result in (('default', default), ('debug', debug))}
    names = list(tables['default'])
    names.extend(name for name in tables['debug'] if name not in tables['default'])
    rows = []
    for name in names:
        before, after = tables['default'].get(name), tables['debug'].get(name)
        rows.append(dict(segment=name[0], name=name[1],
                         default_size=before['size'] if before else None,
                         debug_size=after['size'] if after else None,
                         size_delta=(after['size'] if after else 0) -
                                    (before['size'] if before else 0)))
    finding = dict(debug_info=dict(default=default.get('debug_info'),
                                   debug=debug.get('debug_info')),
                   sections=rows,
                   added_sections=[f'{s},{n}' for s, n in tables['debug']
                                   if (s, n) not in tables['default']],
                   removed_sections=[f'{s},{n}' for s, n in tables['default']
                                     if (s, n) not in tables['debug']])
    if 'hwx_bytes' in default and 'hwx_bytes' in debug:
        finding['hwx_size_delta'] = debug['hwx_bytes'] - default['hwx_bytes']
    if DEBUG_SECTION in tables['debug']:
        finding['debug_info_bytes'] = tables['debug'][DEBUG_SECTION]['size']
    return finding


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('bridge', type=Path)
    parser.add_argument('reports', type=Path)
    parser.add_argument('--case', default=DEFAULT_CASE)
    args = parser.parse_args()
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
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / 'model.mil').write_text(mil)
        (root / 'weights.bin').write_bytes(weights)
        bridge = args.bridge.resolve()
        default = compile_once(bridge, root, root / 'default', False, parse)
        debug = compile_once(bridge, root, root / 'debug', True, parse)
    report = dict(schema='freeane-h13-stats-probe-v1', case=args.case,
                  requested_target='h13', hardware_execution=False,
                  mil_sha256=sha256(mil.encode()).hexdigest(),
                  weights_bytes=len(weights), default=default, debug=debug,
                  comparison=compare(default, debug))
    args.reports.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2)
    (args.reports / 'stats_probe.json').write_text(text + '\n')
    print(text)
    if debug.get('exit_code') != 0 or 'hwx_bytes' not in debug:
        print('debug compile failed', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
