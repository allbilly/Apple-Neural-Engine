import json
from hashlib import sha256
import struct

import pytest

from silicon import h13_stats_probe as probe


def hwx(section_list, magic=probe.MAGIC, segment=b'__DEBUG'):
    """Build a minimal HWX image with one LC_SEGMENT_64 and its sections."""
    records = b''
    for name, size, offset in section_list:
        records += struct.pack('<16s16s2Q8I', name.encode(), segment,
                               0, size, offset, *([0] * 7))
    command = struct.pack('<2I16s4Q4I', probe.LC_SEGMENT_64, 72 + len(records),
                          segment, 0, 0, 0, 0, 0, 0, len(section_list), 0)
    header = struct.pack('<8I', magic, 0, 0, 0, 1,
                         len(command) + len(records), 0, 0)
    return header + command + records


def hwx_with_payload(payload=b'abcd', name='__debug_info'):
    image = bytearray(hwx([(name, len(payload), 0x100)]))
    image.extend(b'\0' * (0x100 - len(image)))
    image.extend(payload)
    return bytes(image)


def fake_bridge(tmp_path, image=None, exit_code=0):
    script = tmp_path / 'bridge'
    lines = ['#!/usr/bin/env python3', 'import pathlib, sys']
    if image is not None:
        lines += ['out = pathlib.Path(sys.argv[2])',
                  'out.mkdir(parents=True, exist_ok=True)',
                  f'(out / "model.hwx").write_bytes({image!r})']
    lines.append(f'sys.exit({exit_code})')
    script.write_text('\n'.join(lines) + '\n')
    script.chmod(0o755)
    return script


def test_sections_roundtrip():
    table = probe.sections(hwx([('__debug_info', 2232, 16384)]))
    assert table == [dict(segment='__DEBUG', name='__debug_info',
                          size=2232, offset=16384)]


def test_cache_probe(tmp_path):
    bridge = fake_bridge(tmp_path, hwx_with_payload())
    base = probe.compile_once(bridge, tmp_path, tmp_path / 'debug', 'debug')
    trials = probe.cache_probe(bridge, tmp_path, 'mil', base, tmp_path)
    assert trials.pop('status') == 'salted trials complete'
    assert trials['repeat']['mil_sha256'] == sha256(b'mil').hexdigest()
    assert len({r['mil_sha256'] for r in trials.values()}) == 3
    assert all(r['command'] == base['command'] and r['matches_baseline']
               for r in trials.values())
    base['debug_info_sha256'] = 'different'
    trials = probe.cache_probe(bridge, tmp_path, 'mil', base, None)
    assert trials['status'] == 'repeat differs' and 'salted-1' not in trials


def test_drift(tmp_path):
    from silicon.h13_drift import compare
    left, right = tmp_path / '15', tmp_path / '26'

    def save(directory, flag, mil='same'):
        directory.mkdir(exist_ok=True)
        text = f'{directory}/model.mil --flag={flag}'.encode()
        text += bytes(-len(text) % 8)
        raw = struct.pack('<II', 0x803, len(text) + 8) + text
        (directory / 'debug.hwx').write_bytes(hwx_with_payload(raw))
        run = dict(command=['bridge', str(directory)], debug_info=True,
                   debug_info_sha256=sha256(raw).hexdigest())
        report = dict(case='sum', requested_target='h13', mil_sha256=mil,
                      weights_bytes=0, modes=['debug'], runs={'debug': run})
        (directory / 'stats_probe.json').write_text(json.dumps(report))

    save(left, 1)
    save(right, 1)
    assert compare(left, right)['modes']['debug']['normalized_equal']
    save(right, 2)
    row = compare(left, right)['modes']['debug']
    assert not row['normalized_equal']
    assert row['added'] == ['--flag=2'] and row['removed'] == ['--flag=1']
    assert row['macos15']['records'][0]['strings'][0].endswith('--flag=1')
    save(right, 2, 'different')
    with pytest.raises(ValueError, match='mil_sha256'):
        compare(left, right)


def test_debug_records():
    from silicon.h13_drift import records
    data = struct.pack('<IIIIQ', 8, 8, 0x814, 16, 42)
    assert records(data) == [dict(offset=0, tag='0x8', size=8),
                             dict(offset=8, tag='0x814', size=16, u64=42)]
    for bad in [data[:-1], data[:7], struct.pack('<II', 1, 0),
                struct.pack('<II', 1, 9) + b'x']:
        with pytest.raises(ValueError):
            records(bad)


def test_option_neighbors(tmp_path):
    from silicon.probe_ane_compiler import option_context
    path = tmp_path / 'cache'
    path.write_bytes(b'Before\0EnableSummaryPerformanceStats\0After')
    with path.open('rb') as stream:
        assert list(option_context(stream)) == [
            (7, [b'Before', b'EnableSummaryPerformanceStats', b'After'])]


def test_sections_rejects_bad_magic():
    with pytest.raises(ValueError, match='invalid HWX magic'):
        probe.sections(hwx([], magic=0xDEADBEEF))


def test_sections_rejects_truncated_header():
    with pytest.raises(ValueError, match='truncated'):
        probe.sections(b'\xce\xfa\xef\xbe')


def test_sections_rejects_bad_command_size():
    header = struct.pack('<8I', probe.MAGIC, 0, 0, 0, 1, 8, 0, 0)
    with pytest.raises(ValueError, match='invalid size'):
        probe.sections(header + struct.pack('<2I', probe.LC_SEGMENT_64, 4))


def test_sections_rejects_truncated_section_table():
    command = struct.pack('<2I16s4Q4I', probe.LC_SEGMENT_64, 72, b'__DEBUG',
                          0, 0, 0, 0, 0, 0, 1, 0)
    header = struct.pack('<8I', probe.MAGIC, 0, 0, 0, 1, len(command), 0, 0)
    with pytest.raises(ValueError, match='section table truncated'):
        probe.sections(header + command)


def test_sections_rejects_size_disagreement():
    command = struct.pack('<2I', 0x1234, 8)
    header = struct.pack('<8I', probe.MAGIC, 0, 0, 0, 1,
                         len(command) + 8, 0, 0)
    with pytest.raises(ValueError, match='disagree'):
        probe.sections(header + command + b'\0' * 8)

def test_section_image_extracts_payload():
    data = hwx_with_payload(b'abcd')
    assert probe.section_image(data, *probe.DEBUG_SECTION) == b'abcd'


def test_section_image_missing_returns_none():
    assert probe.section_image(hwx([('__text', 4, 0)]), *probe.DEBUG_SECTION) is None


def test_section_image_rejects_out_of_range():
    with pytest.raises(ValueError, match='past the end'):
        probe.section_image(hwx([('__debug_info', 64, 0x100)]), *probe.DEBUG_SECTION)


def test_compare_reports_added_debug_section():
    default = dict(debug_info=False, hwx_bytes=100,
                   sections=[dict(segment='__TEXT', name='__text', size=8, offset=0)])
    debug = dict(debug_info=True, hwx_bytes=120,
                 sections=[dict(segment='__TEXT', name='__text', size=8, offset=0),
                           dict(segment='__DEBUG', name='__debug_info', size=12, offset=8)])
    finding = probe.compare(default, debug)
    assert finding['debug_info'] == dict(default=False, mode=True)
    assert finding['added_sections'] == ['__DEBUG,__debug_info']
    assert finding['removed_sections'] == []
    assert finding['hwx_size_delta'] == 20
    assert finding['debug_info_bytes'] == 12


def test_compile_once_runs_mode_and_keeps_image(tmp_path):
    bridge = fake_bridge(tmp_path, hwx_with_payload())
    kept = tmp_path / 'reports' / 'debug.hwx'
    result = probe.compile_once(bridge, tmp_path / 'root', tmp_path / 'out',
                                'debug', keep=kept)
    assert result['command'][-1] == 'debug'
    assert result['exit_code'] == 0
    assert result['debug_info'] is True
    assert result['debug_info_bytes'] == 4
    assert result['debug_info_sha256'] == sha256(b'abcd').hexdigest()
    assert kept.read_bytes() == hwx_with_payload()


def test_compile_once_records_bridge_failure(tmp_path):
    bridge = fake_bridge(tmp_path, exit_code=2)
    result = probe.compile_once(bridge, tmp_path / 'root', tmp_path / 'out',
                                'summary')
    assert result['exit_code'] == 2
    assert result['error'] == 'bridge exited 2'


def test_compile_once_records_missing_image(tmp_path):
    bridge = fake_bridge(tmp_path)
    result = probe.compile_once(bridge, tmp_path / 'root', tmp_path / 'out',
                                'default')
    assert 'wrote no model.hwx' in result['error']


def test_main_writes_matrix_report(tmp_path, monkeypatch):
    reference = tmp_path / 'reference'
    source = reference / 'research' / 'oracles' / 'h13' / f'{probe.DEFAULT_CASE}.json'
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps({'mil': '// mil'}))
    monkeypatch.setattr(probe, 'weights_for', lambda mil, apple=True: b'')
    image = hwx_with_payload()
    bridge = tmp_path / 'bridge'
    bridge.write_text(
        '#!/usr/bin/env python3\n'
        'import pathlib, sys\n'
        'out = pathlib.Path(sys.argv[2])\n'
        'out.mkdir(parents=True, exist_ok=True)\n'
        f'(out / "model.hwx").write_bytes({image!r} + ",".join(sys.argv[4:]).encode())\n')
    bridge.chmod(0o755)
    reports = tmp_path / 'reports'
    assert probe.main([str(reference), str(bridge), str(reports),
                       '--modes', 'default,summary', '--keep-hwx']) == 0
    report = json.loads((reports / 'stats_probe.json').read_text())
    assert report['schema'] == 'freeane-h13-stats-probe-v2'
    assert list(report['runs']) == ['default', 'summary']
    assert report['runs']['default']['command'][-1] == 'h13'
    assert report['runs']['summary']['command'][-1] == 'summary'
    assert report['runs']['summary']['debug_info'] is True
    assert report['comparisons']['summary']['hwx_size_delta'] == 7
    assert (reports / 'default.hwx').is_file()
    assert (reports / 'summary.hwx').is_file()


def test_main_requires_the_control_mode(tmp_path):
    with pytest.raises(SystemExit) as exc:
        probe.main([str(tmp_path), str(tmp_path), str(tmp_path),
                    '--modes', 'summary'])
    assert exc.value.code == 2


def test_main_rejects_unknown_mode(tmp_path):
    with pytest.raises(SystemExit) as exc:
        probe.main([str(tmp_path), str(tmp_path), str(tmp_path),
                    '--modes', 'default,nope'])
    assert exc.value.code == 2
