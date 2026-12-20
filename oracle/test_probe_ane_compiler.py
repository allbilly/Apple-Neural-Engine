import os
import tracemalloc
from io import BytesIO

import pytest

from silicon import probe_ane_compiler as probe


def test_scan_stream_finds_needle_across_a_chunk_boundary():
    needle = b'enable-summary-performance-stats'
    blob = b'A' * 20 + needle + b'=false' + b'B' * 40
    found = probe.scan_stream(BytesIO(blob), chunk_size=24, overlap=64)
    assert any(needle.decode() in text for text in found)


def test_scan_stream_case_insensitive_camel_case():
    blob = b'\x00' * 10 + b'EnableSummaryPerformanceStats' + b'\x00' * 10
    found = probe.scan_stream(BytesIO(blob), chunk_size=8, overlap=32,
                              needles=(b'SummaryPerformance',))
    assert 'EnableSummaryPerformanceStats' in found


def test_cache_files_collects_every_root(tmp_path, monkeypatch):
    first = tmp_path / 'a' / 'dyld_shared_cache_arm64e'
    second = tmp_path / 'b' / 'dyld_shared_cache_arm64e'
    subcache = tmp_path / 'b' / 'dyld_shared_cache_arm64e.01'
    for path in (first, second, subcache):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'')
    listing = {
        probe.CACHE_GLOBS[0]: [str(first)],
        probe.CACHE_GLOBS[2]: [str(subcache), str(second)],
    }
    monkeypatch.setattr(probe.glob, 'glob', lambda pattern: listing.get(pattern, []))
    assert probe.cache_files() == [str(first), str(second), str(subcache)]


def test_scan_stream_no_match():
    assert probe.scan_stream(BytesIO(b'nothing here' * 10)) == []


def test_scan_stream_empty_stream():
    assert probe.scan_stream(BytesIO(b'')) == []


def test_scan_stream_shared_seen_dedups_across_streams():
    blob = b'\x00' * 8 + b'SummaryPerformanceStats' + b'\x00' * 8
    seen = set()
    first = probe.scan_stream(BytesIO(blob), needles=(b'SummaryPerformance',),
                              seen=seen)
    second = probe.scan_stream(BytesIO(blob), needles=(b'SummaryPerformance',),
                               seen=seen)
    assert first == ['SummaryPerformanceStats']
    assert second == []


def test_scan_stream_zero_overlap_keeps_memory_bounded():
    # overlap=0 used to leave tail = data[-0:] = the whole stream, so data grew
    # with every chunk (linear memory and quadratic rescanning).
    stream = BytesIO(b'\x00' * (4 * 2**20))
    tracemalloc.start()
    try:
        assert probe.scan_stream(stream, needles=(b'Z',),
                                 chunk_size=64 * 2**10, overlap=0) == []
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 2**20


def test_scan_stream_rejects_overlap_shorter_than_needle():
    with pytest.raises(ValueError, match='overlap'):
        probe.scan_stream(BytesIO(b'x' * 100), needles=(b'abcdef',),
                          chunk_size=10, overlap=4)


def test_scan_stream_rejects_context_shorter_than_needle():
    with pytest.raises(ValueError, match='context'):
        probe.scan_stream(BytesIO(b'x' * 100), needles=(b'abcdef',),
                          chunk_size=10, overlap=64, context=5)


def test_cache_files_keeps_only_regular_unique_files(tmp_path, monkeypatch):
    cache = tmp_path / 'dyld_shared_cache_arm64e'
    cache.write_bytes(b'x')
    alias = tmp_path / 'dyld_shared_cache_arm64e.01'
    os.link(cache, alias)
    directory = tmp_path / 'dyld_shared_cache_arm64e.dir'
    directory.mkdir()
    missing = tmp_path / 'dyld_shared_cache_arm64e.gone'
    monkeypatch.setattr(
        probe.glob, 'glob',
        lambda pattern: [str(missing), str(directory), str(alias), str(cache)]
        if pattern == probe.CACHE_GLOBS[0] else [])
    assert probe.cache_files() == [str(cache)]


def test_main_skips_unreadable_cache_file(tmp_path, monkeypatch, capsys):
    directory = tmp_path / 'dyld_shared_cache_arm64e'
    directory.mkdir()
    cache = tmp_path / 'dyld_shared_cache_arm64e.01'
    cache.write_bytes(b'\x00SummaryPerformanceStats\x00')
    monkeypatch.setattr(probe, 'cache_files',
                        lambda: [str(directory), str(cache)])
    probe.main()
    out = capsys.readouterr().out
    assert 'skipped' in out
    assert 'SummaryPerformanceStats' in out


def test_main_exits_nonzero_when_every_file_fails(tmp_path, monkeypatch):
    directory = tmp_path / 'dyld_shared_cache_arm64e'
    directory.mkdir()
    monkeypatch.setattr(probe, 'cache_files', lambda: [str(directory)])
    with pytest.raises(SystemExit, match='every dyld shared cache file failed'):
        probe.main()


def test_main_reports_unreadable_root(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        probe, 'CACHE_GLOBS',
        (str(tmp_path / 'dyld' / 'dyld_shared_cache*'),))
    monkeypatch.setattr(probe, 'cache_files', lambda: [])
    monkeypatch.setattr(probe.os.path, 'isdir', lambda root: True)

    def listdir(root):
        raise PermissionError(13, 'Permission denied', root)

    monkeypatch.setattr(probe.os, 'listdir', listdir)
    with pytest.raises(SystemExit, match='no dyld shared cache found'):
        probe.main()
    assert 'unreadable' in capsys.readouterr().out


def test_main_dedups_results_across_cache_files(tmp_path, monkeypatch, capsys):
    text = b'SummaryPerformanceStats'
    first = tmp_path / 'dyld_shared_cache_arm64e'
    second = tmp_path / 'dyld_shared_cache_arm64e.01'
    first.write_bytes(b'\x00' + text + b'\x00')
    second.write_bytes(b'\x00' + text + b'\x00')
    monkeypatch.setattr(probe, 'cache_files', lambda: [str(first), str(second)])
    probe.main()
    out = capsys.readouterr().out
    assert out.count('SummaryPerformanceStats') == 1


def test_main_caps_each_needle_and_reports_suppressed(tmp_path, monkeypatch,
                                                      capsys):
    cache = tmp_path / 'dyld_shared_cache_arm64e'
    cache.write_bytes(b'\x00'.join(b'PerfCtr_%02d' % i for i in range(5)))
    monkeypatch.setattr(probe, 'cache_files', lambda: [str(cache)])
    monkeypatch.setattr(probe, 'MAX_PER_NEEDLE', 2)
    probe.main()
    out = capsys.readouterr().out
    assert out.count('PerfCtr_') == 2
    assert 'suppressed 3 more PerfCtr matches' in out


def test_main_prints_specific_matches_before_generic(tmp_path, monkeypatch,
                                                     capsys):
    cache = tmp_path / 'dyld_shared_cache_arm64e'
    cache.write_bytes(b'PerfCtr_x\x00SummaryPerformanceStats')
    monkeypatch.setattr(probe, 'cache_files', lambda: [str(cache)])
    probe.main()
    out = capsys.readouterr().out
    assert out.index('SummaryPerformanceStats') < out.index('PerfCtr_x')


def test_main_no_matches_is_a_successful_probe(tmp_path, monkeypatch, capsys):
    cache = tmp_path / 'dyld_shared_cache_arm64e'
    cache.write_bytes(b'plain text without a needle')
    monkeypatch.setattr(probe, 'cache_files', lambda: [str(cache)])
    probe.main()
    assert 'no matching strings found' in capsys.readouterr().out
