from io import BytesIO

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


def test_cache_files_collects_every_root(monkeypatch):
    listing = {
        probe.CACHE_GLOBS[0]: ['/a/dyld_shared_cache_arm64e'],
        probe.CACHE_GLOBS[2]: ['/b/dyld_shared_cache_arm64e.01',
                               '/b/dyld_shared_cache_arm64e'],
    }
    monkeypatch.setattr(probe.glob, 'glob', lambda pattern: listing.get(pattern, []))
    assert probe.cache_files() == [
        '/a/dyld_shared_cache_arm64e',
        '/b/dyld_shared_cache_arm64e',
        '/b/dyld_shared_cache_arm64e.01']


def test_scan_stream_no_match():
    assert probe.scan_stream(BytesIO(b'nothing here' * 10)) == []
