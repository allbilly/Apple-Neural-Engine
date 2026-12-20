"""Dump stats-related option strings from the dyld shared cache.

ANECompiler lives in the shared cache, so there is no file to run strings on
and no need to read process memory.  Scanning the cache files is safe: it only
reads mapped file contents and works for every framework image.
"""
import glob
import mmap
import os
import re
import stat


CACHE_GLOBS = ('/System/Library/dyld/dyld_shared_cache*',
               '/System/Cryptexes/OS/System/Library/dyld/dyld_shared_cache*',
               '/System/Volumes/Preboot/Cryptexes/OS/System/Library/dyld/dyld_shared_cache*',
               '/System/Library/Caches/com.apple.dyld/dyld_shared_cache*')
NEEDLES = (b'enable-summary-performance-stats', b'SummaryPerformance',
           b'PerfStatsMask', b'StatsMask', b'PerfCtr')
CHUNK = 16 * 2**20
OVERLAP = 512
CONTEXT = 160
MAX_RESULTS = 200
MAX_PER_NEEDLE = max(1, MAX_RESULTS // len(NEEDLES))


def scan_stream(stream, needles=NEEDLES, chunk_size=CHUNK,
                overlap=OVERLAP, context=CONTEXT, seen=None):
    """Return printable runs around each needle, reading the stream in chunks.

    ``seen`` may be a set shared between calls so the same text is reported
    only once across several streams.  ``overlap`` must be able to span the
    longest needle and ``context`` must be able to contain it.
    """
    longest = max(map(len, needles), default=0)
    if overlap < longest - 1:
        raise ValueError(f'overlap {overlap} cannot span a {longest}-byte '
                         f'needle; need at least {longest - 1}')
    if context < longest:
        raise ValueError(f'context {context} is shorter than the '
                         f'{longest}-byte needle')
    found = []
    seen = set() if seen is None else seen
    tail = b''
    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        data = tail + chunk
        for needle in needles:
            label = needle.decode('ascii', 'replace').lower()
            start = 0
            while True:
                index = data.find(needle, start)
                if index < 0:
                    break
                window = data[max(0, index - context):index + context]
                for run in re.findall(rb'[\x20-\x7e]{4,}', window):
                    text = run.decode('ascii')
                    if text in seen or label not in text.lower():
                        continue
                    seen.add(text)
                    found.append(text)
                start = index + 1
        tail = data[-overlap:] if overlap else b''
    return found


def cache_files():
    """Return each regular cache file once, even when roots alias each other."""
    paths = []
    for pattern in CACHE_GLOBS:
        paths.extend(sorted(glob.glob(pattern)))
    files, seen = [], set()
    for path in paths:
        try:
            info = os.stat(path)
        except OSError:
            continue
        if not stat.S_ISREG(info.st_mode):
            continue
        identity = (info.st_dev, info.st_ino)
        if identity in seen:
            continue
        seen.add(identity)
        files.append(path)
    return files


def _cache_roots():
    return sorted({pattern.rsplit('/', 1)[0] for pattern in CACHE_GLOBS})


def _report_cache_roots():
    for root in _cache_roots():
        if not os.path.isdir(root):
            listing = 'missing'
        else:
            try:
                listing = repr(sorted(os.listdir(root))[:12])
            except OSError as exc:
                listing = f'unreadable ({exc})'
        print(f'root {root}: {listing}', flush=True)


def _classify(text, needles=NEEDLES):
    """Return the first (highest-priority) needle contained in ``text``."""
    lowered = text.lower()
    for needle in needles:
        if needle.decode('ascii', 'replace').lower() in lowered:
            return needle
    return None


def option_context(stream):
    """Keep neighboring strings even when separated by NUL bytes."""
    if not os.fstat(stream.fileno()).st_size:
        return
    with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for key in (b'EnableSummaryPerformanceStats', b'enable-summary-performance-stats'):
            at = data.find(key)
            while at >= 0:
                window = data[max(0, at - 1024):at + 1024]
                yield at, re.findall(rb'[\x20-\x7e]{4,}', window)
                at = data.find(key, at + len(key))


def main():
    paths = cache_files()
    if not paths:
        _report_cache_roots()
        raise SystemExit('no dyld shared cache found')
    seen = set()
    results = {needle: [] for needle in NEEDLES}
    suppressed = {needle: 0 for needle in NEEDLES}
    failed = 0
    for path in paths:
        print(f'scanning {path}', flush=True)
        try:
            with open(path, 'rb') as stream:
                for offset, strings in option_context(stream):
                    print(f'cache context {path}+{offset:#x}:', strings)
                texts = scan_stream(stream, seen=seen)
        except OSError as exc:
            failed += 1
            print(f'  skipped {path}: {exc}', flush=True)
            continue
        for text in texts:
            needle = _classify(text)
            if needle is None:
                continue
            if len(results[needle]) < MAX_PER_NEEDLE:
                results[needle].append(text)
            else:
                suppressed[needle] += 1
    shown = 0
    for needle in NEEDLES:
        for text in results[needle]:
            print(text)
            shown += 1
        if suppressed[needle]:
            label = needle.decode('ascii', 'replace')
            print(f'suppressed {suppressed[needle]} more {label} matches')
    print(f'summary: {len(paths) - failed} scanned, {failed} failed, '
          f'{shown} matches shown, {sum(suppressed.values())} suppressed',
          flush=True)
    if failed == len(paths):
        raise SystemExit('every dyld shared cache file failed')
    if shown == 0:
        print('no matching strings found', flush=True)


if __name__ == '__main__':
    main()
