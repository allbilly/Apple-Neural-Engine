"""Dump stats-related option strings from the dyld shared cache.

ANECompiler lives in the shared cache, so there is no file to run strings on
and no need to read process memory.  Scanning the cache files is safe: it only
reads mapped file contents and works for every framework image.
"""
import glob
import os
import re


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


def scan_stream(stream, needles=NEEDLES, chunk_size=CHUNK,
                overlap=OVERLAP, context=CONTEXT):
    """Return printable runs around each needle, reading the stream in chunks."""
    found, seen = [], set()
    tail = b''
    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        data = tail + chunk
        for needle in needles:
            start = 0
            while True:
                index = data.find(needle, start)
                if index < 0:
                    break
                window = data[max(0, index - context):index + context]
                for run in re.findall(rb'[\x20-\x7e]{4,}', window):
                    text = run.decode('ascii')
                    if (needle.decode('ascii', 'replace').lower() in text.lower()
                            and text not in seen):
                        seen.add(text)
                        found.append(text)
                start = index + 1
        tail = data[-overlap:]
    return found


def cache_files():
    paths = []
    for pattern in CACHE_GLOBS:
        paths.extend(sorted(glob.glob(pattern)))
    return paths


def main():
    paths = cache_files()
    if not paths:
        for root in sorted({pattern.rsplit('/', 1)[0] for pattern in CACHE_GLOBS}):
            listing = (repr(sorted(os.listdir(root))[:12])
                       if os.path.isdir(root) else 'missing')
            print(f'root {root}: {listing}', flush=True)
        raise SystemExit('no dyld shared cache found')
    found = []
    for path in paths:
        print(f'scanning {path}', flush=True)
        try:
            with open(path, 'rb') as stream:
                found.extend(scan_stream(stream))
        except PermissionError:
            print(f'  skipped {path}: permission denied', flush=True)
    for text in found[:MAX_RESULTS]:
        print(text)


if __name__ == '__main__':
    main()
