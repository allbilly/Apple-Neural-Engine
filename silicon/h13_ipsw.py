"""Fetch the T8103 kernelcache and archive its ANE segments locally.

Run with python -m silicon.h13_ipsw OUT (requires remotezip and lzfse).
The result is a segment archive, not a loadable standalone kernel extension.
"""
import argparse
from hashlib import sha384, sha256
import json
from pathlib import Path
import plistlib
import re
import struct

from silicon.kernelcache_ane import fileset_entries, header

URL = ('https://updates.cdn-apple.com/2026SummerFCS/fullrestores/140-75212/'
       'A2A24B94-1FC1-45A3-93F7-C51B02AF1F4D/UniversalMac_26.6.2_25G83_Restore.ipsw')
DIGEST = ('32ccf1d2981d1f8e7530f2570b72b61de3ba4f64514eca88e'
          'fb33703e5d0e285e438814d035fa9578e95b63bfbd1d7ff')
KEXT = 'com.apple.driver.AppleH11ANEInterface'


def fetch():
    from remotezip import RemoteZip
    import lzfse
    with RemoteZip(URL, initial_buffer_size=1048576) as z:
        manifest = plistlib.loads(z.read('BuildManifest.plist'))
        identity = next(i for i in manifest['BuildIdentities']
                        if int(i['ApChipID'], 16) == 0x8103 and 'KernelCache' in i['Manifest'])
        entry = identity['Manifest']['KernelCache']
        name = entry['Info']['Path']
        if entry['Digest'].hex() != DIGEST or name != 'kernelcache.release.mac13g':
            raise ValueError('unexpected T8103 kernelcache manifest')
        data = z.read(name)
    if sha384(data).hexdigest() != DIGEST:
        raise ValueError('kernelcache digest mismatch')
    return lzfse.decompress(data[data.index(b'bvx2'):])


def archive(data, out):
    """Read collection-relative LC_SEGMENT_64 and LC_SYMTAB file offsets."""
    start = dict(fileset_entries(data))[KEXT]
    _, count = header(data[start:start + 32])
    pos = start + 32
    segments = {}
    symtab = None
    for _ in range(count):
        cmd, size = struct.unpack_from('<II', data, pos)
        if size < 8 or pos + size > len(data):
            raise ValueError('invalid load command')
        if cmd == 25:
            name, vm, _, offset, length = struct.unpack_from('<16s4Q', data, pos + 8)
            name = name.rstrip(b'\0').decode()
            if not re.fullmatch(r'__[A-Z_]+', name) or offset + length > len(data):
                raise ValueError('invalid segment')
            body = data[offset:offset + length]
            (out / name).write_bytes(body)
            segments[name] = dict(vm=hex(vm), offset=offset, size=length,
                                  sha256=sha256(body).hexdigest())
        elif cmd == 2:
            symtab = struct.unpack_from('<4I', data, pos + 8)
        pos += size
    if not symtab:
        raise ValueError('missing symbols')
    addr, count, strings, size = symtab
    symbols = {}
    for i in range(count):
        index, _, _, _, value = struct.unpack_from('<IBBHQ', data, addr + i * 16)
        end = data.find(b'\0', strings + index, strings + size)
        if end < 0:
            raise ValueError('invalid string index')
        name = data[strings + index:end].decode('ascii', 'replace')
        if re.search('H13_PerfCtr|H13_TLimitConfig|PerformanceCounters|initializeANEProperties|'
                     'initStatsBufferSection|FromDebugInfo|statsMask', name, re.I):
            symbols[name] = hex(value)
    base = segments['__DATA']
    first = int(symbols['__ZL14ANEH13_PerfCtr'], 16)
    last = int(symbols['__ZL19ANEH13_TLimitConfig'], 16)
    offset = base['offset'] + first - int(base['vm'], 16)
    if last - first != 10 * 56 or not base['offset'] <= offset <= base['offset'] + base['size'] - 560:
        raise ValueError('unexpected H13 table layout')
    names = [data[i:i+32].split(b'\0')[0].decode() for i in range(offset, offset+560, 56)]
    text = (out / '__TEXT').read_bytes()
    code = (out / '__TEXT_EXEC').read_bytes()
    init = int(symbols['__ZN11ANEHWDevice23initializeANEPropertiesEv'], 16)
    pos = init - int(segments['__TEXT_EXEC']['vm'], 16)
    # Pinned 25G83 instructions, offsets relative to initializeANEProperties.
    witness = {0x30: '08b38652', 0x34: '1500088b', 0x68: '36008052', 0x55c: 'b6560639'}
    for delta, opcode in witness.items():
        if code[pos+delta:pos+delta+4].hex() != opcode:
            raise ValueError('unexpected counter initialization instructions')
    return dict(kext=KEXT, kernel_sha256=sha256(data).hexdigest(), segments=segments,
                symbols=symbols, counters=names,
                initializer_bytes={hex(init+d): op for d, op in witness.items()},
                strings={s: text.find(s.encode()) for s in ('__debug_info', 'statsMask')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    report = dict(url=URL, member_sha384=DIGEST, **archive(fetch(), args.out))
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['counters']))
