"""Dump stats-related option strings from the loaded ANECompiler image.

System framework binaries live in the dyld shared cache, so there is no file
to run strings on.  Loading the framework and scanning only its mapped
__cstring/__const sections avoids reading unmapped parts of __TEXT.  Runs on
macOS only.
"""
import ctypes
import re
import struct


FRAMEWORK = '/System/Library/PrivateFrameworks/ANECompiler.framework/ANECompiler'
NEEDLES = (b'enable-summary-performance-stats', b'Summary', b'StatsMask',
           b'PerfStats', b'PerfCtr')
SCAN_SECTIONS = (b'__cstring', b'__const')
MAX_SECTION = 64 * 2**20


class DlInfo(ctypes.Structure):
    _fields_ = [('dli_fname', ctypes.c_char_p), ('dli_fbase', ctypes.c_void_p),
                ('dli_sname', ctypes.c_char_p), ('dli_saddr', ctypes.c_void_p)]


def macho_sections(base):
    """Yield (segment, section, address, size) from the in-memory Mach-O header."""
    magic, _, _, _, ncmds, sizeofcmds, _, _ = struct.unpack(
        '<IiiIIIII', ctypes.string_at(base, 32))
    if magic != 0xFEEDFACF:
        raise SystemExit(f'unexpected Mach-O magic {magic:#x}')
    commands = ctypes.string_at(base + 32, sizeofcmds)
    offset = 0
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from('<II', commands, offset)
        if cmd == 0x19:  # LC_SEGMENT_64
            segment = commands[offset + 8:offset + 24].rstrip(b'\0')
            nsects = struct.unpack_from('<I', commands, offset + 64)[0]
            for index in range(nsects):
                at = offset + 72 + 80 * index
                section = commands[at:at + 16].rstrip(b'\0')
                address, size = struct.unpack_from('<QQ', commands, at + 32)
                yield segment, section, address, size
        offset += cmdsize


def printable_runs(chunk, minimum=4):
    return [run.decode('ascii') for run in
            re.findall(rb'[\x20-\x7e]{%d,}' % minimum, chunk)]


def main():
    print('loading ANECompiler', flush=True)
    library = ctypes.CDLL(FRAMEWORK)
    dladdr = ctypes.CDLL(None).dladdr
    dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(DlInfo)]
    dladdr.restype = ctypes.c_int
    info = DlInfo()
    if not dladdr(ctypes.cast(library.ANECCompile, ctypes.c_void_p),
                  ctypes.byref(info)):
        raise SystemExit('dladdr failed')
    base = info.dli_fbase
    print(f'image {info.dli_fname.decode()}', flush=True)
    sections = [(name, address, size) for segment, name, address, size
                in macho_sections(base)
                if segment == b'__TEXT' and name in SCAN_SECTIONS and size]
    if not sections:
        raise SystemExit('no mapped __cstring/__const sections')
    found = set()
    for name, address, size in sections:
        size = min(size, MAX_SECTION)
        print(f'scanning {name.decode()} {size:#x} bytes', flush=True)
        blob = ctypes.string_at(base + address, size)
        for needle in NEEDLES:
            start = 0
            while True:
                index = blob.find(needle, start)
                if index < 0:
                    break
                for run in printable_runs(blob[max(0, index - 256):index + 256]):
                    if needle.decode('ascii', 'replace').lower() in run.lower():
                        found.add(run)
                start = index + 1
    for run in sorted(found):
        print(run)


if __name__ == '__main__':
    main()
