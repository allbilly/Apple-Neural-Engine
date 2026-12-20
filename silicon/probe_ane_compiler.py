"""Dump stats-related option strings from the loaded ANECompiler image.

System framework binaries live in the dyld shared cache, so there is no file
to run strings on.  Loading the framework and scanning its mapped __TEXT gives
the same strings with a definite image association.  Runs on macOS only.
"""
import ctypes
import re
import struct


FRAMEWORK = '/System/Library/PrivateFrameworks/ANECompiler.framework/ANECompiler'
NEEDLES = (b'enable-summary-performance-stats', b'Summary', b'StatsMask',
           b'PerfStats', 'PerfCtr'.encode())


class DlInfo(ctypes.Structure):
    _fields_ = [('dli_fname', ctypes.c_char_p), ('dli_fbase', ctypes.c_void_p),
                ('dli_sname', ctypes.c_char_p), ('dli_saddr', ctypes.c_void_p)]


def text_segment(base):
    """Return (address, size) of the mapped __TEXT segment."""
    magic, _, _, _, ncmds, sizeofcmds, _, _ = struct.unpack(
        '<IiiIIIII', ctypes.string_at(base, 32))
    if magic != 0xFEEDFACF:
        raise SystemExit(f'unexpected Mach-O magic {magic:#x}')
    commands = ctypes.string_at(base + 32, sizeofcmds)
    offset = 0
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from('<II', commands, offset)
        if cmd == 0x19:  # LC_SEGMENT_64
            name = commands[offset + 8:offset + 24].rstrip(b'\0')
            vmaddr, vmsize = struct.unpack_from('<QQ', commands, offset + 24)
            if name == b'__TEXT':
                return base + vmaddr, vmsize
        offset += cmdsize
    raise SystemExit('no __TEXT segment')


def printable_runs(chunk, minimum=4):
    return [run.decode('ascii') for run in
            re.findall(rb'[\x20-\x7e]{%d,}' % minimum, chunk)]


def main():
    library = ctypes.CDLL(FRAMEWORK)
    dladdr = ctypes.CDLL(None).dladdr
    dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(DlInfo)]
    dladdr.restype = ctypes.c_int
    info = DlInfo()
    if not dladdr(ctypes.cast(library.ANECCompile, ctypes.c_void_p),
                  ctypes.byref(info)):
        raise SystemExit('dladdr failed')
    address, size = text_segment(info.dli_fbase)
    print(f"image {info.dli_fname.decode()} __TEXT {size:#x}")
    blob = ctypes.string_at(address, size)
    found = set()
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
