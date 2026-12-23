"""AXI4-Lite transactions for bulk_replay. Generate or check a Vivado run."""
import argparse
import json
from pathlib import Path
import struct

from silicon.bulk_replay import HEADER, describe, digest, verify

BASES = (0x40000, 0x80000, 0xc0000, 0x100000)
ID = 0x414e4501


def packets(image):
    if not image:
        raise ValueError('empty image')
    while image:
        if len(image) < HEADER.size:
            raise ValueError('short header')
        m, n, k = HEADER.unpack_from(image)
        size = HEADER.size + 2*((m+n)*k + m*n)
        if not (1 <= m <= 32 and 2 <= n <= 32 and not n % 2 and
                4 <= k <= 4096 and not k % 4 and len(image) >= size):
            raise ValueError('invalid or truncated tile')
        yield image[:size]
        image = image[size:]


def writes(packet):
    m, n, k = HEADER.unpack_from(packet)
    yield 4, m | (n << 8) | (k << 16)
    words = struct.iter_unpack('<I', packet[HEADER.size:])
    for bank, rows in enumerate((m, n//2, n//2, m)):
        stride, count = (64, n//2) if bank == 3 else (8192, k//2)
        for row in range(rows):
            for i in range(count):
                yield BASES[bank] + stride*row + 4*i, next(words)[0]
    yield 0, 1


def reads(packet):
    m, n, _ = HEADER.unpack_from(packet)
    yield from range(8, 28, 4)
    yield from range(0x1000, 0x1000 + 2*m*n, 4)


def check(packet, values):
    cycles, passed, failed, first, pair, *output = values
    status = (cycles, passed, failed, first, pair & 0xffff, pair >> 16)
    return verify(packet, status, struct.pack(f'<{len(output)}I', *output))


def script(tiles):
    for packet in tiles:
        for addr, data in writes(packet):
            yield f'W {addr:08x} {data:08x}'
        yield 'P'
        for addr in reads(packet):
            yield f'R {addr:08x}'


def write_bursts(transactions, limit=256):
    """Group contiguous 32-bit writes into (base, words) INCR bursts."""
    run, base, last = [], None, None
    for addr, value in transactions:
        if run and (addr != last + 4 or len(run) == limit):
            yield base, run
            run = []
        if not run:
            base = addr
        run.append(value)
        last = addr
    if run:
        yield base, run


def read_bursts(addresses, limit=256):
    """Group contiguous read addresses into (base, count) INCR bursts."""
    count, base, last = 0, None, None
    for addr in addresses:
        if count and (addr != last + 4 or count == limit):
            yield base, count
            count = 0
        if not count:
            base = addr
        count += 1
        last = addr
    if count:
        yield base, count


def script_burst(tiles):
    for packet in tiles:
        for addr, words in write_bursts(writes(packet)):
            yield f'W {addr:08x} ' + ' '.join(f'{w:08x}' for w in words)
        yield 'P'
        for addr, count in read_bursts(reads(packet)):
            yield f'R {addr:08x} {count}'


def readback(tiles, path):
    responses = iter(path.read_text().splitlines())
    results = []
    for packet in tiles:
        words = []
        for addr in reads(packet):
            fields = next(responses, '').split()
            if len(fields) != 2 or int(fields[0], 16) != addr:
                raise ValueError(f'missing or out-of-order read at {addr:#x}')
            words.append(int(fields[1], 16))
        results.append({**describe(packet), **check(packet, words)})
    if next(responses, None) is not None:
        raise ValueError('extra readback')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--commands', type=Path)
    action.add_argument('--check', type=Path, metavar='READBACK')
    parser.add_argument('--burst', action='store_true', help='commands: AXI4 INCR bursts')
    args = parser.parse_args()
    image = args.image.read_bytes()
    tiles = list(packets(image))
    if args.commands:
        lines = script_burst(tiles) if args.burst else script(tiles)
        args.commands.write_text('\n'.join(lines)+'\n')
        return
    results = readback(tiles, args.check)
    print(json.dumps(dict(vector_sha256=digest(image), results=results), indent=2))
    if any(r['failed'] for r in results):
        raise SystemExit('matrix mismatch')


if __name__ == '__main__':
    main()
