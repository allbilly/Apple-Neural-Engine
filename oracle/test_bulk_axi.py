"""The host-side AXI replay parser must reject anything but an exact readback."""
import struct

import numpy as np
import pytest

from silicon.bulk_axi import check, packets, reads, readback
from silicon.bulk_replay import HEADER, encode


def tile():
    x = np.arange(8, dtype='e').reshape(2, 4)
    w = np.arange(16, dtype='e').reshape(4, 4)
    y = np.array([[1, 2, 3, 4], [-1, -2, -3, -4]], dtype='e')
    return encode(w, x, y, True)


def response(packet, *, cycles=1542, passed=8, pair=0):
    m, n, _ = HEADER.unpack_from(packet)
    registers = [cycles, passed, 0, 0xffffffff, pair]
    output = struct.unpack(f'<{m*n//2}I', packet[-2*m*n:])
    return [f'{addr:08x} {value:08x}'
            for addr, value in zip(reads(packet), registers + list(output))]


def write(tmp_path, lines):
    path = tmp_path / 'readback.txt'
    path.write_text('\n'.join(lines) + '\n')
    return path


def test_exact_readback(tmp_path):
    packet = tile()
    [result] = readback([packet], write(tmp_path, response(packet)))
    assert result['failed'] == 0 and result['passed'] == 8


@pytest.mark.parametrize('damage', ['short', 'swap', 'extra', 'bad_status'])
def test_inexact_readback_rejected(tmp_path, damage):
    packet = tile()
    lines = response(packet)
    if damage == 'short':
        lines = lines[:-1]
    elif damage == 'swap':
        lines[0], lines[1] = lines[1], lines[0]
    elif damage == 'extra':
        lines += ['00000000 00000000']
    else:
        lines = response(packet, passed=7)
    with pytest.raises((ValueError, RuntimeError)):
        readback([packet], write(tmp_path, lines))


def test_packet_framing():
    packet = tile()
    assert list(packets(packet)) == [packet]
    with pytest.raises(ValueError, match='empty'):
        list(packets(b''))
    with pytest.raises(ValueError, match='truncated'):
        list(packets(packet[:-1]))
    with pytest.raises(ValueError, match='invalid'):
        list(packets(HEADER.pack(0, 4, 768) + packet[HEADER.size:]))


def test_pair_word_is_split_low_expected_high_actual():
    packet = tile()
    pair = (0xbc01 << 16) | 0xbc00
    values = [1542, 8, 0, 0xffffffff, pair] + list(
        struct.unpack('<4I', packet[-16:]))
    with pytest.raises(RuntimeError, match='disagrees'):
        check(packet, values)


def test_burst_grouping_keeps_every_transaction():
    from silicon.bulk_axi import read_bursts, write_bursts, writes, reads
    packet = tile()
    flat = [(base + 4*i, value) for base, words in write_bursts(writes(packet))
            for i, value in enumerate(words)]
    assert flat == list(writes(packet))
    addrs = [base + 4*i for base, count in read_bursts(reads(packet))
             for i in range(count)]
    assert addrs == list(reads(packet))


def test_burst_grouping_splits_on_gap_and_limit():
    from silicon.bulk_axi import read_bursts, write_bursts
    transactions = [(0, 1), (4, 2), (8, 3), (0x100, 4), (0x104, 5)]
    assert list(write_bursts(transactions)) == [(0, [1, 2, 3]), (0x100, [4, 5])]
    assert list(write_bursts([(4*i, i) for i in range(300)], limit=256))[0][1] == list(range(256))
    assert [count for _, count in read_bursts([0, 4, 8, 0x40])] == [3, 1]
