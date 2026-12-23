from pathlib import Path

import numpy as np
import pytest

from silicon.dma_jtag import CONTROL, reads, readback, script, vector


def surface(batch, expected):
    raw = bytearray(batch.initial)
    for i, row in enumerate(np.asarray(expected)):
        offset = 64 + i*batch.stride
        raw[offset:offset + row.nbytes] = row.tobytes()
    return bytes(raw)


def responses(batch, expected, status=2, committed=None):
    committed = batch.shape[0]*batch.shape[1] if committed is None else committed
    words = [status, committed]
    words += [int.from_bytes(surface(batch, expected)[i:i+4], 'little')
              for i in range(0, len(batch.initial), 4)]
    return '\n'.join(f'{addr:08x} {word:08x}' for addr, word in zip(reads(batch), words))+'\n'


def test_script_loads_all_windows_and_polls_control():
    batch, _ = vector()
    lines = list(script(batch))
    assert lines[0].startswith('W 00000000 ')
    assert any(line.startswith('W 01000000 ') for line in lines)
    assert any(line.startswith('W 02000000 ') for line in lines)
    assert any(line.startswith('W 03000000 ') for line in lines)
    assert f'W {CONTROL+4:08x} 00000000' in lines
    assert f'W {CONTROL:08x} 00000001' in lines
    assert f'P {CONTROL:08x}' in lines


def test_readback_accepts_matching_surface(tmp_path):
    batch, expected = vector()
    path = tmp_path/'readback'
    path.write_text(responses(batch, expected))
    record = readback(batch, expected, path)
    assert record['status'] == 2
    assert record['committed'] == 4


def test_readback_rejects_fault(tmp_path):
    batch, expected = vector()
    path = tmp_path/'readback'
    path.write_text(responses(batch, expected, status=4))
    with pytest.raises(ValueError, match='did not complete'):
        readback(batch, expected, path)


def test_readback_rejects_short_count(tmp_path):
    batch, expected = vector()
    path = tmp_path/'readback'
    path.write_text(responses(batch, expected, committed=3))
    with pytest.raises(ValueError, match='committed 3'):
        readback(batch, expected, path)


def test_readback_rejects_wrong_surface(tmp_path):
    batch, expected = vector()
    wrong = expected.copy()
    wrong[0, 0] = np.float16(31.0).view(np.uint16)
    path = tmp_path/'readback'
    path.write_text(responses(batch, wrong))
    with pytest.raises(ValueError, match='physical mismatch'):
        readback(batch, expected, path)
