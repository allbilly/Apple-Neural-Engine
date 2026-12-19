"""Replay M1 tiles through the synchronous memory interface."""
from pathlib import Path
import hashlib
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ClockCycles
import numpy as np
from test_linear import pack
from silicon.bulk_replay import encode, HEADER


async def tile(dut, w, x, y, raw=False, corrupt=False):
    a, b, ref = pack(w, x, y, raw)
    m, n = ref.shape
    pitch = a.shape[1]
    packet = encode(w, x, y, raw)
    assert HEADER.unpack_from(packet) == (m, n, pitch)
    dut.rows.value, dut.columns.value, dut.pitch_k.value = m, n, pitch
    dut.load.value = 1
    banks = (a, b[:, :n:2].T, b[:, 1:n:2].T, ref)
    digest = hashlib.sha256()
    for bank, matrix in enumerate(banks):
        dut.bank.value = bank
        words = np.ascontiguousarray(matrix).view('<u4' if bank == 3 else '<u8')
        digest.update(words.tobytes())
        for row, line in enumerate(words):
            for i, word in enumerate(line):
                addr = row*(16 if bank == 3 else 1024)+i
                dut.addr.value = addr
                flip = corrupt and bank == 3 and addr in (0, (m-1)*16+n//2-1)
                dut.data.value = int(word) ^ (0x10000 if flip else 0)
                await FallingEdge(dut.clk)
    assert digest.digest() == hashlib.sha256(packet[HEADER.size:]).digest()
    dut.load.value = 0
    dut.start.value = 1
    await FallingEdge(dut.clk)
    dut.start.value = 0
    assert dut.busy.value and not dut.invalid.value
    limit = m*n*pitch//4 + 32
    await ClockCycles(dut.clk, limit)
    await FallingEdge(dut.clk)
    assert dut.done.value and not dut.busy.value
    assert 0 < int(dut.cycles.value) < limit
    errors = 2 if corrupt else 0
    assert int(dut.failed.value) == errors
    assert int(dut.passed.value) == m*n-errors
    if corrupt:
        assert int(dut.first_index.value) == 1
        assert int(dut.actual.value) == int(ref[0, 1])
        assert int(dut.expected.value) == int(ref[0, 1]) ^ 1
    else:
        dut._log.info('shape=%s vectors=%d sha256=%s cycles=%d',
                      (m, n, pitch), m*n, digest.hexdigest(), int(dut.cycles.value))


@cocotb.test()
async def bulk(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit='ns').start())
    dut.rst_n.value = dut.start.value = dut.load.value = 0
    await FallingEdge(dut.clk)
    dut.rst_n.value = dut.start.value = 1
    dut.rows.value = 0
    await FallingEdge(dut.clk)
    assert dut.invalid.value and not dut.busy.value
    dut.start.value = 0
    root = Path(__file__).resolve().parents[2]/'silicon'
    with np.load(root/'m1_h13.npz') as data:
        for name in ('k192', 'k768', 'k1024', 'k4096', 'issue2'):
            w, x, y = (data[name+'_'+s] for s in ('w', 'x', 'y'))
            cols = [0, 1] if name == 'issue2' else [*range(8), 11, 18, 57, 191]
            for i in range(0, len(x), 32):
                await tile(dut, w[cols], x[i:i+32], y[i:i+32, cols])
    with np.load(root/'m1_raw.npz') as data:
        cols = [0, 1, 6, 7, 62, 63, *range(64, 74)]
        for corrupt in (True, False):
            await tile(dut, data['w'][cols], data['x'][:6], data['y'][:6, cols],
                       raw=True, corrupt=corrupt)
