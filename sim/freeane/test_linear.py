"""Standalone silicon replay with seeded stalls and interrupted submissions."""
from pathlib import Path
import random
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge
import numpy as np


async def reset(dut):
    dut.start.value = dut.data_valid.value = dut.rst_n.value = 0
    await FallingEdge(dut.clk)
    assert not dut.writing.value and not dut.done.value
    dut.rst_n.value = 1


def pack(w, x, expected, raw):
    m, k = x.shape
    n = len(w)
    pitch = max(768, k)
    # The synthetic corpus has exact power-of-two row peaks.
    bound = max(1, np.abs(w.astype('f')).sum(axis=1).max())
    scale = (np.ones(m, 'f') if raw else
             np.exp2(np.floor(np.log2(32768/bound/np.abs(x).max(axis=1)))))
    a = np.zeros((m, pitch), 'e')
    a[:, :k] = x * scale[:, None]
    b = np.zeros((pitch, max(768, n)), 'e')
    b[:k, :n] = w.T
    ref = (expected * scale[:, None]).astype('e').view('H')
    return a, b, ref


async def replay(dut, w, x, expected, rng, abort=False, raw=False):
    a, b, ref = pack(w, x, expected, raw)
    m, pitch = a.shape
    n = len(w)
    dut.rows.value, dut.columns.value, dut.pitch_k.value = m, n, pitch
    dut.start.value = 1
    await FallingEdge(dut.clk)
    dut.start.value = 0
    sent = received = 0
    for cycle in range(m*n*pitch//4 + 32):
        if abort and cycle == 20:
            await reset(dut)
            return
        if dut.done.value:
            assert received == m*n and sent == m*n*pitch//8
            return
        if dut.writing.value:
            row, col = divmod(received, n)
            assert (int(dut.out_row.value), int(dut.out_col.value)) == (row, col)
            for lane in range(2):
                got = int(dut.y[lane].value)
                assert got == ref[row, col+lane], (row, col+lane, hex(got), hex(ref[row, col+lane]))
            received += 2
        dut.data_valid.value = 0
        if dut.reading.value and rng.random() > 0.15:
            pair, beat = divmod(sent, pitch//4)
            row, col = divmod(2*pair, n)
            j = 4*beat
            assert (int(dut.row.value), int(dut.col.value), int(dut.k.value)) == (row, col, j)
            dut.x.value = int.from_bytes(a[row, j:j+4].tobytes(), 'little')
            dut.w0.value = int.from_bytes(b[j:j+4, col].tobytes(), 'little')
            dut.w1.value = int.from_bytes(b[j:j+4, col+1].tobytes(), 'little')
            dut.data_valid.value = 1
            sent += 1
        await FallingEdge(dut.clk)
    raise AssertionError('linear controller timeout')


@cocotb.test()
async def silicon(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit='ns').start())
    await reset(dut)
    rng = random.Random(42)
    with np.load(Path(__file__).resolve().parents[2]/'silicon/m1_h13.npz') as data:
        for name in ('k192', 'k768', 'k1024', 'k4096', 'issue2'):
            w, x, y = (data[name+'_'+s] for s in ('w', 'x', 'y'))
            # Retain the sentinel setting the scale and sample dense columns.
            cols = [*range(8), 11, 18, 57, 191]
            if name == 'issue2':
                cols = [0, 1]
            if name == 'k192':
                await replay(dut, w[cols], x[:1], y[:1, cols], rng, abort=True)
            for i in range(0, len(x), 32):
                await replay(dut, w[cols], x[i:i+32], y[i:i+32, cols], rng)
    with np.load(Path(__file__).resolve().parents[2]/'silicon/m1_raw.npz') as data:
        cols = [0, 1, 6, 7, 62, 63, *range(64, 74)]
        await replay(dut, data['w'][cols], data['x'][:6], data['y'][:6, cols], rng, raw=True)
