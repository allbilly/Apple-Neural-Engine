"""Drive bulk_axi4 with INCR bursts and compare against the same host model."""
import os
from pathlib import Path
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ClockCycles

from silicon.bulk_axi import ID, writes, reads, check, packets
from silicon.bulk_replay import corpus, encode, describe


async def write_burst(d, addr, words):
    """One AW/W burst; returns the B response."""
    assert words and len(words) <= 256
    d.awaddr.value, d.awlen.value, d.awvalid.value = addr, len(words)-1, 1
    while not int(d.awready.value):
        await FallingEdge(d.clk)
    await FallingEdge(d.clk)
    d.awvalid.value = 0
    for i, value in enumerate(words):
        d.wdata.value, d.wstrb.value, d.wvalid.value = value, 15, 1
        d.wlast.value = int(i == len(words)-1)
        while not int(d.wready.value):
            await FallingEdge(d.clk)
        await FallingEdge(d.clk)
    d.wvalid.value = d.wlast.value = 0
    d.bready.value = 1
    while not int(d.bvalid.value):
        await FallingEdge(d.clk)
    resp = int(d.bresp.value)
    await FallingEdge(d.clk)
    d.bready.value = 0
    return resp


async def read_burst(d, addr, count):
    assert 0 < count <= 256
    d.araddr.value, d.arlen.value, d.arvalid.value = addr, count-1, 1
    while not int(d.arready.value):
        await FallingEdge(d.clk)
    await FallingEdge(d.clk)
    d.arvalid.value = 0
    values = []
    for i in range(count):
        while not int(d.rvalid.value):
            await FallingEdge(d.clk)
        assert int(d.rresp.value) == 0
        assert int(d.rlast.value) == (i == count-1)
        values.append(int(d.rdata.value))
        d.rready.value = 1
        await FallingEdge(d.clk)
        d.rready.value = 0
    return values


def bursts(transactions, limit=256):
    """Group contiguous 32-bit writes into bursts, never crossing a gap."""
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


@cocotb.test()
async def registers_and_tiles(d):
    cocotb.start_soon(Clock(d.clk, 10, unit='ns').start())
    d.rst_n.value = d.awvalid.value = d.wvalid.value = d.arvalid.value = 0
    d.bready.value = d.rready.value = 0
    await ClockCycles(d.clk, 3)
    d.rst_n.value = 1
    await FallingEdge(d.clk)
    assert await read_burst(d, 28, 1) == [ID]
    # A one-beat write burst to the dimensions register.
    resp = await write_burst(d, 4, [0x0004_0202])
    d._log.info('dims burst resp=%0d w_addr=%x busy=%d w_bad=%d', resp,
                int(d.w_addr.value), int(d.busy.value), int(d.w_bad.value))
    assert resp == 0
    assert await read_burst(d, 4, 1) == [0x0004_0202]

    image = b''.join(encode(*args) for _, *args in list(corpus())[:2])
    for packet in packets(image):
        info = describe(packet)
        for addr, words in bursts(writes(packet)):
            assert await write_burst(d, addr, words) == 0, hex(addr)
        status = await read_burst(d, 0, 1)
        regs = await read_burst(d, 4, 5)
        d._log.info('loaded %s regs=%s invalid=%d busy=%d done=%d pending=%d low_addr=%x',
                    info['shape'], [hex(v) for v in regs],
                    int(d.invalid.value), int(d.busy.value), int(d.done.value),
                    int(d.pending.value), int(d.low_addr.value))
        assert status[0] & 2 == 0
        for _ in range(1000):
            await ClockCycles(d.clk, 100, rising=False)
            if (await read_burst(d, 0, 1))[0] & 2:
                break
        else:
            raise AssertionError('status timeout')
        values = []
        values += await read_burst(d, 8, 5)
        values += await read_burst(d, 0x1000, info['vectors']//2)
        result = check(packet, values)
        assert result['passed'] == info['vectors'] and not d.fault.value
        assert result['output_sha256'] == info['expected_sha256']
        d._log.info('AXI4 %s passed=%d cycles=%d', info['shape'], result['passed'], result['cycles'])
