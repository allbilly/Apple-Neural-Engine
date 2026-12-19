"""Drive independent AXI4-Lite channels using the hardware host transactions."""
import os
from pathlib import Path
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ClockCycles

from silicon.bulk_axi import ID, writes, reads, check, packets
from silicon.bulk_replay import corpus, encode, describe


async def write(d, addr, value, order=0, stall=0, strobes=15, error=False):
    assert d.awready.value and d.wready.value
    d.awaddr.value, d.wdata.value, d.wstrb.value = addr, value, strobes
    d.awvalid.value, d.wvalid.value = int(order >= 0), int(order <= 0)
    if order:
        await FallingEdge(d.clk)
        assert not d.bvalid.value
        assert int(d.awready.value) == (order < 0)
        assert int(d.wready.value) == (order > 0)
        d.awvalid.value, d.wvalid.value = int(order < 0), int(order > 0)
    await FallingEdge(d.clk)
    d.awvalid.value = d.wvalid.value = 0
    d.awaddr.value = d.wdata.value = 0xffffffff
    for _ in range(stall+1):
        await FallingEdge(d.clk)
        assert d.bvalid.value and int(d.bresp.value) == (2 if error else 0), hex(addr)
        assert not d.awready.value and not d.wready.value
    d.bready.value = 1
    await FallingEdge(d.clk)
    d.bready.value = 0


async def read(d, addr, stall=0, error=False):
    assert d.arready.value
    d.arvalid.value, d.araddr.value = 1, addr
    await FallingEdge(d.clk)
    d.arvalid.value = 0
    d.araddr.value = 0xffffffff
    data = int(d.rdata.value)
    for i in range(stall+1):
        if i:
            await FallingEdge(d.clk)
        assert d.rvalid.value and not d.arready.value
        assert int(d.rresp.value) == (2 if error else 0)
        assert int(d.rdata.value) == data
    d.rready.value = 1
    await FallingEdge(d.clk)
    d.rready.value = 0
    return data


@cocotb.test()
async def registers(d):
    cocotb.start_soon(Clock(d.clk, 10, unit='ns').start())
    d.rst_n.value = d.awvalid.value = d.wvalid.value = d.arvalid.value = 0
    d.bready.value = d.rready.value = 0
    await ClockCycles(d.clk, 3)
    d.rst_n.value = 1
    await FallingEdge(d.clk)
    assert await read(d, 28, stall=3) == ID
    await read(d, 0x1000, error=True)
    await read(d, 3, error=True)
    await write(d, 4, 1, strobes=3, error=True)
    await write(d, 0xa0000, 0, error=True)
    await write(d, 0x40004, 0, error=True)
    await write(d, 0x40000, 0, order=-1)
    await write(d, 0x4000c, 0, order=1, stall=3, error=True)
    await write(d, 0, 1)
    assert await read(d, 0) == 4
    image = b''.join(encode(*args) for _, *args in corpus())
    tiles = list(packets(image))
    responses = []
    damaged = bytearray(tiles[-1])
    start = -2*describe(damaged)['vectors']
    damaged[start] ^= 1
    damaged[start+2] ^= 1
    damaged[-2] ^= 1
    for packet in [*tiles[:-1], damaged, tiles[-1]]:
        info = describe(packet)
        for i, (addr, value) in enumerate(writes(packet)):
            await write(d, addr, value, order=(i % 3)-1 if i < 12 else 0, stall=int(i == 4))
            if i == 0:
                assert await read(d, 4) == value
        assert await read(d, 0, stall=3) == 1
        await write(d, 4, 0, error=True)
        await write(d, 0, 1, error=True)
        await write(d, 0x100000, 0, error=True)
        await read(d, 0x1000, error=True)
        for _ in range(1000):
            await ClockCycles(d.clk, 100, rising=False)
            if await read(d, 0) == 2:
                break
        else:
            raise AssertionError('status timeout')
        values = [await read(d, a, stall=int(a == 0x1000)) for a in reads(packet)]
        result = check(packet, values)
        await read(d, 0x1000 + info['vectors']*2, error=True)
        if packet is damaged:
            assert result['failed'] == 3 and result['first_index'] == 0
            assert result['expected'] == result['actual'] ^ 1
            assert d.fault.value
        else:
            assert result['passed'] == info['vectors'] and not d.fault.value
            assert result['output_sha256'] == info['expected_sha256']
            responses.extend(f'{a:08x} {v:08x}\n' for a, v in zip(reads(packet), values))
        d._log.info('AXI %s passed=%d failed=%d first=%d cycles=%d', info['shape'],
                    result['passed'], result['failed'], result['first_index'], result['cycles'])
    if 'AXI_DUMP' in os.environ:
        Path(os.environ['AXI_DUMP']).write_text(''.join(responses))
