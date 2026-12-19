"""Paper M1 MAC against ones, using the reduction corpus. No device access."""
import hashlib
import json
from pathlib import Path
import random
import subprocess

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge
import numpy as np

from silicon.reduction import FILLS, SCHEMA, cases, compare

ROOT = Path(__file__).resolve().parents[2]


def beats(inputs):
    for case, (meta, x) in enumerate(inputs):
        # Address the original C-order tensor along its reduction stride.
        axis = meta['axis']
        for index, coords in enumerate(np.ndindex(2, 2)):
            key = list(coords)
            key.insert(axis, slice(None))
            row = x[tuple(key)]
            for start in range(0, len(row), 4):
                lanes = row[start:start+4].tobytes().ljust(8, b'\0')
                yield int.from_bytes(lanes, 'little'), start+4 >= len(row), case, index


async def replay(dut, inputs, fill, stalled):
    rng = random.Random(42)
    output = [bytearray([fill]*8) for _ in inputs]
    dut.rst_n.value = dut.valid_in.value = dut.in_last.value = 0
    await FallingEdge(dut.clk)
    assert not dut.mac_valid.value and not dut.mac_last.value
    dut.rst_n.value = 1
    previous = None
    stream = iter(beats(inputs))
    current = next(stream)
    accepted = completed = bubbles = 0
    while current is not None or previous is not None:
        send = current is not None and (not stalled or rng.random() >= 0.2)
        if current is not None and not send:
            bubbles += 1
        assert dut.ready_in.value, 'M1 engine must accept a beat every clock'
        dut.valid_in.value = int(send)
        dut.x_in.value = current[0] if send else 0
        dut.in_last.value = int(send and current[1])
        await FallingEdge(dut.clk)
        assert bool(dut.mac_valid.value) == (previous is not None)
        assert bool(dut.mac_last.value) == (previous is not None and previous[1])
        if previous is not None and previous[1]:
            _, _, case, index = previous
            assert (case, index) == divmod(completed, 4)
            output[case][2*index:2*index+2] = int(dut.mac_result.value).to_bytes(2, 'little')
            completed += 1
        previous = current if send else None
        if send:
            accepted += 1
            current = next(stream, None)
    await FallingEdge(dut.clk)
    assert not dut.mac_valid.value and not dut.mac_last.value
    assert completed == 4*len(inputs)
    assert accepted == sum(4*((meta['shape'][meta['axis']]+3)//4) for meta, _ in inputs)
    return output, dict(beats=accepted, outputs=completed, bubbles=bubbles, host_fill=fill)


@cocotb.test()
async def reduction(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit='ns').start())
    dut.weight_fmt.value = dut.w_nibble_in.value = dut.act_mode.value = 0
    dut.sparse_mask_in.value = 15
    dut.gain_in.value = dut.lut_scale.value = 0x3c00
    dut.bias_in.value = dut.lut_offset.value = 0
    dut.w_fp16_in.value = 0x3c003c003c003c00
    inputs = list(cases())
    assert len(inputs) == 240
    records = [dict(case=meta, runs=[]) for meta, _ in inputs]
    passes = []
    for i, fill in enumerate(FILLS):
        outputs, stats = await replay(dut, inputs, fill, stalled=bool(i))
        passes.append(stats)
        for record, data in zip(records, outputs, strict=True):
            record['runs'].append(dict(fill=fill, output_hex=data.hex()))
    assert passes[1]['bubbles'] > 0
    rtl = sorted((ROOT/'rtl/m1').glob('*.sv'))
    source = dict(kind='simulation', model='rtl/m1', operation='mac-against-ones',
                  simulator=cocotb.SIM_NAME, version=cocotb.SIM_VERSION, passes=passes,
                  revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                  rtl_sha256=hashlib.sha256(b''.join(p.read_bytes() for p in rtl)).hexdigest())
    bundle = dict(schema=SCHEMA, source=source, records=records)
    build = ROOT/'build'
    build.mkdir(exist_ok=True)
    (build/'reduction-rtl.json').write_text(json.dumps(bundle, indent=2)+'\n')
    report = compare(bundle)
    (build/'reduction-rtl-comparison.json').write_text(json.dumps(report, indent=2)+'\n')
    for model, differences in report['model_mismatches'].items():
        dut._log.info('RTL vs %s: %d/%d mismatches; first=%s',
                      model, len(differences), report['outputs'], differences[:1])
    dut._log.info('RTL issue #2 raw bits: %s', report['issue2_bits'])
    assert not report['fill_mismatches'] and not report['control_mismatches']
    assert not report['model_mismatches']['paper-mac']
