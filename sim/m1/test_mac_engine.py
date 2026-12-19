import math
import random
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, FallingEdge

from oracle.ane_numerics import ane_dot_product
from oracle.b1_unpack_oracle import FMT_FP16, FMT_INT4_LUT, FMT_SPARSE, FP16_POS_INF, clean_fp16_input
from oracle.b5_epilogue_lut_oracle import ACT_LUT, ACT_NONE, ACT_RELU, ane_epilogue_goc_oracle, build_pwl_table
from oracle.fp16_utils import float_to_fp16_bits, fp16_bits_to_float


def _pack4_16(vals: list[int]) -> int:
    return (
        ((vals[3] & 0xFFFF) << 48)
        | ((vals[2] & 0xFFFF) << 32)
        | ((vals[1] & 0xFFFF) << 16)
        | (vals[0] & 0xFFFF)
    )


async def _reset_dut(dut):
    dut.rst_n.value = 0
    dut.valid_in.value = 0
    dut.in_last.value = 0
    dut.x_in.value = 0
    dut.w_fp16_in.value = 0
    dut.w_nibble_in.value = 0
    dut.sparse_mask_in.value = 0xF
    dut.weight_fmt.value = FMT_FP16
    for i in range(16):
        dut.lut[i].value = 0
    dut.gain_in.value = float_to_fp16_bits(1.0)
    dut.bias_in.value = 0x0000
    dut.act_mode.value = 0
    dut.lut_scale.value = float_to_fp16_bits(1.0)
    dut.lut_offset.value = 0x0000
    for i in range(33):
        dut.knots[i].value = 0
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def _stream_dot_product(dut, x_vec: list[int], w_vec: list[int], rng: random.Random | None = None) -> int:
    """Stream an arbitrary-length dot product (4 lanes/beat) into `mac_engine` and return final `mac_result`."""
    assert len(x_vec) == len(w_vec) and len(x_vec) > 0
    xs = list(x_vec)
    ws = list(w_vec)
    while len(xs) % 4 != 0:
        xs.append(0x0000)
        ws.append(0x0000)

    num_beats = len(xs) // 4
    for b in range(num_beats):
        # Optional random valid-gap bubbles
        while rng is not None and rng.random() < 0.25:
            dut.valid_in.value = 0
            dut.in_last.value = 0
            await RisingEdge(dut.clk)

        dut.valid_in.value = 1
        dut.in_last.value = 1 if (b == num_beats - 1) else 0
        dut.x_in.value = _pack4_16(xs[4 * b : 4 * b + 4])
        dut.w_fp16_in.value = _pack4_16(ws[4 * b : 4 * b + 4])
        await RisingEdge(dut.clk)

    dut.valid_in.value = 0
    dut.in_last.value = 0

    # Wait for the 2-stage pipeline (Unpack -> Accum) to assert `mac_last`
    for _ in range(4):
        await FallingEdge(dut.clk)
        if int(dut.mac_valid.value) == 1 and int(dut.mac_last.value) == 1:
            return int(dut.mac_result.value)
        await RisingEdge(dut.clk)

    raise AssertionError("Timed out waiting for mac_last after final beat")


@cocotb.test()
async def test_mac_engine_paper_probes(dut):
    """Run all paper silicon probes (Listing 3.1a & Table 3.1) through the full 4-lane mac_engine."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await _reset_dut(dut)

    one = float_to_fp16_bits(1.0)

    # 1. [4096.0] + [1.0]*1024 -> 5116.0
    v5116 = [float_to_fp16_bits(4096.0)] + [one] * 1024
    res_5116 = await _stream_dot_product(dut, v5116, [one] * len(v5116))
    assert fp16_bits_to_float(res_5116) == 5116.0, f"5116 probe failed: got {fp16_bits_to_float(res_5116)}"

    # 2. Table 3.1 cancellation sweep in both [B, -B, 1] and [B, 1, -B] orderings
    expected_table = {
        1024.0: 16.0,
        3000.0: 16.0,
        4090.0: 16.0,
        4096.0: 4.0,
        8000.0: 4.0,
        16000.0: 4.0,
        30000.0: 4.0,
    }
    for B, exp_out in expected_table.items():
        v1 = [float_to_fp16_bits(B), float_to_fp16_bits(-B), one] * 16
        v2 = [float_to_fp16_bits(B), one, float_to_fp16_bits(-B)] * 16
        got1 = fp16_bits_to_float(await _stream_dot_product(dut, v1, [one] * len(v1)))
        got2 = fp16_bits_to_float(await _stream_dot_product(dut, v2, [one] * len(v2)))
        assert got1 == exp_out, f"[B,-B,1] at B={B}: expected {exp_out}, got {got1}"
        assert got2 == exp_out, f"[B,1,-B] at B={B}: expected {exp_out}, got {got2}"

    # 3. 32752 passes, 32768 saturates to +Inf (§3.7)
    res_32752 = await _stream_dot_product(dut, [float_to_fp16_bits(32752.0)], [one])
    res_32768 = await _stream_dot_product(dut, [float_to_fp16_bits(32768.0)], [one])
    assert res_32752 == float_to_fp16_bits(32752.0)
    assert res_32768 == FP16_POS_INF


@cocotb.test()
async def test_mac_engine_randomized_streams(dut):
    """Stream 500 random-length dot products with random valid bubbles against `ane_dot_product`."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await _reset_dut(dut)
    rng = random.Random(2026)

    for idx in range(500):
        length = rng.randint(1, 64)
        x_vec = [rng.randint(0, 0xFFFF) for _ in range(length)]
        w_vec = [rng.randint(0, 0xFFFF) for _ in range(length)]

        expected = ane_dot_product(x_vec, w_vec)
        actual = await _stream_dot_product(dut, x_vec, w_vec, rng=rng)
        assert actual == expected, (
            f"Dot product {idx} (len={length}) mismatch: Oracle=0x{expected:04X} Hardware=0x{actual:04X}"
        )


@cocotb.test()
async def test_mac_engine_with_epilogue_modes(dut):
    """Stream 200 random dot products through full MAC + Epilogue (GOC + Bypass/ReLU/33-Knot LUT)."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await _reset_dut(dut)
    rng = random.Random(777)

    scale_s, off_s, sig_knots = build_pwl_table(lambda x: 1.0 / (1.0 + math.exp(-x)), -8.0, 8.0)
    dut.lut_scale.value = scale_s
    dut.lut_offset.value = off_s
    for i in range(33):
        dut.knots[i].value = sig_knots[i]

    for idx in range(200):
        length = rng.randint(1, 32)
        x_vec = [rng.randint(0, 0xFFFF) for _ in range(length)]
        w_vec = [rng.randint(0, 0xFFFF) for _ in range(length)]
        gb = clean_fp16_input(rng.randint(0, 0xFFFF), op_is_mac=1)
        bb = clean_fp16_input(rng.randint(0, 0xFFFF), op_is_mac=1)
        mode = rng.choice([ACT_NONE, ACT_RELU, ACT_LUT])

        dut.gain_in.value = gb
        dut.bias_in.value = bb
        dut.act_mode.value = mode

        raw_dot = ane_dot_product(x_vec, w_vec)
        expected = ane_epilogue_goc_oracle(raw_dot, gb, bb, mode, scale_s, off_s, sig_knots)
        actual = await _stream_dot_product(dut, x_vec, w_vec, rng=rng)
        assert actual == expected, (
            f"Epilogue dot product {idx} (mode={mode}) mismatch: Oracle=0x{expected:04X} Hardware=0x{actual:04X}"
        )
