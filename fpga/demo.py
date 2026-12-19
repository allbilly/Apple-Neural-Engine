#!/usr/bin/env python3
"""Live terminal comparison: Tang Nano 20K FPGA vs the M2 ANE vs plain CPU math.

The FPGA leg speaks the UART frame protocol in ``fpga/top.sv`` through
``fpga.verify.Board``.  The ANE leg is optional: it needs macOS, an Apple
Silicon ANE and ``aneforge`` (the same probe stack used in ``silicon/``).

Examples:
    .venv/bin/python fpga/demo.py --offline          # no board, oracle vs CPU
    PORT=/dev/ttyUSB0 .venv/bin/python fpga/demo.py  # one board pass
    .venv/bin/python fpga/demo.py --seconds 15       # keep going for 15 s

The FPGA result is bit-exact against the M2 rule set; the CPU column uses
IEEE float32 accumulation and is shown only as a baseline (it is expected to
disagree on some inputs, which is the point of the project).
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fpga.verify import Board, ONE, expected  # noqa: E402
from oracle.m2_epilogue import fp16_mul_away  # noqa: E402


def bits_to_float(bits: int) -> float:
    return float(np.array([bits], np.uint16).view(np.float16)[0])


def cpu_dot(x: list[int], w: list[int], bias: int, gain: int, relu: bool) -> int:
    """Ordinary IEEE float32 dot product, rounded to fp16 at the end."""
    xv = np.asarray(x, np.uint16).view(np.float16).astype(np.float32)
    wv = np.asarray(w, np.uint16).view(np.float16).astype(np.float32)
    acc = np.float32(bits_to_float(bias)) + np.dot(xv, wv)
    y = np.float16(acc)
    y = np.float16(np.float32(y) * np.float32(bits_to_float(gain)))
    if relu and y < 0:
        y = np.float16(0)
    return int(y.view(np.uint16))


def ane_dot(x: list[int], w: list[int]) -> int | None:
    """Run one plain (no bias/gain/relu) dot on the M2 ANE, if available."""
    try:
        import aneforge as af
        from silicon.probe_m2_step2 import compile_run
    except Exception:
        return None
    xa = np.asarray(x, np.uint16)
    wa = np.asarray(w, np.uint16)
    graph = af.input((1, len(x))) @ wa.reshape(-1, 1).view(np.float16)
    out, deterministic, _ = compile_run(graph, xa.reshape(1, -1))
    return int(out.ravel()[0]) if deterministic else None


def make_cases(seed: int, n_random: int) -> list[tuple[str, list[int], list[int], int, int, bool]]:
    rng = np.random.default_rng(seed)
    cases = [
        ("1 * 1", [ONE], [ONE], 0, ONE, False),
        ("1 * -1", [0xBC00], [ONE], 0, ONE, False),
        ("K=4 exact", [0x3C00, 0x4000, 0x3800, 0x3400], [ONE, 0x3800, 0x4000, 0x3C00], 0, ONE, False),
        ("K=4 bias", [0x3C00, 0x4000, 0x3800, 0x3400], [ONE, 0x3800, 0x4000, 0x3C00], 0x3800, ONE, False),
        ("K=4 scale 0.5", [0x3C00, 0x4000, 0x3800, 0x3400], [ONE, 0x3800, 0x4000, 0x3C00], 0, 0x3800, False),
        ("K=4 relu", [0xBC00, 0x4000, 0xB800, 0xB400], [ONE, 0x3800, 0x4000, 0x3C00], 0, ONE, True),
    ]
    for i in range(n_random):
        k = int(rng.choice([1, 2, 3, 4, 5, 8, 16, 33, 64, 257]))
        # Keep values in the normal fp16 range; include both signs.
        exps = rng.integers(10, 17, size=2 * k)
        fracs = rng.integers(0, 1024, size=2 * k)
        signs = rng.integers(0, 2, size=2 * k) << 15
        raw = (exps << 10) | fracs | signs
        x = raw[:k].astype(np.uint16).tolist()
        w = raw[k:].astype(np.uint16).tolist()
        bias = 0 if rng.random() < 0.5 else int(rng.integers(0, 0x10000))
        gain = ONE if rng.random() < 0.5 else int(rng.integers(0, 0x10000))
        cases.append((f"random K={k} #{i + 1}", x, w, bias, gain, bool(rng.random() < 0.3)))
    return cases


def find_port(explicit: str | None) -> str | None:
    if explicit:
        return explicit
    env = os.environ.get("PORT")
    if env:
        return env
    for pattern in ("/dev/ttyUSB*", "/dev/ttyACM*"):
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[0]
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="do not open a board; compare oracle vs CPU only")
    ap.add_argument("--port", help="serial port (default: $PORT, then /dev/ttyUSB* or /dev/ttyACM*)")
    ap.add_argument("--baud", type=int, default=1_500_000, help="UART baud (default: 1.5 Mbaud)")
    ap.add_argument("--cases", type=int, default=6, help="random cases per pass (default: 6)")
    ap.add_argument("--seconds", type=float, default=0, help="repeat passes for this many seconds (default: one pass)")
    ap.add_argument("--seed", type=int, default=1, help="random seed (default: 1)")
    args = ap.parse_args()

    board = None
    if not args.offline:
        port = find_port(args.port)
        if port is None:
            print("No FPGA serial port found. Connect a Tang Nano 20K or use --offline.", file=sys.stderr)
            return 2
        import fpga.verify as verify
        verify.PORT = port
        verify.BAUD = args.baud
        try:
            board = verify.Board()
        except Exception as exc:  # serial.SerialException and friends
            print(f"Could not open {port}: {exc}", file=sys.stderr)
            print("Use --offline to run the oracle/CPU comparison without a board.", file=sys.stderr)
            return 2
        print(f"FPGA: {port} @ {args.baud} baud")

    cases = make_cases(args.seed, args.cases)
    deadline = time.time() + args.seconds if args.seconds > 0 else None
    total = bad = 0
    print(f"{'case':22} {'oracle(ANE rules)':>18} {'FPGA':>18} {'CPU fp32':>18} {'ANE':>18}  match")
    while True:
        for name, x, w, bias, gain, relu in cases:
            exp = expected(x, w, bias, gain, relu)
            cpu = cpu_dot(x, w, bias, gain, relu)
            got = None
            if board is not None:
                got = int(board.run([x], [w], bias, gain, int(relu))[0])
            ane = None
            if bias == 0 and gain == ONE and not relu:
                ane = ane_dot(x, w)
            total += 1
            fpga_col = "----" if got is None else f"{got:04x} {bits_to_float(got):+9.4g}"
            ane_col = "----" if ane is None else f"{ane:04x} {bits_to_float(ane):+9.4g}"
            cpu_col = f"{cpu:04x} {bits_to_float(cpu):+9.4g}"
            orc_col = f"{exp:04x} {bits_to_float(exp):+9.4g}"
            ok = got is None or got == exp
            if not ok:
                bad += 1
            print(f"{name:22} {orc_col:>18} {fpga_col:>18} {cpu_col:>18} {ane_col:>18}  {'--' if got is None else ('OK' if ok else 'MISMATCH')}")
        if deadline is None or time.time() >= deadline:
            break
        cases = make_cases(args.seed + int(time.time()), args.cases)

    if board is not None:
        print(f"\n{total - bad}/{total} FPGA results bit-exact vs the M2 oracle ({bad} mismatches)")
    else:
        print(f"\n{total} oracle/CPU cases checked (offline; no FPGA board)")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
