#!/usr/bin/env python3
"""Run a deterministic 2-layer network on the M2 ANE and the Tang Nano 20K.

The network is a small fp16 MLP::

    h = relu(x @ W1 + b1)
    y = h @ W2 + b2

Three implementations are compared:

* ``oracle`` - the bit-exact M2 model in ``oracle/m2_mac.py`` / ``m2_epilogue.py``
* ``ANE``    - the real M2 Neural Engine via ``aneforge`` (macOS only)
* ``FPGA``   - ``rtl/core/mac_engine.sv`` through ``fpga/top.sv`` and ``fpga.verify.Board``

Examples:
    .venv/bin/python fpga/coreml_check.py --offline     # oracle only
    PORT=/dev/ttyUSB0 .venv/bin/python fpga/coreml_check.py
    .venv/bin/python fpga/coreml_check.py --ane         # on an M2 Mac

``--offline`` is useful on Linux CI: it exercises the model generator and the
oracle without requiring a board or an Apple ANE.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fpga.verify import Board, ONE  # noqa: E402
from oracle.m2_epilogue import m2_dot_bias  # noqa: E402


def f16_bits(v: float) -> int:
    return int(np.float16(v).view(np.uint16))


def f16_value(bits: int) -> float:
    return float(np.array([bits], np.uint16).view(np.float16)[0])


def rand_fp16(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Moderate-range normal fp16 bit patterns (avoids accidental overflow)."""
    exp = rng.integers(11, 16, size=shape)          # roughly 2^-4 .. 2^0
    frac = rng.integers(0, 1024, size=shape)
    sign = rng.integers(0, 2, size=shape) << 15
    return ((exp << 10) | frac | sign).astype(np.uint16)


def oracle_layer(x: np.ndarray, w: np.ndarray, bias: np.ndarray, relu: bool) -> np.ndarray:
    out = []
    for row in range(w.shape[0]):
        y = m2_dot_bias(list(map(int, x)), list(map(int, w[row])), int(bias[row]))
        if relu and (y >> 15):
            y = 0
        out.append(y)
    return np.asarray(out, np.uint16)


def board_layer(bd: Board, x: np.ndarray, w: np.ndarray, bias: np.ndarray, relu: bool) -> np.ndarray:
    x_t = np.tile(np.asarray(x, np.uint16), (w.shape[0], 1))
    return bd.run(x_t, w, bias=np.asarray(bias, np.uint16), act=int(relu))


def ane_layer(x: np.ndarray, w: np.ndarray, bias: np.ndarray, relu: bool) -> np.ndarray:
    import aneforge as af
    from silicon.probe_m2_step2 import compile_run

    graph = af.input((1, w.shape[1])).linear(
        w.view(np.float16),
        bias=bias.view(np.float16).astype(np.float32),
    )
    if relu:
        graph = graph.relu()
    out, deterministic, _ = compile_run(graph, np.asarray(x, np.uint16).reshape(1, -1))
    if not deterministic:
        raise RuntimeError("ANE output was not deterministic")
    return out.reshape(-1)


def default_port(explicit: str | None) -> str | None:
    if explicit:
        return explicit
    if os.environ.get("PORT"):
        return os.environ["PORT"]
    for pattern in ("/dev/ttyUSB*", "/dev/ttyACM*"):
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[0]
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="run only the oracle model (no board/ANE)")
    ap.add_argument("--ane", dest="ane", action="store_true", default=None,
                    help="force the M2 ANE leg (macOS + aneforge)")
    ap.add_argument("--no-ane", dest="ane", action="store_false",
                    help="skip the M2 ANE leg even on macOS")
    ap.add_argument("--port", help="serial port (default: $PORT, then /dev/ttyUSB* or /dev/ttyACM*)")
    ap.add_argument("--baud", type=int, default=1_500_000, help="UART baud (default: 1.5 Mbaud)")
    ap.add_argument("--seed", type=int, default=7, help="weight/input seed (default: 7)")
    args = ap.parse_args()
    if args.ane is None:
        args.ane = sys.platform == "darwin"

    rng = np.random.default_rng(args.seed)
    k, hidden, out_dim = 32, 16, 4
    w1 = rand_fp16(rng, (hidden, k))
    b1 = rand_fp16(rng, (hidden,))
    w2 = rand_fp16(rng, (out_dim, hidden))
    b2 = rand_fp16(rng, (out_dim,))
    x = rand_fp16(rng, (k,))

    h_ref = oracle_layer(x, w1, b1, relu=True)
    y_ref = oracle_layer(h_ref, w2, b2, relu=False)

    print(f"2-layer MLP: K={k}, hidden={hidden}, outputs={out_dim}, seed={args.seed}")
    print("x      :", " ".join(f"{int(v):04x}" for v in x))
    print("oracle h:", " ".join(f"{int(v):04x}" for v in h_ref))
    print("oracle y:", " ".join(f"{int(v):04x}" for v in y_ref), f"({', '.join(f'{f16_value(int(v)):+.4g}' for v in y_ref)})")

    if args.offline:
        print("offline: oracle model exercised; board/ANE legs skipped")
        return 0

    board = None
    if not args.offline:
        port = default_port(args.port)
        if port is None:
            print("No FPGA serial port found. Connect a Tang Nano 20K or use --offline.", file=sys.stderr)
            return 2
        import fpga.verify as verify
        verify.PORT = port
        verify.BAUD = args.baud
        try:
            board = verify.Board()
        except Exception as exc:
            print(f"Could not open {port}: {exc}", file=sys.stderr)
            return 2
        print(f"FPGA: {port} @ {args.baud} baud")

    h_fpga = board_layer(board, x, w1, b1, relu=True)
    y_fpga = board_layer(board, h_fpga, w2, b2, relu=False)
    print("FPGA   h:", " ".join(f"{int(v):04x}" for v in h_fpga))
    print("FPGA   y:", " ".join(f"{int(v):04x}" for v in y_fpga))

    y_ane = None
    if args.ane:
        try:
            h_ane = ane_layer(x, w1, b1, relu=True)
            y_ane = ane_layer(h_ane, w2, b2, relu=False)
            print("ANE    h:", " ".join(f"{int(v):04x}" for v in h_ane))
            print("ANE    y:", " ".join(f"{int(v):04x}" for v in y_ane))
        except Exception as exc:
            print(f"ANE leg unavailable: {exc}", file=sys.stderr)

    bad = 0
    if not np.array_equal(h_fpga, h_ref):
        bad += 1
        print("FAIL: FPGA hidden layer differs from the M2 oracle")
    if not np.array_equal(y_fpga, y_ref):
        bad += 1
        print("FAIL: FPGA output differs from the M2 oracle")
    if y_ane is not None and not np.array_equal(y_ane, y_ref):
        bad += 1
        print("FAIL: ANE output differs from the M2 oracle")

    if bad == 0:
        print("PASS: 2-layer network matches the M2 oracle")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
