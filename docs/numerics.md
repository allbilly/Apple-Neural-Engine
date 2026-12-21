# ANE-Inspired Numerics Specification (`docs/numerics.md`)

Select by operation. Base M1 FreeANE linear uses the fixed-point profile in
`rtl/core/` ([Asahi replay](freeane.md)). The paper-derived `rtl/m1/` is
an experimental reduction candidate. Native reduction on base M1 remains unverified.

- **`oracle/m2_mac.py` — measured on Apple M2 (h14g).** Replayed bit-exact against every vector in `silicon/vectors/` by `oracle/test_silicon_m2.py` (~221k outputs: probes, 196k K=1 products, random matmuls K=2..16384, five convolutions). This is the target.
- **`oracle/ane_numerics.py` — the paper's M1 (H13) model.** It matches 24/50 of the M2 probes. The current `rtl/core/` implements the measured M2 model; the restored M1 RTL lives in `rtl/m1/` and is used by the XC7K480T M1 bitstream (`docs/m1_bitstream_plan.md`).

Paper reference: Spencer H. Bryngelson, *Apple Neural Engine: Architecture, Programming, and Performance* (arXiv:2606.22283v1, Ch. 3 & Ch. 20).

## 0. Measured M2 MAC (`oracle/m2_mac.py`)

| Stage | Behavior (M2, measured) |
| :--- | :--- |
| Product | Exact fp16 x fp16 product. NaN input acts as +Inf, `0 * Inf -> +0`. Denormal inputs are **kept**. |
| Product drop | If `Ea + Eb < -16` (denormals count as -14) the product is **dropped to 0** (alignment shift > 20). |
| Product rounding | Otherwise rounded to a multiple of **2^-16**, ties **away from zero**. |
| Accumulator | Exact fixed-point sum: sign + 31 bits, LSB 2^-16. No 4-lane tile rounding is visible. |
| Overflow | A running sum with `\|sum\| >= 2^15` sticks at ±Inf (no wrap). Index order matched every order probe. |
| Output | fixed point -> fp16, ties **away from zero** (`2048+1 -> 2050`, `2052+1 -> 2054`); fp16 denormal outputs kept. |

NaN: acts as ±Inf **with its own sign** (the paper's M1 rule "NaN -> +Inf" is wrong on M2); `-NaN + Inf -> +0`.

### Epilogue (`oracle/m2_epilogue.py`, measured)

| Op | Behavior (M2, measured) |
| :--- | :--- |
| Bias | Rounded to the **2^-16 grid** (ties away) and added **inside** the fixed-point accumulator **before the products** (accumulator starts at the bias; matters for overflow), then one fp16 conversion. fp32 biases are rounded to fp16 first. |
| Scale (`* s`) | Separate fp16 multiply **after** the conversion, ties away from zero; a zero result is +0. |
| ReLU | On the fp16 output. |
| Activations | Fused after a matmul == the standalone op's table, for all 65,536 inputs (relu, sigmoid, tanh, exp, gelu, silu, softplus, erf). Tables are measured (`silicon/vectors/act_*.npz`) and replayed exactly in RTL (`rtl/core/m2_activation_table.sv`, `make test-m2-activation`); there is no closed-form model. gelu(0) = -0.000754 (paper M1: -0.000543); sigmoid flat below -9.93; exp -> Inf above 11.09. |

Also measured: bias + scale = bias in accumulator, convert, then scale; overflow followed by an opposite-sign Inf gives +0. Not measured yet: a closed-form model of the activation tables (tried and rejected: uniform 33-knot PWL, ~40 ulp; tanh-based sigmoid; bit-segmented tables fit tanh to ~0.75 ulp only). Reproduce with `.venv/bin/python silicon/probe_m2.py`, `probe_m2_step2.py`, `probe_m2_denorm.py`, `probe_m2_epilogue.py`, `probe_m2_epilogue2.py` (needs `pip install aneforge` in `.venv`).

## The paper's M1 model (`oracle/ane_numerics.py`; restored by `docs/m1_bitstream_plan.md`)

---

## 1. End-to-End Datapath Rules

| Stage | Behavior | Paper Ref | Oracle / RTL Module |
| :--- | :--- | :--- | :--- |
| **Input Unpack** | `NaN -> +Inf (0x7C00)`. Denormals flushed to `+0.0` when `op_is_mac=1` (preserved when `op_is_mac=0`). Weight decode: dense fp16, int4 LUT, sparse mask. | §3.6, §7.2 | `b1_unpack_oracle.py` / `ane_fp16_unpack.sv` |
| **Multiplier** | `fp16 x fp16` with round-half-to-even. Subnormal products flushed to `±0.0`. `0 * Inf -> +0.0`. | §3.1, §3.6 | `ane_fp16_mul` / `ane_fp16_multiplier.sv` |
| **Radix-4 Tile** | 4 lanes reduced **left-to-right** (`((l0 + l1) + l2) + l3`), **12-bit significand** (1 implicit + 11 frac), fixed 12-bit alignment window (shifts >= 12 bits truncate to 0), round-half-to-even. | §3.2, §20.3 | `ane_tile4` / `ane_radix4_mac_tile.sv` |
| **Wide Accumulator** | `fp32`-class running sum (24-bit significand, 8-bit exponent) of tile outputs. `Inf - Inf -> +0.0`. | §3.2, §3.6 | `ane_fp_add(..., 24)` / `ane_wide_accum.sv` |
| **Output Round** | `fp32 -> fp16` round-half-to-even, with MAC saturation ceiling: `|val| >= 2^15 (32768) -> ±Inf`. | §3.6, §3.7 | `fpval_to_fp16_bits(..., ceiling_exp=15)` / `ane_out_round.sv` |
| **Post (GOC)** | Per-channel `fp16 * scale + bias`, optional ReLU. | §3.1, §20.8 | `ane_epilogue_goc_oracle` (b5) / `ane_epilogue_goc.sv` |

---

## 2. Phase 1 Investigation: Resolving the Radix-4 Tile Structure

The paper's Table 3.1 and §20.3 report two key cancellation/precision signatures:
1. `[B, -B, 1.0] * 16` (48 elements = 12 tiles of 4) and `[B, 1.0, -B] * 16`:
   - `16.0` for `B in {1024, 3000, 4090}`
   - `4.0` for `B in {4096, 8000, 16000, 30000}`
2. `[4096.0] + [1.0] * 1024 -> 5116.0` (§3.2).

Sweeping tile reduction topology and internal significand width in `oracle/ane_numerics.py` shows why a naive fp16 tree fails:

| Order | Sig Bits | Alignment | `[B, -B, 1]*16` (`1024..30000`) | `[B, 1, -B]*16` at `B=4096` | `[4096] + [1]*1024` | Matches Paper? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `tree` | 11 | exact | `16, 0, 32, 0, 0, 0, 0` | `0` | `5116` | No (0 survivors at `B>=4096`) |
| `tree` | 12 | exact | `16, 16, 16, 8, 0, 0, 0` | `—` | `5120` | No (0 survivors at `B>=8000`) |
| `ltr` | 11 | exact | `16, 4, 28, 4, 4, 4, 4` | `—` | `5116` | No (drops ones at `B=3000, 4090`) |
| `ltr` | 12 | exact | `16, 16, 16, 8, 4, 4, 4` | `12` | `5116` | Close, but `B=4096` gives `8`/`12` instead of `4` |
| **`ltr`** | **12** | **12-bit fixed** | **`16, 16, 16, 4, 4, 4, 4`** | **`4`** | **`5116`** | **Yes — 100% match** |

### Why `ltr` + 12-bit fixed alignment matches every probe
- At `B = 4090` (`exp = 11`), `exp_diff = 11`, so `1.0` lands in the 12th bit (LSB) of the 12-bit alignment register for both `+4090 + 1` and `-4090 + 1` — all 16 ones survive.
- At `B = 4096` (`exp = 12`), `exp_diff = 12`, so `1.0` shifts past the 12-bit alignment window (`>> 12 == 0`) for both `+4096 + 1` and `-4096 + 1`. Only the 4 tiles where `+B` and `-B` cancel *before* encountering the trailing `1` retain `1.0`, leaving a flat floor of `4.0` for all `B >= 4096` regardless of `[B, -B, 1]` vs `[B, 1, -B]`.
- In `[4096] + [1]*1024`, Tile 0 (`[4096, 1, 1, 1]`) drops all three `1`s to `4096`, and the remaining 1021 ones sum in the fp32 accumulator to `5117`, which rounds-half-to-even at fp16 spacing 4 to `5116.0`.

