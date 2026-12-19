Base M1 (`apple,t8103`) result for [issue #2](https://github.com/123-code/Apple-Neural-Engine/issues/2):
I used Asahi Linux and FreeANE's four-task linear command through
`/dev/accel/accel0`, without Core ML. I ran three rows against 192 identical
all-ones output channels, with zero padding to K=1056. All channels agreed:

| Input | Matmul |
|---|---:|
| `[4096] + [1]*1024` | 5120 |
| `[4096,-4096,1]*16` | 16 |
| `[4096,1,-4096]*16` | 16 |

This independently confirms the matmul side of the M1 Max observation on
base M1. I have no native base-M1 `reduce_sum` measurement.

One caveat about extrapolating the fixed-point oracle: with raw FP16 data
and scaling disabled, `[-16384,-16384,16384]` against ones returned
−16384, while the positive mirror returned +Inf. Two opposite products
of magnitude 32768 followed by a small finite term returned zero.
The signed minimum is recoverable as an intermediate sum. A single
product of that magnitude appears to have distinct overflow behavior.

Could you share `opt_probe.py`, the reduction vectors, and any H13 command
or placement traces? I’d like to check the same cases on the base M1.

If anyone with a base M1 (`apple,t8103`) already has a verified native
`reduce_sum` path, a small control would help: FP16 `[1,1,1,64]`, axis 3,
keep dimensions, first 64 ones, then `[4096] + [1]*63`. For each input,
could you share the raw input and scalar output bytes from two runs with
the destination prefilled separately with `0x55` and `0xaa`, the descriptor,
and profiler events identifying each completed ANE submission? The second
row separates two predictions (`0x6c0f` vs `0x6c10`). Small graphs may
fall back to CPU, so placement matters even when the numbers agree.
