# YPCB ANE smoke test

The ANE bitstream in `fpga/impl/ane.fs` targets a **Gowin GW2A-18C** Tang Nano
20K.  A Xilinx **DLC10** cable (Xilinx Platform Cable USB II) cannot program it;
the DLC10 JTAG chain on this host contains an **XC7K480T** YPCB, not a Gowin
device.

This directory keeps a small Xilinx port of the same `rtl/core` ANE engine so
the hardware that is actually connected can still be exercised:

- `ypcb_ane_smoke.sv` — nine 4-lane dot products through `mac_engine`
- `ypcb_ane_smoke.xdc` — YPCB 50 MHz clock (`AA28`) and LEDs
- `build.tcl` — Vivado project, VIO probes, bitstream and `.ltx`
- `program_read.tcl` — program over DLC10 and read the VIO result

## Run

```bash
# Build (Vivado 2026.1, part xc7k480tffg1156-2)
make -C fpga ypcb-smoke

# Program and read pass/result over JTAG
make -C fpga ypcb-smoke-read
```

Expected output:

```text
PROBE done = 1
PROBE last_result = c900
PROBE pass = 1
PROBE test_idx = 9
HARDWARE PASS: 9/9 ANE vectors matched on xc7k480t_0
```

`last_result = 0xC900` is `-10.0`, the last test's expected value.  `pass=1`
means all nine tests matched: positive products, scaling, bias, negative
values, accumulator overflow, bias-first overflow, ReLU, and negative gain.

## Why not the Gowin bitstream?

`fpga/impl/ane.fs` is a GW2A bitstream.  The DLC10 is a Xilinx cable, and
Vivado identifies the attached device as `xc7k480t_0`.  There is no Tang Nano
20K on the USB bus and no Gowin programmer on this host, so the Gowin `.fs`
itself cannot be loaded here.  The YPCB test uses the same RTL and validates
the ANE arithmetic on real hardware.
