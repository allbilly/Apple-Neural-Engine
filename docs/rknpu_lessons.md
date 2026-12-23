# rknpu-fpga lessons adopted

Reference: `~/rknpu-fpga` (read-only).  Only engineering practices are adopted;
RK3588 command encoding, tensor layout and arithmetic remain independent.

| Lesson | Disposition | Evidence |
|---|---|---|
| Execute the original command stream | Deferred: no ANE pipeline to execute on | `silicon/ane_task.py` decodes H13 task descriptors documented by `allbilly/ane` (`oracle/test_ane_task.py`); this FPGA is not a native ANE, so native command execution is not claimed and native descriptors never reach the local replay decoder |
| Strictly reject unsupported features | Adopted for M1 | `rtl/m1/mac_engine.sv` sticky `cfg_error`; DMA faults require bus reset |
| Verify complete physical output buffers | Simulation and YPCB | `sim/m1/tb_dma.sv` compares 256 bytes including padding and guards; the `ypcb_dma` board run checked the whole physical surface (committed 4, surface sha256 `d068a507…`). FreeANE bulk readback on the YPCB compares every logical result word against the captured expectation. |
| Real DMA and memory subsystem | Simulation and YPCB | `rtl/dma/m1_dma.sv` single-outstanding 512-bit master with independent AW/W, response checks, window-alias rejection and reset-during-stall tests; `rtl/dma/axi_native.sv` and `axi_native_cdc.sv` add LiteDRAM native ports with partial-write read-modify-write, checked by `sim/m1/tb_axi_native*.sv`. `ypcb_dma` ran a two-dot batch on the XC7K480T over JTAG with status=2 and committed=4. |
| Move beyond BRAM workloads | External DDR3 brought up on YPCB | `ypcb_ddr` instantiates the openTPU YPCB LiteDRAM core (both channels, 512-bit native ports, ECC, BIST, self-calibration). Both channels calibrate at power-up; channel 1 passes 8192- and 65536-beat BIST clean, while channel 0 shows marginal DQ lane 6 at larger sizes (measured with and without the CSR clock crossing, so not explained by it). Host-triggered recalibration is unreliable; power-up calibration is the reliable path. ANE workloads still replay from BRAM. |
| Optimize FPGA transport | Measured on YPCB | One VIO refresh reads all probes. Full-corpus JTAG replay measured 1772 s cold / 1886 s warm; per-transaction hw_server overhead dominates at a 6 MHz DLC10 clock, and reusing one `hw_axi` transaction measured slower (10m14s vs 8m10s for one tile). A burst AXI4 front end (`rtl/freeane/bulk_axi4.sv`) measured 12m35s at queue depth 1 and 7m30s at the maximum depth 16 for the same tile: queueing helps about 9% over single words, but the per-beat mailbox cost dominates. |
| Validate complete applications | Captured corpus verified on YPCB | The seven-tile FreeANE corpus replayed over JTAG with all 534 outputs matching the Verilator baseline, paired with the Verilator timing report (`build/jtag-hw.json`). A full-model application replay is not claimed. |
| Four-state simulation | Adopted | `make -C fpga ypcb-m1-check` runs Icarus tests for the board wrapper and config rejection |
| Separate completion from correctness | Adopted | `done`, sticky `pass`, `last_result` and `test_idx` are checked separately; `cfg_error` clears `pass` |
| Bind evidence to exact configurations | Adopted | Bitstream/probe hashes, JTAG target, device, part and probe values in `qualification.json` |

## M1 DMA simulation interface

Submit a 64-byte aligned address below 16 MiB with a one-cycle `start`
while idle. Each 64-byte little-endian record holds eight initial fields:
magic `0x31454e41`, X address, W address, destination address, count of
32-element lines (all u32), gain and bias (fp16), then flags (u32:
bit 0 ReLU, bit 1 continue at the next record). All remaining bits must
be zero. X and W start at aligned offsets 0 through `0xffe000` in the
16 MiB windows at `0x01000000` and `0x02000000`. Destination is an even
address in the next window. Each dot updates just two strobed bytes.
The host owns all buffers until completion and can reuse weights by address.
This is a local ABI. Never submit native Apple descriptors to this decoder.

`committed` counts OKAY write responses. `done` means the final response
arrived successfully. Read back and compare the allocation separately.
Earlier writes may persist after a later failure. Reset both sides of
the bus on fault or timeout. No watchdog or bus bridge is included.

## Deliberate boundaries

- Do not import RK arithmetic, layouts or register maps to make ANE results
  easier to compare.  They model different hardware.
- Do not claim PCIe or full-application maturity for the M1 image.  Its
  verified scope on the YPCB is the 12.5 MHz VIO smoke test, the M1 DMA board
  batches (ones/negative/cancel) and external DDR3 bring-up with its measured
  marginal lane; a full-model application replay is not claimed.
- The M1 expected words live in the board wrapper.  That regression catches
  wiring and integration errors, not numerical-model errors; keep the
  independent oracle tests in `sim/m1` and `oracle/` for that.

## Running the adopted checks

```bash
make -C fpga ypcb-m1-check
.venv/bin/python -m pytest -q oracle/test_bulk_axi.py oracle/test_bulk_replay.py
make -C fpga ypcb-m1-read        # requires the DLC10/YPCB
make -C fpga ypcb-bulk-check     # burst/board wiring, simulation
make -C fpga ypcb-dma-check      # M1 DMA board integration, simulation
make -C fpga ypcb-ddr-check      # LiteDRAM selfcal + BIST, requires ypcb_ddr image
```
