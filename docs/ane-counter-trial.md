# ANE counter trial: review package

**Status: not approved and not ready to run.** MMIO stays disabled until the
[access review](freeane-driver-scope.md#counter-access-review) is approved and
every prerequisite has a verified Linux equivalent. This page records the
remaining trial diff, the frozen predictions and the rollback plan so the
trial can be reviewed once that evidence exists. The driver-side `perf_base`
mapping, window translation, PM lifetime, snapshot ordering and read-only
config diagnostic are in place behind the gate; nothing here has been loaded
or enabled.

## Preconditions

See the [verification steps and test cases](t6-verification.md) for the
required evidence. The readiness ordering is fixed in driver `d001333`; the
previously prepared binary predates it and must not be loaded.

All must be true before loading a trial module:

- [ ] A reviewed Linux mapping covers the counter page. The T8103 macOS tree
      places it at `0x26b90c000` inside the ANE aperture at `0x26a000000`
      ([decode](../silicon/adt_ane.py)); no current Linux node maps it. The
      offline 16 KiB page review found no device-tree, `reserved-memory` or
      visible `/proc/iomem` conflict across `0x26b90c000`–`0x26b90ffff`.
      This host has no runtime device-tree overlay support, so the mapping is
      either a boot-time overlay or the trial-only ioremap below; the mapping
      itself still needs review and approval.
- [ ] ANE clock readiness is established. The macOS node names clock IDs
      `0x140`–`0x142` and clock gate `0x12e`; this kernel has no verified
      mapping for them.
- [ ] Firmware readiness is established or shown unnecessary. macOS loads ANE
      firmware through `RTBuddyService`; Linux has no equivalent handshake.
- [ ] Establish standalone pre-Start config access and verify the kernel-side
      readiness/PM path around the pair dump.
- [ ] The collector commit and gate flip are reviewed together.
- [ ] Freeze a v2 manifest for the exact build and ordered plans. Reserve
      independent storage for the capture receipt.
- [ ] The baseline module, matching kernel and rollback image are verified.

If any box is unchecked, stop: a trial would produce untrustworthy values or
hang the ANE.

## Remaining diff

The gate stays `0` except in an approved trial commit. The following
historical diff is incomplete: resolve config access and mapping safety
before preparing a replacement.

`ane_tm.c`:

```diff
-#define ANE_PERF_MMIO_VERIFIED 0
+#define ANE_PERF_MMIO_VERIFIED 1   /* approved trial only */
```

Already in place behind that gate: `ane->perf_base` in `ane.h`; an optional
`"perf"` platform resource, size-checked against the counter window and
mapped with `devm_ioremap_resource()` in `ane_platform_probe()`; descriptor
offsets translated from the ANE aperture into that window
(`ane_perf_window_offset()`); a runtime-PM reference held across the idle pair
reads; the per-submission end snapshot taken before the F marker so its
timestamp stays inside `[B, F]`; and a read-only `cfg ANE_PERF_CONFIG` line in
the pair dump. With no `"perf"` resource the collector stays inert, and it
never falls back to the 144 KiB engine mapping.

Trial device-tree overlay (platform side, not this repository):

```dts
/ {
	fragment@5 {
		target-path = "/soc/ane@26a000000";
		__overlay__ {
			reg = <0x2 0x6bc04000 0x0 0x24000>,
			      <0x2 0x6b800000 0x0 0x4000>,
			      <0x2 0x6b810000 0x0 0x4000>,
			      <0x2 0x6b820000 0x0 0x4000>,
			      <0x2 0x6b90c000 0x0 0x1000>;
			reg-names = "engine", "dart0", "dart1",
				    "dart2", "perf";
		};
	};
};
```

The `perf` page covers config `0x190c000` and every descriptor through
`0x190c0c8`. It does not overlap any current Linux resource.

Offline page review (2026-12-23): every decodable `reg` range in the live
`dtc -I fs -O dts` dump (including `reserved-memory`) was checked and none
intersects the full 16 KiB page `0x26b90c000`–`0x26b90ffff`. The nearest
mappings are DART0–2 at `0x26b800000`, `0x26b810000` and `0x26b820000`, and
`engine` at `0x26bc04000`–`0x26bc27fff`; visible `/proc/iomem` names confirm
only the `26b800000.iommu` and `26bc04000.ane` resources. `ane_platform_probe()`
requires the exact T8103 start `0x26b90c000`, size at least `0x1000`, page
alignment and no overlap with `engine`, then reserves the resource with
`devm_ioremap_resource()`. Access is translated through
`ane_perf_window_offset()`, which keeps every read inside the 4 KiB window
`0x26b90c000`–`0x26b90cfff`. The reviewed overlay maps only `0x1000` bytes,
not the whole 16 KiB page. Kernel runtime-PM, removal and concurrent
teardown paths are reviewed statically but remain to be tested on hardware.

### Trial-only ioremap fallback

**Rejected as written.** The fallback below bypasses resource validation
and reservation. A replacement must check the exact T8103 address, exclude
conflicts across the full 16 KiB page and limit access to the 4 KiB window.
This host has no `device-tree` configfs overlay, and `ane_dt`
cannot be unloaded, so a boot-time overlay costs another reboot with a
modified `ane_dt`. The alternative is a compile-time fallback in the trial
build:

```diff
--- a/ane_tm.c
+++ b/ane_tm.c
@@
-#define ANE_PERF_MMIO_VERIFIED 0
+#define ANE_PERF_MMIO_VERIFIED 1   /* approved trial only */
--- a/ane_drv.c
+++ b/ane_drv.c
@@
 		dev_info(dev, "perf counter window: %pR\n", res);
 	}
+#ifdef ANE_PERF_TRIAL_IOREMAP
+	else {
+		/* Trial only: no Linux node covers the counter page. The
+		 * physical address comes from the macOS ADT decode and is a
+		 * compile-time constant, never a module parameter. */
+		ane->perf_base = devm_ioremap(dev, ANE_PERF_TRIAL_IOREMAP,
+					     ANE_PERF_WINDOW_SIZE);
+		if (!ane->perf_base) {
+			err = -ENOMEM;
+			goto detach_genpd;
+		}
+		dev_info(dev, "perf counter window: trial ioremap %#lx\n",
+			 (unsigned long)ANE_PERF_TRIAL_IOREMAP);
+	}
+#endif
```

The rejected build used `KCFLAGS=-DANE_PERF_TRIAL_IOREMAP=0x26b90c000` and
the gate flipped. The address is the ADT-decoded counter page, not a runtime
parameter. A 7.3.8+ build from `eb44896` plus this diff compiled without
warnings (sha256
`fcf3a736b75d4202e56a8907e48f70631c71dce2b0ce5a58f03123c2c2ca7021`) but has
not been loaded. **Do not load this build:** it predates `d001333`, which
moved readiness ahead of every read and the config read into the checked pair
path. Rebuild from the current driver before any trial. The current `readq()`
matches Apple's descriptor reads and the width of its post-write
[config readback](freeane-driver-scope.md#counter-access-review).
Standalone pre-Start access remains unverified. A runtime-PM
reference alone cannot establish clock readiness.

## Frozen predictions

Recorded before any counter data. A miss is reported, never widened.

- **Pair semantics.** On a powered block, each descriptor is either
  `persistent` (two equal nonzero reads), `clears` (nonzero then zero) or
  free-running (the parser's `changed` with a larger second read). A nonzero
  read that decreases, or a zero first read followed by a nonzero second, is
  a miss and aborts.
  Two zeros are inconclusive. A second pair must repeat equal increments for
  a free-running counter before it is treated as cumulative.
- **Config.** Apple's Start writes `0x00000fff00000fff` and Stop writes
  `0x0000000000000fff`: the low `0xfff` bits are set in both, so they are not
  evidence of enablement. Only bits 32-43 differ and are the activation
  candidates; their meaning is unverified. If every counter reads zero and
  the high bits are clear, stop: the counters are not running. If the high
  bits are set but every counter is zero, suspect clock or firmware gating
  and stop. A nonzero counter with the high bits clear refutes the
  config-gates-counting assumption and is reported, not interpreted.
- **Clear-on-read counters.** If a counter clears on read, end-minus-start is
  not a workload delta: each read consumes the value. Only paired interval
  reads whose deltas are summed are interpretable, and an interval's first
  read captures residual idle value. Persistent and free-running counters use
  ordinary end-minus-start.
- **DMA volume.** After unit calibration, a 64 MiB FP16 projection that
  streams its weights once predicts at least 64 MiB of DMA read traffic;
  72 MiB predicts at least 72 MiB. In macOS's 64-byte beats that is
  1,048,576 and 1,179,648 raw. Less rejects weight streaming by DMA; more
  indicates re-fetch or other traffic.
- **Proportional vs re-fetch.** With identical inputs, the weight increment
  predicts `read(W) - read(B)` about 8 MiB once calibrated. A larger
  difference supports re-fetch; a flat difference rejects both.
- **Split recovery.** If recovery is per tile, `read(S)` is much closer to
  `read(B)` than to `read(W)`. `read(S)` near `read(W)` means the excess
  traffic persists across the split.
- **Rate.** Nominal cycles grow with the final TM interval across cases. A
  2.3x longer interval with flat nominal cycles rejects the clock-rate
  explanation.
- **Compute.** Compute cycles are MAC-proportional: equal at matched MACs
  (C vs W), and `compute(W)` about 12.5% above `compute(B)` because W has
  12.5% more MACs. A value that tracks time instead of MACs points to stalls.
- **Footprint controls.** L2 throttle grows with the weight footprint, so
  `L2(C)` is near `L2(B)` (both 64 MiB) if capacity pressure drives it, and
  near `L2(W)` if MACs do. Input stall grows with the 72 MiB footprint; flat
  rejects weight starvation.
- **Idle control.** With no submission, DMA, L2 and stall counters do not
  increase between two reads. Cycle counters may tick; that alone does not
  make them workload counters.

Per-descriptor Batch E predictions stay in the
[measurement matrix](freeane-driver-scope.md#counter-measurement-matrix).

### Review before interpreting results

Keep the predictions above for scoring. Record any replacement model separately
before capture. Three limits affect interpretation:

- A split still transfers both tiles. Compare `read(S)` to the sum of separate
  64 and 8 MiB controls. If W streams once, S and W can have similar totals
  without any re-fetch. Test whether **excess** traffic disappears.
- Flat cycles over a longer interval can mean a lower effective rate. Establish
  what nominal cycles count and match the timing and counter windows before
  making a clock claim. A submission snapshot spans more than the final TM
  interval.
- Two idle zeros cannot distinguish inactivity from a disabled block. Stop
  on an all-zero dump and report it as inconclusive. For a verified clearing
  counter, discard the initial residual and sum the end reads of disjoint
  intervals; ignore the parser's arithmetic `delta`.

## Activation

Reading the config register is in scope; writing it is not. Apple's Start
and Stop program `0x190c000` with values that differ only in bits 32-43, but
no Linux sequence for those writes is validated (ordering, required power
state and interaction with Stop are open). Begin with `perf_mask=0`, which
reads only the config register: the smallest possible first MMIO exposure.
If the high bits are clear, or counters stay zero with them set, stop and
return to offline analysis. Adding a config write needs a new access review,
not a trial parameter.

## Build identity

Current host state (verified 2026-12-23, after the 2026-12-21 wedge-clearing
reboot and DKMS reinstall):

- Kernel `7.3.8+`; `getconf PAGESIZE` reports `16384`. Headers for 7.3.8+
  are installed and the collector builds. Both installed modules report
  `vermagic` `7.3.8+ SMP preempt mod_unload aarch64`.
- Installed baseline `/lib/modules/7.3.8+/extra/ane.ko`, sha256
  `d14cb61575b198ed4d792c08710e92aacb081407f5dae0b5fb0583e8061bcde2`;
  loaded Build ID `496a59e707d68e1bb6477d6da46b3610cf00cff8`. The DKMS copy
  `/var/lib/dkms/ane/0.1.0/7.3.8+/aarch64/module/ane.ko` is identical, and
  `/usr/src/ane-0.1.0` matches driver commit `dd44056`. A clean build from
  `dd44056` against 7.3.8+ reproduces the same Build IDs for both `ane.ko`
  and `ane_dt.ko` (`f9b3e6506a2cf7667ced0de82c4c1ebf345f0b99`). The older
  `c9eb5059…`/`cd09b7fd…` pin is historical; it remains only in the spent
  trial record and retired `silicon/t6_once.py`, which must not be rerun.
- The loaded baseline exposes `map_wc`, `perf_mask`, `perf_snapshot`,
  `poll_sleep_us`, `profile_events`, `profile_last`, `profile_submit` and
  `stats`. `perf_mask`, `perf_snapshot` and `profile_events` are mode `0600`
  and unreadable as non-root. The installed source has
  `ANE_PERF_MMIO_VERIFIED=0`, so it cannot collect H13 counters.
- `sudo` requires a password; no trial module has been loaded. The power
  control is `auto`; confirm the ANE is idle under the exclusive `~/ane.lock`
  before any trial instead of assuming it is suspended.
- The earlier post-reboot ANE hardware smoke test passed; no hardware test
  was run for this offline review.

Record in the trial log, filled at build time:

- Kernel release and build ID: `uname -r`, `modinfo -F vermagic ane.ko`
- Trial source commit and `sha256sum ane.ko`
- Baseline module path, build ID and `sha256sum`
- Overlay source and `sha256sum` of the compiled DTBO
- Module parameters: `stats`, `profile_submit`, `profile_events`, `perf_snapshot`,
  `perf_mask`, `poll_sleep_us`, plus baseline extras `map_wc` and read-only
  `profile_last`

## Load and capture

1. Stop ANE clients, confirm the device is idle and take the exclusive
   `~/ane.lock`.
2. Record the baseline: loaded build ID, parameters, power state, dmesg tail.
3. Confirm the reviewed overlay's `perf` resource or the reviewed fallback.
   Load the approved replacement with `stats=1 profile_submit=1 profile_events=1
   poll_sleep_us=1 perf_snapshot=0 perf_mask=0`. Keep clients stopped.
4. Confirm that dmesg shows `perf counter window: [mem 0x26b90c000-0x26b90cfff]`
   (or the trial ioremap message with that address). Any other range means
   the mapping is wrong: unload without reading counters.
5. Verify `perf_mask=0` before enabling `perf_snapshot`. Save a separate
   config-only dump of `ane_perf_pair_<device>`; a stalled descriptor read
   can prevent the entire debugfs response from returning. Stop on missing
   or unexpected config, including clear bits 32–43. Only after the config
   passes review, set `perf_mask=0x3ff` and read the pair twice. Record each
   verdict and increment. Stop on an aborted verdict or all-zero counters.
6. Run one previously qualified command. Read `ane_perf_<device>` and the
   matching `ane_tm_<device>` text. Require bit-exact output, matching IRQ
   lines, `lost=0` and every sample timestamp inside its `[B, F]` marker.
7. Repeat with recording off, then with the mask limited to one descriptor,
   to measure overhead and mask behavior.

## Abort conditions

Stop immediately on: kernel oops or stall, TM wedge, DART fault,
unexpected reset or overflow status, a pair verdict that is neither
persistent, clearing nor free-running, a decreasing nonzero counter, all-zero
readings across the block, a `perf counter window` range other
than the counter block, lost samples, output mismatch, or any value outside
the frozen predictions. Do not widen a bound, write the config register or
retry with a different mask to make a run look valid.

## Rollback

If wedged, reboot into the baseline without attempting unload or reload.
The driver retains mappings until reboot. Otherwise:

1. Set `perf_snapshot=0`, then `rmmod ane`.
2. Remove the overlay (or reboot without it) and restore the baseline module.
3. Verify the loaded build ID, parameters and dmesg against the preflight
   record.
4. Archive the trial log with the baseline comparison and state which
   preconditions, if any, failed.

## What a trial could establish

- Whether the counter page is readable at all on Linux, and with which units,
  width and reset behavior.
- The config register's enable state, and whether counters run without
  Apple's Start write.
- Idle-pair semantics and per-descriptor mask behavior.
- Overhead and whether samples join cleanly to TM submissions.

It cannot establish DMA/compute overlap, bank conflicts or a stall reason
without synchronized busy intervals or a dependency trace.
