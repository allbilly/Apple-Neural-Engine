# ANE counter trial: review package

**Status: not approved and not ready to run.** MMIO stays disabled until the
[access review](freeane-driver-scope.md#counter-access-review) is approved and
every prerequisite has a verified Linux equivalent. This page records the
exact proposed diff and the rollback plan so the trial can be reviewed once
that evidence exists. Nothing here has been applied or loaded.

## Preconditions

All must be true before a trial build is made:

- [ ] A reviewed Linux mapping covers the counter page. The T8103 macOS tree
      places it at `0x26b90c000` inside the ANE aperture at `0x26a000000`
      ([decode](../silicon/adt_ane.py)); no current Linux node maps it.
- [ ] ANE clock readiness is established. The macOS node names clock IDs
      `0x140`–`0x142` and clock gate `0x12e`; this kernel has no verified
      mapping for them.
- [ ] Firmware readiness is established or shown unnecessary. macOS loads ANE
      firmware through `RTBuddyService`; Linux has no equivalent handshake.
- [ ] Read/reset/width predictions are frozen and recorded.
- [ ] The collector commit and gate flip are reviewed together.
- [ ] The baseline module, matching kernel and rollback image are verified.

If any box is unchecked, stop: a trial would produce untrustworthy values or
hang the ANE.

## Proposed diff

Three files change; the gate stays `0` except in the approved trial commit.

`ane.h`, after the engine mapping:

```diff
 	void __iomem *engine;
+	void __iomem *perf_base;
 	void __iomem *dart0;
```

`ane_drv.c`, in `ane_platform_probe()` after the `engine` mapping:

```diff
 	ane->engine = devm_platform_ioremap_resource_byname(pdev, "engine");
 	if (IS_ERR(ane->engine)) {
 		err = PTR_ERR(ane->engine);
 		goto detach_genpd;
 	}
+	ane->perf_base = devm_platform_ioremap_resource_byname(pdev, "perf");
+	if (IS_ERR(ane->perf_base)) {
+		err = PTR_ERR(ane->perf_base);
+		goto detach_genpd;
+	}
```

`ane_tm.c`:

```diff
-#define ANE_PERF_MMIO_VERIFIED 0
+#define ANE_PERF_MMIO_VERIFIED 0   /* 1 only in the approved trial */

 static bool ane_perf_ready(void *ctx)
 {
 	struct ane_device *ane = ctx;
 
-	if (!ANE_PERF_MMIO_VERIFIED || !READ_ONCE(perf_snapshot) ||
-	    !ane->engine || ane->removed || atomic_read(&ane->wedged))
+	if (!ANE_PERF_MMIO_VERIFIED || !READ_ONCE(perf_snapshot) ||
+	    !ane->perf_base || ane->removed || atomic_read(&ane->wedged))
 		return false;
 	return pm_runtime_active(ane->dev);
 }

 static bool ane_perf_mmio_read(void *ctx, u32 offset, u64 *value)
 {
 	struct ane_device *ane = ctx;
 
-	*value = readq(ane->engine + offset);
+	*value = readq(ane->perf_base + offset);
 	return true;
 }
```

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
`0x190c0c8`. It does not overlap any current Linux resource, but the overlay
must be reviewed against the full address map first.

## Build identity

Record in the trial log, filled at build time:

- Kernel release and build ID: `uname -r`, `modinfo -F vermagic ane.ko`
- Trial source commit and `sha256sum ane.ko`
- Baseline module path, build ID and `sha256sum`
- Overlay source and `sha256sum` of the compiled DTBO
- Module parameters: `profile_submit`, `profile_events`, `perf_snapshot`,
  `perf_mask`, `poll_sleep_us`

## Load and capture

1. Stop ANE clients, confirm the device is idle and take the exclusive
   `~/ane.lock`.
2. Record the baseline: loaded build ID, parameters, power state, dmesg tail.
3. Boot or bind the reviewed overlay; confirm the `perf` resource appears.
4. Load the trial module with `profile_submit=1 profile_events=1
   perf_snapshot=0` first and confirm the driver probes without touching the
   counter page.
5. Set `perf_snapshot=1` and `perf_mask=0x3ff`. Read
   `ane_perf_pair_<device>` twice; a persistent counter repeats a nonzero
   value, a clearing counter drops to zero, and two zeros are inconclusive.
6. Run one previously qualified command. Read `ane_perf_<device>` and the
   matching `ane_tm_<device>` text. Require bit-exact output, matching IRQ
   lines and `lost=0`.
7. Repeat with recording off, then with the mask limited to one descriptor,
   to measure overhead and mask behavior.

## Abort conditions

Unload and stop immediately on: kernel oops or stall, TM wedge, DART fault,
unexpected reset or overflow status, non-monotonic or all-zero counter
readings, lost samples, output mismatch, or any value outside the frozen
predictions. Do not widen a bound or retry with a different mask to make a
run look valid.

## Rollback

1. Set `perf_snapshot=0`, then `rmmod ane`.
2. Remove the overlay (or reboot without it) and restore the baseline module.
3. Verify the loaded build ID, parameters and dmesg against the preflight
   record.
4. If the ANE is wedged, the driver retains mappings until reboot: reboot,
   do not reload.
5. Archive the trial log with the baseline comparison and state which
   preconditions, if any, failed.

## What a trial could establish

- Whether the counter page is readable at all on Linux, and with which units,
  width and reset behavior.
- Idle-pair semantics and per-descriptor mask behavior.
- Overhead and whether samples join cleanly to TM submissions.

It cannot establish DMA/compute overlap, bank conflicts or a stall reason
without synchronized busy intervals or a dependency trace.
