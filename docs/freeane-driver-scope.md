# FreeANE and the M1 kernel driver

**Decision: use existing drivers for validated workloads.** Hosted CI runs
the numerical oracle, Verilator and GGML on ordinary Linux. It needs no
ANE device, kernel module or driver build. The base M1 supplies reference
measurements that the simulators can replay.

## Why we investigated the driver

Two questions arose during hardware validation:

1. **What does submission time measure?** The Asahi submission ioctl
   blocks until the driver finishes waiting for the engine and handling
   events. Timing that call gives an aggregate. Separating enqueue, push,
   wait, event handling and release requires instrumentation. The installed
   module lacked the profiling interface available in a separate local build.
2. **Could we run newly compiled H13 reductions and activations?**
   The installed driver reported DRM `0.0.0`; the reviewed Aurora runtime
   used ABI 1 on M1. The request layouts matched, but the reviewed local
   source lacked several descriptor bounds checks, matching completion
   events and per-job DMA isolation. The available M1 execution records
   covered add and matvec. They did not establish that these new commands
   would execute safely or produce correct results.

## Apple width-64 offline review

The [reviewer](../silicon/h13_sum64_review.py) pins the Apple sum from
[run 50530535184](freeane.md#batch-input-packing-and-stage-extraction),
the local parser and six source files from standalone `~/ane_driver`
revision `167f90a`. This review applies to source, not a loaded binary.
After verifying and extracting that artifact, run:

```sh
export H13_REVIEW_ROOT="$extracted"
python3 -m silicon.h13_sum64_review "$H13_REVIEW_ROOT/bundles/reduce_probe_sum_ax3_1x1x1x64"
.venv/bin/python -m pytest -q oracle/test_h13_sum64_review.py
```

The HWX SHA-256 is `9f8d514c00bc8040e97e4bd75487318a98c067a66a6e38001728ff2708ab288f`.
The single 504-byte descriptor terminates with no next pointer. The pinned
Asahi parser and the packet decoder agree on every register. The Apple
header selects input BAR 4 and output BAR 5. The 128-byte read and
64-byte destination row agree with the callback and fit separate 16 KiB
segments. Only two output bytes represent the sum. The existing compact
training loader rejects that stride. The Linux ANEC package has different
selectors and cannot stand in for this image.

The training loader's BAR relocation leaves this task unchanged. Its
bootstrap changes only the NID byte to `0x40`. The 32 KiB command image
includes a zero 16 KiB constant section at offset 512, separately copied
to BAR 2. With no coefficients, the loader requests 32,769 command bytes.
On this 16 KiB page system GEM rounds to 49,152 bytes, leaving synthesized
BAR 1 at offset 32,768 inside the allocation. The host test compiles the
actual `ane_check_sizes` predicate: this envelope passes; a 32 KiB command
allocation, a 503-byte bootstrap or a 503-byte task each fail.

**Admission remains closed.** The following checks require separate evidence:

| Reviewed standalone source | Remaining requirement |
|---|---|
| `ane_submit.h:6–19`, `ane_drv.c:251–287` check the request envelope and look up buffer handles. | Bind the reviewed command, bootstrap, constants and distinct buffers to the executing job; prevent mutation during execution. |
| `ane_drv.c:57–137,201–214` maps BO pages read/write in a device domain and unmaps at object destruction. | Demonstrate per-job DMA containment and fault handling. Port sizes alone cannot prove confinement. |
| `ane_tm.c:156–219` polls idle for up to one second and drains IRQ records without validating their identity. | Match a terminal event to the submitted job and distinguish stale events and faults. |
| `ane_tm.c:211–231`, `ane_drv.c:293–305` clear queue status and release request references after the wait, including timeout. | Demonstrate quiescence or reset before releasing DMA mappings or accepting another job, including failed recovery. |

The host checks do not open a device, build a kernel module, establish
hardware placement or modify any qualification allowlist.

## Standalone guard host tests

Standalone `~/ane_driver` commit `adcc01a` adds a kernel-buildable
transaction guard separate from the six reviewed files above. After
checking the run `50530535184` ZIP digest:

```sh
ANE_T2_HWX="$extracted/bundles/reduce_probe_sum_ax3_1x1x1x64/0.hwx" make -C ~/ane_driver test
```

The mock backend passed the exact task and bootstrap, nine payload
mutations, DMA bounds and alias checks, rejected stale and duplicate
events, retained mappings on timeout and blocked reuse after retirement.
Faults during teardown and failed reset verification retained ownership.
The host guard also passed AddressSanitizer and UndefinedBehaviorSanitizer.
An isolated `7.3.8+` compile linked `ane_guard_begin`, `ane_guard_poll`
and `ane_guard_retire`; no module was installed or loaded.

There is no live guard backend. The existing ioctl still uses the
original shared DMA and idle polling path. Require independently verified
private staging, DART permissions, timestamp freshness, queue and fault
semantics, reset evidence and resource retention across power and removal
events before hardware admission. The event rule in the mock backend
is a hypothesis. Keep the ANEC allowlist empty.

Standalone `~/ane_driver` commit `44fe13a` adds the detached
private-buffer DMA backend (`ane_private.c`, `ane_private.h`,
`tests/private.c`). All host tests and AddressSanitizer /
UndefinedBehaviorSanitizer runs passed against the pinned T2 HWX fixture:
allocation, granule, shared-domain and payload-tamper rejections,
distinct domains with unmapped guard pages, all seven reverse map
rollbacks on `-ECANCELED`, permanent quarantine retention on partial map,
short unmap or timeout, and pinned T2 staging. An isolated DKMS-staged
`7.3.8+` build linked `ane_private_stage`, `ane_private_discard` and
`ane_guard_validate` alongside the guard symbols without installing or
loading a module. In-kernel `verify_private` intentionally returns
`-EOPNOTSUPP`; the running kernel remains `7.1.13+` while
`/home/asahi/linux` provides `7.3.8+`.

The pre-capture scope restriction limited driver work to T2 admission.
The ANEC allowlist remains empty.

## Fairydust `7.1.13+` live backend (`~/ane_driver` `92f1005`)

After restoring the Fairydust `7.1.13+` build tree in `~/linux`
(`ce9f2eba72c0`, preserving USB-C monitor support), `~/ane_driver`
commit `dcb5b44` ported `omacom/linux-aurora` (`aurora-7.3.0-6`)
per-job DART confinement (`ane_dart_confine`), explicit `dart1`/`dart2`
TLB flushes (`ane_dart_invalidate_all`), latch-first DART fault
containment with zeroed scratch-page draining, two-line terminal
completion matching (`0x05000000 | (nid << 16) | (td_count - 1)`), and
fail-closed wedge retention. Commit `92f1005` logs once and W1C-clears
only unmanaged `dart1`/`dart2` stream-15 `NO_TTBR` (`0x8f000001`), while
keeping all `dart0` faults and all other `dart1`/`dart2` fault words
fail-closed. `ane->dart_irq` stays masked under `apple,ane-polled-fault-irq`.

Loaded directly via `insmod` (build ID
`46e9cc2b70e1c4949554e69d556865e735bd5482`; original installed `ane.ko`
backed up at `~/ane_driver/previous-7.1.13+/installed-7.1.13+-ane.ko`),
this module passed:
- All 10 `smoke.py` operations and post-autosuspend `elementwise:add`.
- FreeANE hardware regressions (`verify_asahi.py` 7,488 exact × 2,
  `check_boundaries.py` 0 mismatches, `raw_linear.py` 0/3,072).
- The 4-submission T2 width-64 admission test (`0x5400` control,
  `0x6c10` wide sum on both `0x55` and `0xaa` fills).
- All 318/318 compiled Apple H13 HWX graphs via
  `silicon/h13_capture.py` (45,250 submissions, 4,159,344 raw FP16
  output words, zero DART faults, zero fill mismatches, zero tail
  overwrites).

Driver engineering is complete for Batches B–D.

## T6 telemetry only

`~/ane_driver` is open for telemetry research. Keep `92f1005` and the
loaded build above as the comparison baseline. Preserve submission,
completion matching, DMA confinement, fault handling and power management.
Module replacement requires separate approval.

Start with opt-in recording of the `TM_IRQ_TMST` values already read by
`ane_tm_collect_events`, alongside IRQ line, `TM_IRQ_INFO`, submission
identity and event order. Bound storage and report drops. Preserve the
existing register read and acknowledgement sequence. Validate clock units,
wraparound and event semantics before deriving durations. A queue event
does not by itself identify a descriptor or a DMA interval.

FreeANE's weight-tile cap addresses the observed performance drop. To
explain its cause, seek independent evidence of transferred bytes, busy
intervals and stalls. Keep the historical uncapped runtime distinct from
the capped implementation when comparing measurements.

### Local telemetry references

`~/omarchy-ane` (`3da7be74`) provides the closest working example:

* `ane/include/ane_stats.h` and `ane/ane_stats_show.c` implement a bounded
  submission ring with sequence checks. `tools/ane_tl.py` reads the seven
  fields `seq submit_ns start_ns end_ns tasks rc tmst`. Keep any compatible
  submission summary separate from the richer event stream.
* `ane/src/ane_tm.c` overwrites global `ane_last_tmst` on every event.
  A single value loses line identity and can be stale. In our driver,
  distinguish pre-launch drains from request events, retain both lines and
  use a monotonic submission ID independent of the hardware NID. Drain order
  across lines does not establish hardware event order.
* Reference host checks passed locally: `tools/test_ane_stats.c` linked
  with `ane/ane_stats_show.c`, `ane/test/tm_telemetry_test.py` and all seven
  `tests/test_ane_tl.py` cases. Repeat equivalent tests against our own
  implementation before loading it. Distinguish ring overwrites from a
  hardware event-count error, which must retain its existing failure path.

`~/coreglass` (`1435908`, `coreglass/sampler.py`) consumes cumulative
`busy_ns` and `jobs` from `ane_stats`. The Omarchy producer measures the
union of host submission windows. This can quantify dispatch gaps but
cannot separate DMA and compute. `~/hwx_compiler/josh` uses the same
accounting in its H14 unary receipts. The T8103 clock ladder documented in
`~/ane-linux-experiments/receipts/2026-10-01-t8103-ane-fw-vs-t602x` does
not establish the TM tick rate. Later-generation H16–H18 and
M4 telemetry/trace register descriptions are not established T8103 mappings;
the H13 firmware PMU references found locally are power-control commands,
not readable performance counters. `powermetrics -s ane_power` produced no
ANE power or frequency rows and `ioreg` exposed no live ANE performance
counters. No unverified M1 register probe was installed.

A public review refines this: the counter block is identified, but access is
not. Known: [sbryngelson/ane-guide, chapter
33](https://ane-guide.readthedocs.io/en/latest/part-8-system-internals/33-telemetry.html)
describes 24 framework counter names (NE, L2 and L2PE cycles, stalls, DMA
bytes, energy) and a stats mask at
`ANEProgramCreateArgs+0x6c`; the [ANE-REFERENCE
gist](https://gist.github.com/andyoneal/f1227ad5a5583704bb75a49b703b180f)
reports the H13 counter register block at `0x0190c0xx`; and macOS IOReport
may expose aggregate DRAM bytes, energy and clock residency. A prior
macOS ioreg capture lists the
counter machinery's kext classes (`AppleANEPerfCounterReadFunction`,
`ANEProgramLegacyResource`) but no register map. The [restore analysis](#t8103-restore-analysis)
below recovers offsets and read paths. Power requirements and Linux arming
remain open. On [physical macOS](macos-measurements.md#runtime-and-counters-macos-on-the-physical-m1),
third-party MIL mask 2 reaches program creation as 4 and returns calibrated
DMA differences without an explicit debug flag.
Apple's compiler does expose a related switch: our HWX samples
embed `--enable-summary-performance-stats=false`, and the option probe
recovered its key as `EnableSummaryPerformanceStats` from ANECompiler on
macOS 15 and 26. FreeANE's compiler source emits no stats section. What
public sources do give is the runtime mask key `kANEFPerformanceStatsMask`
(with `_ANEPerformanceStats driverMaskForANEFMask:` mapping 0→0, 1→1, 2→4,
4→8, 8→2 and anything above 0xF→0) and the compiler options channel
(`optionsPlist:`, a two-level plist keyed by `h13g`, or
`ANECCreateCompilerOptionsCFString`). The macOS CI job (`h13-compiler.yml`)
can test the recovered option, but has no ANE to run or arm it. Community
reports in `maderix/ANE`
[issue #57](https://github.com/maderix/ANE/issues/57) confirm that the
`ANECCompile` flags dictionary is the channel that works (`optionsPlist` has
no effect) and that ~220 option names can be recovered from the framework's
strings; [PR #2](https://github.com/maderix/ANE/pull/2) confirms the macOS
arming surface is `_ANEModel.perfStatsMask` feeding `_ANEPerformanceStats`.
Neither gives a Linux path, and neither shows how to arm the mask from Linux.

We acted on the compiler half: `silicon/h13_stats_probe.py` compiles the
width-64 sum once per compiler mode (default, debug, debug-mask, summary,
debug+summary, dump-status, static-analytics, analytics-buffer) through the
bridge and diffs the HWX `LC_SEGMENT_64` section tables. The first hosted run (`67a90bd`, macOS
26.7.3, ANECompiler 9.510.0) exited 0 in both modes but emitted no
`__DEBUG,__debug_info`. Both images were 49,152 bytes with identical sections
(128 const, 64 data, 504 text, 16,384 const), no added or removed sections and
`hwx_size_delta: 0`, although the full-image SHA-256s differed. Those two keys
had been placed in the I/O dictionary. `0f6a4a1` moves them into the flags
dictionary, and the rerun now emits `__DEBUG,__debug_info`: the width-64 sum
grew 49,152 → 65,536 bytes (+16,384), with a 2,232-byte debug section at
offset 16,384 and every other section unchanged. Both images decode as one
program and one task with zero decode errors. The option probe also recovered
`enable-summary-performance-stats`/`EnableSummaryPerformanceStats` from
ANECompiler on macOS 15 and 26. The gist warns that ANECompiler caches
compiled programs, so a bit-identical payload across runs should be repeated
with a per-trial MIL salt. Even the confirmed debug section satisfies only the
compiler prerequisite: nothing here arms a stats mask or maps a stats buffer.
The matrix at `a09bfbf` showed that only the debug flag adds the section
(+16 KiB). The eight-byte size change is confined to the text-bearing
record, including a changed output path. The section embeds the compiler's
50-flag command line, in which no stats-mask or PMU-counter option appears.
See [record comparisons](freeane.md#h13-debug-records) and runtime
steps in the [macOS measurement archive](macos-measurements.md).

The readable whole-engine channels are aggregate, not
per-descriptor; [freedomtan's
ane_pmu_profiler](https://github.com/freedomtan/ane_pmu_profiler) reaches the
29-register PMU on macOS through `aned` and CoreML. [m1n1's
`hw/ane.py`](https://github.com/AsahiLinux/m1n1/blob/main/proxyclient/m1n1/hw/ane.py)
CLK0-3/CTR0-3 are a 24 MHz timebase, and the local T6001 measurement read CTR
as constant `0x3`. ARM Ltd's [US11663107B2](https://patents.google.com/patent/US11663107B2/en)
(a general performance-monitoring unit for neural-network work) and Apple's
[US20240095541A1](https://patents.google.com/patent/US20240095541A1/en)
(comparing task schedules by a hardware performance metric) describe the
concept but expose no T8103 register interface. The gated block must not be
probed from Linux without an offline-validated prediction. m1n1 has full
register access and could physically read the block, but that does not make it
a validated source: the register mapping is decompile-derived, the per-TD
counters still need the stats-descriptor section to be armed, and an
unverified access while a power domain is off can hang the SoC. On the same
M1, [IOReport around Core ML](macos-measurements.md#ioreport-outcome) showed
flat ANE reads per MiB and [mask 2](macos-measurements.md#calibration-outcome)
gave calibrated DMA differences. Neither brackets our Linux submissions.

A survey of public Linux ANE drivers (`eiln/ane`, `hitori-chan/libane`,
`awesome-os/omarchy-ane`) found no stats-mask or stats-buffer interface;
`omarchy-ane` exposes only PMU power-state addresses, and those are for
T6022/T8112.

The ANE-REFERENCE gist associates stats with `__DEBUG,__debug_info`.
The 25G83 analysis below separates task mapping from buffer sizing.
`CompileANEProgramForDebugging=YES` grows the compiled program by one 16 KiB
page (81,920 to 98,304 bytes through the E5RT options channel). Loading a
verified debug program through the service cache with a nonzero mask remains open.

#### T8103 restore analysis

The option probe at
`2c6d6cb` found both CI VM kernel collections
(`BootKernelExtensions.kc`, 204 entries; `SystemKernelExtensions.kc`, 172
entries) are `MH_FILESET` but contain no ANE kext, and the plain
`kernel.release.*` files are `MH_EXECUTE`. On Asahi, range requests to
Apple's UniversalMac 26.6.2 (25G83) IPSW recovered the `j274ap` identity
with `ApChipID=0x8103` and `kernelcache.release.mac13g`. The 31,197,823-byte
IM4P matched the pinned BuildManifest SHA-384. Its decompressed kernelcache
is 116,637,696 bytes, SHA-256
`36408a3933512f5a5aeb8feee14ae44ae334322515935d2a67a955228469357d`.

```sh
python3 -m venv build/ipsw
build/ipsw/bin/pip install remotezip lzfse
build/ipsw/bin/python -m silicon.h13_ipsw build/t8103-25G83
```

[The extractor](../silicon/h13_ipsw.py) saves five segments and `report.json`
locally. Do not treat the range between fileset headers as a complete kext:
`__TEXT_EXEC`, `__DATA` and the shared `__LINKEDIT` reside elsewhere.
The report includes symbol addresses, segment hashes and initialization
instruction bytes. No Apple binary is checked in.

`ANEH13_PerfCtr` spans 560 bytes up to `ANEH13_TLimitConfig`: ten 56-byte
entries. Names cover NE nominal, throttle and compute cycles, input/output/
kernel stalls, L2 throttle, DMA read/write bytes, DMA read bytes and DPE
energy. These correspond to ten of the 24 framework names (the input stall
label ends in singular `CYCLE`). Each entry is `char name[32]`, a 32-bit
counter ID at `0x20`, a 32-bit register offset at `0x28` and a 32-bit
per-instance stride at `0x34` (zero in the static image):

| ID | Name | Register | ID | Name | Register |
|---:|---|---:|---:|---|---:|
| 0x17 | NE nominal | 0x190c080 | 0x19 | L2 throttle | 0x190c090 |
| 0x18 | NE throttle | 0x190c088 | 0x1e | DMA read/write | 0x190c0b8 |
| 0x1a | NE compute | 0x190c098 | 0x1f | DMA read | 0x190c0c0 |
| 0x1b | input stall | 0x190c0a0 | 0x20 | DPE energy | 0x190c0c8 |
| 0x1c | output stall | 0x190c0a8 |  |  |  |
| 0x1d | kernel stall | 0x190c0b0 |  |  |  |

This is the `0x0190c0xx` block the public gist mentions. Re-decode the table
from the extracted kernelcache with
`build/ipsw/bin/python -m silicon.h13_perfcounter build/t8103-25G83`; the
script checks the extent, unique IDs, uniform zero stride and the 8-byte
register spacing. `ReadPerformanceCounters` has both a direct 64-bit load
and a split-word path. In carry-check mode the helper at `0xfffffe00092bbd9c`
reads high (offset + 4), then low and high, accepting the pair if the two
high words agree. It allows up to 21 low/high attempts. Selection is by the request's
ID list (`ANEPerfCounter`, 32-bit entries) matched against entry `0x20`, in
request order; with a null list, results are written in descriptor-table
order. No kernel-side mask-to-ID table exists: the kext has no bit-scan over
the mask, and the only mapping in evidence is the user-space
[`driverMaskForANEFMask:` permutation](#t6-telemetry-only) applied by `aned`.
`StartPerformanceCounters` is called from `0x9276280` and `0x9276c90`,
`StopPerformanceCounters` from `0x9276ffc`; Start and Stop call
`ReadPerformanceCounters` themselves, and the `ANEPerfRequest` wrapper at
`0x92bb928` forwards a caller-supplied ID list to it. The read is skipped
unless the enable byte at `0x372d` is set (initialized to 1 in
`initializeANEProperties` on this build), the count at `0x3720` is nonzero and
the request passes its flag checks. These offsets are fields of Apple's
device object; the hardware access is `MMIO_base + offset`, where
`MMIO_base` is `[[device + 0xe0e0] + 8]`.

The live M1 ANE node reports `"compatible" = "ane,t8020"`,
`"ane-type" = <40000000>` (little-endian `0x40`) and
`"soc-generation" = "H13"`, so `initializeANESoCConfig` selects its `0x40`
case at `0xfffffe00092b1550`, not the older `0x20` case.
`StartPerformanceCounters` (`0x92ba640`) writes only the sole
`ANEH13_PerfCtrConfig` entry at `0xc5c7d48`: `0x190c000 ← 0x00000fff00000fff`
(64-bit). `StopPerformanceCounters` (`0x92bb19c`) writes
`0x190c000 ← 0x0000000000000fff`. In the 25G83 entry, byte 25 (`+0x19`) is
zero; Start (`0x92baa10–14`) and Stop (`0x92bb2b4–b8`) test that byte and
branch to `0x92baa80` and `0x92bb324`, both passing `w3=1` to `0x92bbe9c`.
The helper stores `x2`, falls through `cbz w3` and reads `xzr` once at
`0x92bbeb4`, so this is **one 64-bit write followed by one discarded 64-bit
readback**, not a verified status read: neither site compares the result, and
no hardware-ready check exists. The two `wzr` loads at `0x92bbec4–c8` require
`w3=0`. Start and Stop also call the internal `ReadPerformanceCounters`
(`0x92bab7c`): Start at `0x92ba950` (before the config write, only on the
`[+0x372c]&1 == 0` path) and `0x92bab54` (after setting `[+0x3767]`); Stop at
`0x92bb218` (only on the `<= 0x3f` type path) and `0x92bb49c` (the live path).
The pre-config call runs only after the power/clock path sets `[+0x3764]` and
with the read's own override flag; it is not a standalone pre-power probe.

The per-instance programming at `0x1c09000 + 0x300 × i + 0x54 … 0x78`
belongs to the `[+0x372c] & 1` path, which the M1 setup does not select:
`initializeANEProperties` zeroes `[+0x372c]` at `0x92af2ac` and case `0x40`
never writes it, so its low bit is clear. The 8-byte constant at `+0x3718`
packs the config-entry count (low word, 1) and the descriptor count (high
word, 10); the high word is also the Read loop bound at `+0x371c`. The
conditional instance-sum path uses the instance count `[+0x3720]` (16) and
each entry's stride at `+0x34`; it is selected only when bit 0 of entry bytes
`+0x31` and `+0x32` is set. All three bytes are zero in every M1
`ANEH13_PerfCtr` entry, so the M1 path reads each descriptor once through the
plain 64-bit read at `0x92bbd8c`, not the high-word-agreement helper at
`0x92bbd9c`. The macOS calibration measures the client-visible unit. Without
an independent raw unit and a verified path from that read to the client, it
cannot establish reset behavior. The control-field meanings remain undecoded.

Start, Stop and Read make no direct power, clock or firmware-handshake call
in the decoded paths: every gate is a cached software byte. Besides `[+0x372d]` (configured
counters), these include `[+0x372c]` (per-instance path), the power/clock
flags `[+0x3764]` (clocks/power enabled), `[+0x3765]` (CPU clocks/power),
`[+0x3766]` (subblocks clocks/power), the power reference count `[+0x3760]`
and the running flag `[+0x3767]`. `[+0x3764]` is zeroed by
`initializeANEProperties` (`0x92af3bc`) and set to 1 in
`EnableANEClocksAndPower` at `0x9276bfc` (`strb w8, [x24]` with
`x24 = device + 0x3764`); the query at `0x92794f0` returns `[+0x3764] & 1`,
and `0x92794a4` returns `[+0x3760] != 0`. The CPU and subblock enable routines
set `[+0x3765]` (`0x9275d44`) and `[+0x3766]` (`0x9274280`) on success; the
clock enable error path at `0x9276b2c` executes `sturh 0x0101, [x24, #1]`,
setting both to 1 as cleanup. `StartPerformanceCounters` sets `[+0x3767]` at
`0x92bab34`. On the live `0x40` path `StopPerformanceCounters` takes the
`> 0x3f` branch at `0x92bb27c`; the only clearing store in the function
(`0x92bb230`) is in the `<= 0x3f` branch, so this branch has no write to
`[+0x3767]` in the static image. That cached flag can therefore remain set
after Stop in static analysis; it is an Apple software byte, not hardware
status. `DisableANEClocksAndPower` clears `[+0x3764]` at `0x9277420`,
`DisableCPUClocksAndPower` clears `[+0x3765]` at `0x9278624`, and
`DisableSubblocksClocksAndPower` clears `[+0x3766]` at `0x9274eac`. These
replace the earlier claims that `[+0x372c]` was 2 on M1 and that
`[+0x3764]` had no writer.

The 25G83 symbol table places both Start calls in `EnableANEClocksAndPower`
(`0x92761dc`). At `0x9276200` it saves the second boolean argument in `x21`;
`cbz w21` skips Start at `0x9276278` and `0x9276c88` (calls at `0x9276280`
and `0x9276c90`). Two of the eleven call sites pass `(1,1)`; the other nine
pass `(0,0)`. One already-enabled path calls `EnableCPUClocksAndPower` and
`EnableSubblocksClocksAndPower` (`0x9276244`, `0x9276264`) and checks their
returns before Start; the first-power path calls them at `0x92769cc` and
`0x9276a78`. `DisableANEClocksAndPower` (`0x9276ce0`) optionally calls
`ANETLimitHandlingDuringPowerDown` at `0x9276ff4` before Stop at `0x9276ffc`
(that call is skipped on M1 because `[+0x200]&1`), then continues to its
clock/power teardown calls (`0x92776f0`, `0x927435c`). Direct Read sites
include Start (`0x92ba950`, `0x92bab54`), Stop (`0x92bb218`, `0x92bb49c`),
`AppleANEPerfCounterReadFunction::callFunction` (`0x92bb9a4`, `0x92bb9c8`)
and a tail branch from `handleStatsBufferUpdate` (`0x92bcd08`). This
direct-branch scan does not resolve indirect calls.

In Asahi source `8626092`, `ane_drv.c:605–612` brackets `drm_ioctl` with
runtime PM and returns on resume failure. Resume remaps TTBR, clears DART
faults and enables TM; suspend invalidates DART and system sleep uses forced
runtime suspend/resume (`:922–943`). The five genpd suppliers on j313 do
not prove equivalent subblock clocks or firmware readiness. A timeout
(`ane_tm.c:387,397`) also cannot certify idle hardware. No verified counter
access window follows from that PM reference, even on successful submissions.

The [macOS client calibration](macos-measurements.md#calibration-outcome)
found 64-byte DMA units despite the `BYTES` names. Raw Linux units, cycle
and stall semantics and DPE energy scale remain unverified.

`initStatsBufferSection` (`0x9211ff0`) looks up the program's
`__DEBUG,__debug_info` Mach-O section and takes the 32-bit value at
`[lookup + 0x28]`, storing it at `ANEProgramCreateArgsOutput + 0xac710`. That
value is a byte length, not a mask: it is the `memcpy` length and the length
argument to `ZinComputeProgramGetIndexOfCompilationUnitFromDebugInfo`, whose
data pointer is `[lookup + 0x18]`. A zero length skips allocation; otherwise
the buffer is allocated, filled from `__debug_info`, mapped into the client
task and recorded at program `+0x49380`. The stats buffer is therefore
Apple's collection and metadata path, while the MMIO counter block is
programmed and read independently by Start and Stop. Whether firmware
additionally gates counting on the stats mask cannot be decided from this
kext.

For Linux, `0x372d` is an Apple software flag, not an MMIO address.
The decode does not establish whether Linux needs Apple's program creation
mask or buffer protocol. Verify power, control sequencing and expected
readings offline before any powered access. See the [Asahi runbook](../asahi-run.md)
for the driver decision and calibration criteria.

In `ANEHWDevice::initializeANEProperties`, the following instructions
establish the previously missing write (unslid addresses on 25G83):

```text
fffffe00092af1e8  mov  w8, #0x3598
fffffe00092af1ec  add  x21, x0, x8
fffffe00092af220  mov  w22, #1
fffffe00092af714  strb w22, [x21, #0x195]
```

The callee-saved registers retain those values through the intervening
calls. `0x3598 + 0x195 = 0x372d`. `StartPerformanceCounters` tests bit 0
via `0x372c + 1`, and `ReadPerformanceCounters` uses `0x372d` directly.
This establishes initialization to one on this build. It does not prove
the value stays set, that a client mask survives `aned`, or that a physical
counter sample is available. No device registers were accessed.

Additional candidates reviewed and rejected as validated sources: the TM
block exposes `TM_COMMITTED` (TM+0x44), read by an existing local fullchain
script, plus `TM_IRQ_UNK1`/`TM_IRQ_UNK2`, which the driver reads and discards;
none has documented semantics. The per-task descriptor fields `ExeCycles`,
`LogEvents`, `Exceptions`, `DebugLogEvents` and `DebugExceptions` are not
established as hardware-updated or host-readable. macOS's DPE performance
counter is not AP-readable on T8103, and the H13 firmware string
`ANE_DRAM_EVENT_STATS_BUFFER_VERSION not supported` implies an event-stats
buffer concept with no documented layout or host interface. Any of these
would need an offline-validated prediction before a powered TM read.

#### Counter access review

Static facts from the 25G83 segments (no device access): Apple's `Start`
writes the sole config entry `0x190c000 ← 0x00000fff00000fff`, `Stop` writes
`0x0000000000000fff`, and `Read` performs one plain 64-bit read per descriptor
on the static M1 path (entry flags `+0x31`/`+0x32` are zero; the
sixteen-instance sum needs them set). All counter I/O goes through
`[[device + 0xe0e0] + 8]` plus a table offset. The descriptor registers are
`0x190c080`–`0x190c0c8` in table order (nominal, throttle, compute, input
stall, output stall, kernel stall, L2 throttle, DMA read/write, DMA read, DPE
energy); `0x190c000` is the config register. Start and Stop values share the
low `0xfff` bits; the difference is bits 32-43, whose meaning is undecoded.
The low bits are therefore not evidence that counting is enabled.

The Gate 1 trace below is static decode only (no device access) for the live
type `0x40`. "Cached" marks an Apple software byte that is not hardware
status. The Linux column names an equivalent mechanism, not an equivalent
sequence.

| Phase | Step (address) | Ordering | Success check | Linux equivalent | Evidence after resume |
|---|---|---|---|---|---|
| Power-up | `EnableANEClocksAndPower` fresh path (`0x92761dc`); refcount `[+0x3760]` snapshot | before any register access | refcount increment on exit | runtime PM resume | Cached; Asahi resume remaps TTBR and enables TM but has no counter programming |
| | TLimit writes `0x1ff01ff` to `0x738`, `0x798`, `0x7f8` via `0x92bbed0` (`0x92767a4–d4`) | before CPU/subblock enable | none; no readback | none | None |
| | `0x92ac360` eight zero writes `0x1840048`–`0x1840064` (`0x92769bc`) | after TLimit, only if `[+0x200]&1` | none; no readback | none | None |
| | `EnableCPUClocksAndPower` (`0x9275398`) | before subblocks | `w0 == 0`; nonzero goes to error path `0x9276b20` | genpd/PMGR analog | None; per-type offsets unverified against Linux |
| | `EnableSubblocksClocksAndPower` (`0x9273724`) | after CPU clocks | `w0 == 0` | genpd/PMGR analog | None |
| | set `[+0x3764]=1` (`0x9276bfc`) | after enable success, before optional Start | cached byte | runtime PM | Cached, not hardware status |
| | optional `StartPerformanceCounters` (`0x9276c90`) | after both enables and the flag set, only if second argument set | readback discarded, never compared | none | None |
| | error path (`0x9276b20`) | on any failure | sets refcount 1 and `[+0x3765]`/`[+0x3766]=1`, then `DisableANEClocksAndPower(device,0)` | resume-failure unwind | None |
| Active | `StartPerformanceCounters` gates `[+0x3767]&1` clear, `[+0x372d]&1`, `[+0x3764]&1` (`0x92ba688–6e0`) | before any MMIO | failure logs and returns | none | Cached gates only |
| | pre-config `ReadPerformanceCounters` (`0x92ba950`) when `[+0x372c]&1==0` | before the config write | buffer nonzero and `[+0x372d]&1` | none | None; whether hardware supports it is unestablished |
| | config write `0x190c000 ← 0x00000fff00000fff` via `0x92bbe9c` (`0x92baa90`) | after the pre-read | one discarded 64-bit readback, not compared | none | None |
| | set `[+0x3767]=1` (`0x92bab34`) then `ReadPerformanceCounters` (`0x92bab54`) | after the config write | none on the readback | none | None |
| | `ReadPerformanceCounters` (`0x92bab7c`) | per-descriptor loop | `x3 != 0`, `[+0x372d]&1`, count nonzero | none | None |
| | `StopPerformanceCounters` (`0x92bb19c`) | before power teardown | requires `[+0x3767]&1`; type `>0x3f` checks `[+0x372d]&1`/`[+0x3764]&1`, writes `0x190c000 ← 0xfff` (`0x92bb334`), reads at `0x92bb49c`; does not clear `[+0x3767]` (`0x92bb230` is the `<=0x3f` path only) | none | None |
| Shutdown | `DisableANEClocksAndPower` (`0x9276ce0`) decrements `[+0x3760]`; nonzero remainder returns busy `0xe00002d2` (`0x9276dbc`) | before teardown | refcount | runtime PM suspend | Cached |
| | if `[+0x3764]` clear, call `0x92789ec` (logs `enableAneSysClock`) (`0x9276df4–e00`) | before Stop | return value ignored | genpd/clock analog unverified | None |
| | `[+0x200]&1` skips the firmware/vtable block; optional `ANETLimitHandlingDuringPowerDown` (`0x9276ff4`) then Stop (`0x9276ffc`) | Stop before teardown | none | none | None |
| | `DisableSubblocksClocksAndPower` (`0x927435c`) / `DisableCPUClocksAndPower` (`0x92776f0`) | after Stop; order depends on `w21` and `[+0xac]&1` | returns ORed and logged | genpd/PMGR analog | None |
| | for ane types `0x11`, `0x12`, `0x20`, `0x30` or `0x40` (type mask at `0x92773e8`; live `0x40` matches) or `0x60`, zero `0x150` bytes at `device+0xe1d0` (`0x92773f0–41c`), then clear `[+0x3764]` (`0x9277420`), `[+0x3766]` (`0x9274eac`) and `[+0x3765]` (`0x9278624`) | last | cached bytes | runtime suspend | No evidence counters survive the power transition |

The physical mapping is resolved offline from the T8103 macOS device tree
(25G83 `DeviceTree.mac13g`, ADT payload SHA-256
`3fe566f2cf94f16a35e645d6a738a7f5b5bab7985f311d0bd70ef6c0dce26ec6`, decoded
by [adt_ane.py](../silicon/adt_ane.py)): the ANE node owns a 32 MiB register
aperture `0x26a000000`–`0x26c000000` plus the PMGR window
`0x23b700000`–`0x23b78c000`. The H13 config register is therefore
`0x26b90c000` and the ten descriptors `0x26b90c080`–`0x26b90c0c8`. Linux's
`engine` region starts at aperture offset `0x1c04000`, about 3 MiB above the
counter block. The same node names clock IDs `0x140`–`0x142`, clock gate
`0x12e` and power gate `0x12e`.

The separate j313 and j274 ADT payloads (SHA-256
`034062451d346f4347b494fa88cc215bbd0b8f2a806152b4517c923814d68908` and
`58e42e096f72c30083bd4c8d0a401cd3e068e9e88b51b63d09153d0344c17a42`)
agree under `python -m silicon.adt_ane PAYLOAD --t8103-pmgr`. Using the
[m1n1 PMGR layouts](https://github.com/AsahiLinux/m1n1/blob/main/proxyclient/m1n1/adt.py),
device `0x12e` (`ANE-SYS-V`) has parent `0x68` (`ANE_SYS`), group 12,
index 14: PMGR region 0 + `0x400 + 14 × 8` = `0x23b700470`. The live
Linux device tree links `ane_set1…5` through `ane_base`, `ane_sys_cpu`
and `ane_sys` at offset `0x470`. This identifies a power dependency.

In `pmgr.clocks`, treating `clock-ids` as `(perf_block << 8) | perf_idx`
matches PLL1, PLL2 and PLL3 (clock IDs 11–13). These are candidates:
the encoding and the counter block's source still need confirmation.
Using the same numbers as `pmgr.devices` IDs would select unrelated devices.

The Linux comparison is decisive for now:

- **Not mapped.** The Asahi driver's `engine` mapping is `0x24000` bytes
  (`0x26bc04000`–`0x26bc28000`), a subrange of the 32 MiB ANE aperture. No
  Linux device-tree node covers `0x26b90c000`. Accessing the counters needs a
  platform mapping change as well as a driver change; `ane->engine + offset`
  would be out-of-bounds MMIO.
- **Power partial, clocks no.** On the live type `0x40`,
  `EnableSubblocksClocksAndPower` (`0x9273724`) writes `0xf` and polls
  `(value & 0xff) == 0xff` with timeout `0x1388` at PMGR offsets `0xc008`,
  `0xc010`, `0xc018`, `0xc020` and `0xc028` (other ane types use other
  offsets in `0xc000`–`0xc038`). `EnableCPUClocksAndPower` (`0x9275398`) does
  the same through a per-type table. These are PMGR power-state registers in
  the block Linux's genpd provider manages, but the exact domain aliasing on
  T8103 is not established offline. The macOS node's clock IDs
  `0x140`–`0x142` still have no verified Linux clock control sequence. The
  Linux node declares no clocks. The parent power controller alone cannot
  certify PLL readiness.
- **No verified firmware handshake.** In `EnableANEClocksAndPower` the
  firmware path is gated by the cached byte `[+0xeb]` at `0x9276700`;
  `initializeANEProperties` clears it (`sturh wzr, [x19, #0xeb]` at
  `0x92af554`), and other initialization paths set it. The Linux driver has
  no ANE firmware loader or ready protocol, so this cached guard has no
  verified Linux equivalent. Whether the counter block works without the
  firmware state that guard represents is unresolved: Read does not test it,
  but not testing it is not evidence that it is unnecessary.

Predictions for a future approved capture: with no intervening work, two
snapshots return equal values for a persistent counter, zero for the second
if it clears on read, and a larger second value for a free-running counter.
A known 64 MiB FP16 projection should move DMA read bytes by at least the
weight bytes if weights stream per submission, and an idle control should
not move DMA, L2 or stall counters. The full frozen set and decision rules
are in the [trial package](ane-counter-trial.md#frozen-predictions). These
predictions are recorded, not tested.

Access remains forbidden while the counter block has no Linux mapping or any
clock or firmware prerequisite lacks a verified Linux equivalent. The
snapshot collector in the driver is therefore gated at compile time
(`ANE_PERF_MMIO_VERIFIED = 0`) and exercises only mock registers.

### Telemetry implementation and calibration

Driver `1db687e` builds against Fairydust `7.1.13+`. `make test` in
`~/ane_driver` runs the actual drain against mocked registers, checks
the baseline MMIO order and exercises concurrent ring snapshots. The
optional T2 fixture passed with `ANE_T2_HWX` set to the width-64 sum HWX.
The running module was `92f1005` at the time of that record; on this 7.3.9
host the installed `cd7c35c…` build is loaded and `92f1005` is preserved but
incompatible. No clock result is claimed.

The current collector records a start and an end read per TM submission,
an idle read pair through `ane_perf_pair_<platform-device-name>`, and an
unverified status bit until counter width and reset behavior are calibrated.
Descriptor offsets stay aperture-relative and are translated into the mapped
counter page, with the resource size checked at probe; the pair read holds a
runtime-PM reference, and the per-submission end snapshot precedes the F
marker so its timestamp stays inside `[B, F]`. The pair dump also carries a
read-only `cfg ANE_PERF_CONFIG` value, which separates disabled counters from
enabled counters that read zero. The dump parser enforces the descriptor
table, 64-bit range and paired/error rules. MMIO stays gated at compile time
and host tests use mock registers.

After approved deployment, use a fresh binding and exclusive access.
The root-only debugfs file `ane_tm_<platform-device-name>` contains
256 records. The driver README specifies each field. `profile_submit`
and `profile_events` must both be enabled for event collection; record
the original settings and restore them at the end. Capture the starting
header, run a short series of identical previously qualified commands,
then save a complete snapshot before unrelated submissions. Compare
outputs and host times with recording disabled. Repeat with varied idle
gaps and across runtime suspend in separate runs.

```sh
python3 -m silicon.tm_timeline snapshot.txt --since "$START_HEAD" --max-hz "$CLOCK_BOUND"
```

Use an independently justified upper bound on tick frequency. For each
line the analyzer brackets a terminal event between host push and drain.
It intersects frequency intervals across pairs, allowing one tick of
quantization. It rejects missing records, stale events, failed jobs,
ambiguous wraps and inconsistent rates. A compatible interval only
supports a free-running clock hypothesis for that snapshot. It cannot
identify DMA activity or prove a counter survives power transitions.

### Coreglass integration and bounded trial

Driver `8626092` adds load-time `stats=1`. Coreglass `6299491` reads
`busy_ns`, `jobs` and `in_flight` at `accel0/device/ane_stats`. Its Xray
counter importer requires three key/value lines. The offline exporter
`python3 -m silicon.tm_timeline ane_events.txt --coreglass ane_timeline` converts
validated B/P/F host timestamps to newest-first submission rows. Xray
labels this format `omarchy-ane`; the actual producer is `ane_driver`.
The exec interval includes polling and cleanup. Keep the original events
for clock analysis. Synthetic timeline and counter imports passed locally.

On this idle Fairydust host only, run `bash silicon/t6_capture.sh` as the
device owner in an interactive terminal. It verifies local binary hashes,
requests sudo, temporarily swaps only `ane.ko`, and compares 15 submissions
each with raw events disabled/enabled, keeping aggregate stats on. It
attempts to restore `92f1005` on exit, without forced unload. An active
client, wedged device or expired authorization may prevent rollback;
verify the reported build ID before further hardware work. The module
swap requires an idle device and can interrupt other clients. The script
leaves raw files under `build/t6-trial.*`.

### First physical TM trial

The operator ran the trial successfully and restored `92f1005` (verified
via the loaded build ID). [Archived files](../silicon/m1_tm_trial.json)
from `t6-trial.57RCUbVb` replay with `python3 -m silicon.tm_trial`.
Both phases ran 15 checked submissions with host statistics enabled.
The ten non-warmup blocking samples per phase had pooled medians of
53.62 µs with raw events disabled and 52.46 µs enabled. Two short,
sequential runs cannot resolve recording overhead. The 11.017 ms counter
is cumulative across both phases; the enabled phase added 7.883 ms.

All 165 records survived (45 host markers and 120 events). Both lines
agree on the ticks of `0x03400000` and `0x05400003` on all 15 jobs.
Bracket each event between host push and drain, then intersect pairwise
rate bounds for both event types on both lines. Assuming a continuous
clock and no hidden wraps (the replay uses a conservative 10 GHz
hypothesis ceiling, with intervals below 17 ms), the range is
23.998642–24.001761 MHz. A 24 MHz clock implies 41.67 ns/tick and a
178.96 s 32-bit wrap period. No wrap or suspend transition was observed.

At 24 MHz, jobs 2 and 4 span 32.21 and 32.88 µs between these two events
while their host push-to-finish windows span 4,122.82 and 3,097.54 µs.
The discrepancy is outside the measured event interval. Its cause is
unresolved. Coreglass's 20.6% describes host windows in this short run.
Neither the event codes nor this fraction identify DMA utilization,
bank conflicts or the cause of the large-weight slowdown.

### Matched runtime comparison and physical calibration

Two matched cliff archives extend the host-window evidence without claiming
internal counters. [The matched archive](../silicon/m1_tm_cliff_matched.json)
compares capped `e7c442e` against an uncapped build of the same runtime
(only `tile_n = max_n` differs), at K=4096 and N=8192/8704/9216 with 32
alternated repeats after four warmups. [The historical archive](../silicon/m1_tm_cliff_historical.json)
retains the earlier comparison against old runtime `2fb6952`. All calls
verified exact outputs; each archive records actual tile metadata,
submission counts and per-submission driver stages. Matched median totals
were 2107.18 vs 2062.04 µs, 2482.72 vs 3371.57 µs and 2577.45 vs 4814.36 µs
(capped/uncapped ratios 1.022, 0.736, 0.535). The historical
0.487/0.430/0.378 ratios are confounded by runtime revisions and extra
host time outside submission wait (about 2.27 ms at 64 MiB: old uncapped
total 4332.99 versus new uncapped control 2062.04 µs at nearly equal wait
medians). The matched comparison isolates the tile-cap cliff and removes
that confound.

`silicon/t6_calibrate.sh` restores baseline `92f1005` on exit and restores the
original runtime-PM control. To repeat, run `bash silicon/t6_calibrate.sh` in an
interactive terminal on the idle host. After loading trial `c1af35e...`,
it executes two unrecorded warmups and five alternating off/on rounds of
three `(32,768,768)` submissions each, then brackets a 6 s idle gap
verified `runtime_status=suspended` and a 182 s gap held active by
`power/control=on` (longer than the 24 MHz 32-bit wrap) with recorded
submissions. Events are recorded only in the on phases and the four gap
bracket submissions, for 19 recorded jobs (209 records plus any stale
events). It then reloads the telemetry module for a fresh ring and records
two alternating repeats of matched capped/uncapped calls at all three
cliff shapes, leaving warmups unrecorded and recording 16 measured jobs
in the 256-record ring. Analysis validates complete snapshots, exact
archive digests, paired recording overhead, fitted clock intervals from
short jobs and gap wrap counts; it reports discontinuities rather than
repairing them. The baseline build ID was verified after capture.

The [calibration](../silicon/m1_tm_calibration.json) recorded 209 records
without loss. Both IRQ lines agreed on the first and terminal ticks for all
19 jobs. The 15 short jobs bounded the clock at 23.989447–24.011267 MHz.
All four checks per gap were consistent with continuous ticks: zero extra
32-bit periods during suspend and one during the active gap. The median
paired change in blocking time with recording enabled was −0.125 µs
(rounds ranged from −7.542 to +5.416 µs). Five rounds show no consistent
direction for this effect.

The [attribution capture](../silicon/m1_tm_attribution.json) recorded 176
records without loss and both lines agreed for all 16 jobs. Shape setup
took up to 430 ms, longer than a 32-bit period at the conservative 10 GHz
ceiling. Assuming a stable clock, the first four 64 MiB jobs bound its
upper rate to 24.005655 MHz (rounded up). Rechecking all 16 jobs with
that ceiling gives 24.000476–24.000618 MHz relative to host time, within
the calibration interval but slightly above nominal 24 MHz.

| MiB | Capped ticks, two calls | Uncapped ticks, two calls |
| ---: | ---: | ---: |
| 64 | 37076, 36884 | 37067, 37063 |
| 68 | 40506, 40473 | 64876, 65204 |
| 72 | 43101, 42821 | 98758, 98030 |

Each entry sums first-to-terminal TM spans across the call's tiles,
excluding time between submissions. The slowdown above 64 MiB appears
inside these spans. No validated independent DMA, compute or stall counter
source brackets these Linux jobs, so the cause is not attributed.

Across all 50 archived physical jobs (15 trial, 19 calibration and 16 matched
attribution), every job produced the same literal per-line event sequence.
Line 0 recorded `0x03400000`, `0x01400003`, `0x05400003`; line 1 recorded
`0x03400000`, `0x01400003`, `0x03400003`, `0x05400000`, `0x05400003`.
Global drain order interleaved differently between lines, while per-line
order and multiplicity were unchanged across recording phases, idle gaps,
shape setup, matched runtime rewrites and cliff sizes. The first and terminal
codes are the ones used for span bounds. Local sources establish only the
terminal match: `ane_tm.c` waits for `0x05000000 | (nid << 16) | (td_count - 1)`,
so bits 16–23 are the NID and the low 16 bits are the last task index, giving
`0x05400003` for these four-task jobs. Types 1 and 3 have no local
documentation. The intermediate codes remain undecoded: this observes drained
records, not hardware issue order, event semantics or a DMA, compute or stall
counter measurement. The analysis reports this literal distribution as
`event_lines`; the physical archive test pins it.

The analysis now also reports each consecutive drained interval
(`phases`) and each tile's last line-1 interval as `final_tick_span`. The
final interval is the dominant one in every attributed job: over 99% of the
first-to-terminal span for the 64–72 MiB tiles and over 90% for the 4–8 MiB
remainder tiles. The earlier intervals stay in the
tens of ticks: across the 16 attributed jobs, first-to-`0x01400003` had a
median of 28 ticks, `0x01400003`-to-`0x03400003` 208 and
`0x03400003`-to-`0x05400000` 0 (maximum 4). Cost per MiB of the final
interval is flat below the cap and rises above it:

| Tile MiB | Final interval, ticks per MiB |
| ---: | ---: |
| 4, 8 | 602–626 |
| 64 | 573–590 |
| 68 | 951–956 |
| 72 | 1359–1369 |

At 64 MiB the final interval is about 1.5 ms; a single 68 MiB tile takes
about 2.7 ms and a single 72 MiB tile about 4.1 ms. This localizes the
slowdown to the interval after `0x05400000` and shows it is strongly
nonlinear in weight bytes above 64 MiB, consistent with the split
measurements. It does not identify the hardware mechanism.

```sh
.venv/bin/python -m silicon.tm_calibrate analyze-calibration silicon/m1_tm_calibration.json
.venv/bin/python -m silicon.tm_calibrate analyze-attribution silicon/m1_tm_attribution.json
```

### Controlled weight-cliff experiments

The matched comparison already shows that the maximum single weight buffer,
not total bytes, dominates: at 72 MiB the capped runtime's 64 + 8 MiB tiles
took about 1.76 ms of final-interval time on device while one 72 MiB tile took
about 4.09 ms. The weight-split archives agree on a knee: whole-call cost per
MiB rises from about 80 below 64 MiB to 344–394 above it (4.3–4.9×), while
split-call cost stays at 52–113 µs/MiB. Interpolating the whole/split ratio
crossing gives about 64.8 MiB at K = 4096 and 62.7 MiB at K = 3072; the latter
is not a pure capacity estimate because split cost also depends on shape.
Within a capped call, driver wait times add across tiles: the 64 MiB tile
reproduces an independent 64 MiB call within 2 µs, and the second tile's
blocking time accounts for only 43–56% of the marginal cost over that call
(about 0.21 ms is host overhead). The following experiments separate the
remaining hypotheses. They use only the existing runtimes, driver and TM
records, and should be frozen here before any physical capture.

A host-timed split-composition capture now exists
([`silicon/m1_weight_composition.json`](../silicon/m1_weight_composition.json),
uncapped runtime, eight repeats, bit-exact outputs, no TM telemetry). At 72 MiB
of weights, one call took a median 4.50 ms; 64+8 took 2.66 ms, 36+36 2.63 ms
and 4×18 2.83 ms. Below-cap tiles cost 35–50 µs/MiB, with the smallest tiles
least efficient, so the split total is roughly linear in bytes plus per-call
overhead, not equal to the single-call time. Reusing one prepared 32 MiB buffer
took a median 1.06 ms per call versus 1.17 ms when alternating two identical
buffers; all eight paired rounds showed the alternating schedule slower
(ratio 1.06–1.34, median 1.10), which points to per-buffer residency rather
than capacity alone. These are host timings, not TM final-interval ticks, and
the split configurations are separate prepared calls rather than a capped
build.

The equal-byte factorization capture
([`silicon/m1_weight_factorization.json`](../silicon/m1_weight_factorization.json))
adds two executed-geometry limits: K above 4096 is split into 4096-wide
chunks (4096×8192 ran as two 32 MiB tiles), and N above 16384 is split into
16384-column tiles (18432×2048 ran as 64+8 MiB). At 64 MiB the three
factorizations took 2.36, 2.56 and 2.59 ms, a spread smaller than the
within-shape min/max band, so geometry is not resolved there. At 72 MiB the
single 72 MiB tile took 5.41 ms while the automatically split 64+8 MiB form
took 3.62 ms, consistent with per-tile capacity but confounded by the runtime's
own split. Equal logical bytes do not imply equal executed geometry.

The fine host-timed sweep
([`silicon/m1_weight_sweep.json`](../silicon/m1_weight_sweep.json), four
rotated blocks, 64 samples per shape) locates the knee at 64 MiB: segment
slopes are 3.7, 14.1 and 72.3 µs/MiB from 60 to 64 MiB, then 316, 262 and
315 µs/MiB from 64 to 68. The 64 MiB median (2.06 ms) agrees with the
independent matched-cliff archive (2.06 ms). This is the host-timed analogue
of E1 and supports H1 over H2, H3 and H4. The TM sweep below confirmed
the knee location with misses on magnitude.

A second sweep at K = 3072
([`silicon/m1_weight_sweep_3072.json`](../silicon/m1_weight_sweep_3072.json))
shows the same knee: slopes are at most 41 µs/MiB up to 63.94 MiB and
122–419 µs/MiB after it. The exact 64 MiB point is unreachable at this K
because 64 MiB / (2 K) is not a multiple of 32, but the nearest points
(63.94 and 64.125 MiB) bracket it at 2.11 and 2.14 ms. The threshold follows
weight bytes, not the N/K factorization, as H1 predicts.

Input density at 72 MiB
([`silicon/m1_input_density.json`](../silicon/m1_input_density.json)) shows no
zero-row skipping: a dense 32-row input took a median 4.73 ms and a
single-active-row input 4.77 ms (ratio 0.992, inside the ±3% band). The
projection is dominated by weight handling, not by the number of active input
rows, so H3 with row skipping is rejected at this granularity. The TM-based
E3 below gave a ratio of 0.996.

Hypotheses:

- **H1 capacity threshold:** per-engine weight storage saturates at 64 MiB,
  so cost per MiB is flat to 64 MiB and rises above it.
- **H2 transfer bandwidth:** time scales with total weight bytes regardless
  of tiling or geometry.
- **H3 compute:** time scales with multiply-accumulate count. Dense shapes
  make weight bytes and MACs collinear, so a null result cannot separate
  this from H2.
- **H4 geometry:** bank, stride or address conflicts make cost depend on the
  factorization of the same byte count, not only its size.

**E1, fine sweep around the knee (uncapped runtime, K = 4096, N a multiple
of 32):** 60, 62, 63, 64, 65, 66 and 68 MiB (`N = 7680, 7936, 8064, 8192,
8320, 8448, 8704`), two repeats each, alternating 64 MiB with each other
shape in one session. Primary measure: final-interval ticks per MiB.

- H1 predicts a flat slope through 64 and at least 1.25× the 63–64 mean at
  65 MiB.
- H4 predicts a gradual rise: 63 MiB already above 1.1× the 60 MiB slope.
- H2 and H3 predict a constant slope across the range.

Repeat the sweep at K = 3072 around 60, 62, 64, 66 and 72 MiB. H1 predicts
the knee in weight bytes is K-independent; a shifted knee points to geometry
(H4) or to K-dependent split efficiency.

Ring budget: one module load records at most 23 measured submissions. On the
uncapped runtime the K = 4096 list above at two repeats is 14 and fits, the
K = 3072 list is 10, E2 is 14 (two of its shapes are split by the runtime),
E3 is 16 and E5 is 16. A fully interleaved
E1 schedule (64 MiB alternating with every other shape, two repeats) is 24
and must be split across two module loads; E4 at 16 repeats per mode is 32
and needs the same treatment. Interleaving is implemented (`--interleaved`).
A two-repeat interleaved session is split across two module loads of four
shapes each (12 measured submissions per load); both repeats are archived.

First physical E1 result
([`silicon/m1_tm_sweep.json`](../silicon/m1_tm_sweep.json)): 14 jobs, no
stale records, both IRQ lines agreeing, clock 24.0001 MHz. Final-interval cost
per MiB was 583, 580, 585 and 576 at 60, 62, 63 and 64 MiB, then 664 at 65,
769 at 66 and 994 at 68. The knee location is 64 MiB and the slope above it is
not constant, so H2/H3 are rejected; H4 is not supported because 63 MiB is not
elevated. H1's sharp-threshold shape is supported, but its 65 MiB magnitude is
not: 664 is 1.14× the 63–64 mean, below the frozen 1.25×. The 64 MiB frozen
range holds; the 68 MiB value (67,560 ticks) is 4% above the frozen
64,656–64,980 range and is reported as outside rather than widened. Both
68 MiB repeats (65,312 and 69,809 ticks) lie above that range, so this is a
consistent session shift, not one outlier.

Interleaved E1 (`m1_tm_sweep_interleaved.json`, one repeat alternating 64 MiB
with every other shape) recorded 12 jobs with no stale records and both lines
agreeing. Cost per MiB is 575-577 through 64 MiB, then 663 at 65, 757 at 66 and
946 at 68. The 64 MiB frozen range holds; the 68 MiB point is now just below it
(946 vs 951-956) rather than above it as in the sequential capture, so the
68 MiB discrepancy is session-dependent and remains reported as outside the
frozen range, not widened.

The second interleaved repeat ran in two module loads of four shapes each
([`m1_tm_sweep_interleaved_r2_a.json`](../silicon/m1_tm_sweep_interleaved_r2_a.json),
[`m1_tm_sweep_interleaved_r2_b.json`](../silicon/m1_tm_sweep_interleaved_r2_b.json);
12 measured submissions per load) and agrees with the first at every size.
Median final-interval ticks differ by at most 1.0%: 0.58, 0.36, 0.15, 0.13,
0.66, 0.19 and 0.98% at 60, 62, 63, 64, 65, 66 and 68 MiB. The 64 MiB reference
appears in both halves and differs by 0.14% between them. Cost per MiB is
575.9-578.8 through 64 MiB, then 667 at 65, 758 at 66 and 955 at 68. The 64 MiB
frozen range holds in both halves. The 68 MiB median (64,956.5) is inside its
frozen range this time, so the repeats straddle that range (the sequential
capture and first repeat sit above or below it, the second repeat inside) and
it is not widened. At 65 MiB the repeat is 1.18x the 64 MiB mean, still short
of H1's frozen 1.25x.

Five follow-up TM captures tested the host-timed results:

- **K = 3072 sweep** (`m1_tm_sweep_3072.json`): 10 jobs. Cost per MiB is
  575.7, 574.5 and 580.2 at 60, 62.06 and 63.94 MiB, then 714 at 66 and 1198.8
  at 72. The knee is again at 64 MiB.
- **Equal-byte factorizations** (`m1_tm_factorization.json`): 14 jobs. The
  three 64 MiB forms are 578.5, 588.2 and 601.0 ticks/MiB (spread 4%), so
  geometry is not resolved there. At 72 MiB, one 72 MiB tile is 1368.6 while
  the runtime-split 64+8 MiB form is 616.0, 2.2× cheaper. Both frozen
  predictions (64 and 72 MiB) held.
- **Input density** (`m1_tm_density.json`): 16 jobs, dense/single-row ratio
  0.996, inside the ±3% band and matching the host-timed 0.992. There is no
  zero-row skipping in either measurement.
- **Buffer reuse** (`m1_tm_reuse.json`): 22 jobs. Final-interval medians are
  18,516 ticks for one prepared buffer and 18,472 when alternating two
  identical buffers (ratio 0.996; paired ratios 0.981–1.009). The host-timed
  1.10× alternating penalty does not appear in the on-device final interval.
- **Split composition** (`m1_tm_composition.json`): 18 jobs. One 72 MiB tile
  took 98,062 ticks; 64+8 took 42,147, 36+36 43,244 and 4×18 42,755
  (0.430–0.441 of whole). The three split totals agree within 2.6%, and
  64+8 equals its independently timed parts (37,370 + 4,776 = 42,146). This
  supports additive per-tile cost (H1) over time following total bytes (H2).

**E2, factorization at fixed bytes:** 64 MiB as (8192, 4096),
(16384, 2048) and (4096, 8192); 72 MiB as (9216, 4096) and (18432, 2048),
uncapped. Two repeats, alternating with the 64 MiB reference.

- H1 and H2 predict all factorizations equal within noise.
- H4 predicts differences correlated with pitch modulo bank geometry.

**E3, input density at fixed weights:** 72 MiB uncapped with all-ones input
versus one active input row, eight repeats each, alternating.

- H2 predicts a ratio of 1.00 ± 0.03.
- H3 with zero skipping predicts a ratio near the active fraction; H3
  without skipping predicts no change, so a null does not separate them.

**E4, buffer reuse:** one prepared call repeated 16 times versus alternating
two prepared calls of identical shape and geometry.

- H1 and H2 predict alternating and repeated medians equal within noise.
- A slower alternating median indicates per-buffer residency, not capacity.

**E5, split composition at fixed total (needs a runtime build):** 72 MiB as
64 + 8 (existing), 36 + 36 and 4 × 18. H1 predicts every split total close to
the sum of the linear per-tile costs; H2 predicts all equal to the single-tile
time. The 36 MiB cap requires a FreeANE build that is not present locally;
the implemented capture runs separate prepared calls instead, so dispatch
overhead is part of each split total.

Frozen predictions from the existing archives, in final-interval ticks at
24 MHz: 4 MiB 2,492–2,505; 8 MiB 4,817–4,836; 64 MiB 36,672–37,777; 68 MiB
64,656–64,980; 72 MiB 97,814–98,546. Under H1, E1's 65 MiB prediction is
about 1.8–2.0 ms; under H4 it is about 1.6 ms. These are predictions, not
measurements, and must be checked against the capture rather than fitted
after it.

Procedure: run each experiment in one privileged session with the telemetry
module (`c1af35e`) and the same library hashes; verify every output; reject a
run on lost records, disagreeing IRQ lines, or clock bounds outside the
calibrated interval. Record the archive and compare against this frozen list
before any new hypothesis is added. Evidence from this remains measured
timing only; attributing the mechanism still needs an independent counter
source.

For the counter half of the holdout, use the [T8103 decode](#t8103-restore-analysis):

- Apple's `ANEPerfRequest` path identifies ten descriptors; its kernel has
  no mask-to-ID mapping. This is decode evidence, not a Linux API. Prefer a
  supported Linux source. Any new MMIO requires offline validation of the
  access sequence, power state and predicted behavior before a hardware test.
- The macOS client reports cumulative values. Establish Linux read semantics
  independently. If repeated reads are verified safe, compare two reads with
  no intervening work against frozen predictions for clearing and persistent
  counters. Two zeroes are inconclusive. Account for Apple's 16 reads of each
  address before comparing scales.
- For cumulative counters, compute adjacent differences per submission and
  reject negative deltas or ambiguous wraps.
- macOS DMA values are 64-byte beats on M1. Calibrate the Linux unit independently
  with two byte sizes before comparing volumes.
- `NE_COMPUTE_CYCLES` was unusable on macOS (CV 0.59–1.04, Spearman 0.37 with
  host duration versus 0.73 for DMA). Do not gate T6 on it without scaling
  controls.

E1 is wired to `SWEEP_SHAPES` on the uncapped runtime only and can be captured
and analyzed as:

```sh
.venv/bin/python -m silicon.tm_calibrate capture-sweep > sweep.json
.venv/bin/python -m silicon.tm_calibrate analyze-sweep sweep.json
```

The privileged wrapper `silicon/t6_sweep.sh` loads the reviewed telemetry
module, runs the capture and restores the baseline on exit. It also accepts
shape overrides and the E3 density mode:

```sh
bash silicon/t6_sweep.sh
bash silicon/t6_sweep.sh --shapes 10240x3072,10592x3072,10912x3072,11264x3072,12288x3072 --repeats 2
bash silicon/t6_sweep.sh --interleaved --repeats 1
bash silicon/t6_sweep.sh --density
```

The telemetry ring holds 256 records and is not cleared by reading it. One
measured submission records 11 records (three markers and the literal event
lines), so one module load holds at most 23 measured submissions. Warmups are
unrecorded. E1 as listed is 14 submissions and fits; the fully interleaved
two-repeat schedule described above is 24 and was split across two module
loads of four shapes each, each including the 64 MiB reference; both halves
are archived. `capture-attribution` refuses a
plan over the budget before touching the device, and `analyze-attribution`
excludes warmups from the recorded job count.

`analyze-sweep` validates the recorded shape list, repeats and library hashes
instead of pinning the original three-shape matrix; `analyze-attribution`
still rejects a sweep archive. It also reports a per-shape median of final
ticks and ticks per MiB, and checks the frozen 64-72 MiB ranges only on the
exact shapes they were recorded on. E2 uses the same capture path with
`SWEEP_SHAPES` edited to the listed shapes. `validate_plan` derives the capped
tile width from `64 MiB / (2 K)`, so K = 3072 and K = 2048 plans are checked
against the cap they actually use. The real capped runtime confirms this
([`silicon/m1_cap_geometry.json`](../silicon/m1_cap_geometry.json)): at
K = 3072 it plans 10912+352 and 10912+1376 columns (63.94 MiB tiles) instead
of 8192+columns, while K = 4096 plans 8192+512. E3 is wired to
`capture-density` and
`analyze-density`, which report the dense/single-row median ratio and whether
it stays in the ±3% bandwidth band. E4 and E5 are wired to
`capture-reuse`/`capture-composition` (and `--reuse`/`--composition` in the
wrapper): E4 records 11 repeats of each buffer schedule and E5 two repeats of
the four split configurations, both within the 23-submission ring. E5 uses
separate prepared calls rather than a capped build, so dispatch overhead is
included in its totals.

### Counter measurement matrix

Proposed controls (not yet run): B = 64 MiB padded weights, W = 72 MiB,
S = 64+8 split, C = compute-matched 64 MiB at 36 rows (same MACs and outputs
as W, 12.5% more input bytes), F = 72 MiB reshaped to the same bytes and MACs
as W, D = 72 MiB with one active row. All are 32-row FP16 projections at
K = 4096. Predictions are relative to the measured 4.09 ms (W) and 1.76 ms
(S) final-interval totals and the 80 → 344–394 µs/MiB whole-call rise.

| Descriptors | Hypothesis | Frozen prediction | Needs interval? | Cannot support |
|---|---|---|---|---|
| nominal, throttle | clock/rate vs longer run | nominal(W)/nominal(B) near the time ratio if the rate held; a rate drop must appear as throttle growth | aggregate totals, interval to place it | Hz, or which block throttled |
| compute | compute work | compute(C) ≈ compute(W) if MAC-proportional; a value tracking time instead points to stalls | aggregate; interval for busy time | MAC utilization |
| input stall | weight starvation | ≥ B per MiB if weights starve the array; flat rejects a weight-side signature | sync to final interval | the missing resource |
| kernel stall | tile dependency, reload, banks | ≥ B per MiB if dominant; flat rejects | sync, per tile ideally | stall reason |
| output stall | writeback pressure (control) | output(W)/output(B) ≈ 1.125 from output elements | aggregate | proves little if flat |
| L2 throttle | L2 capacity, thrash or bandwidth | grows with the weight footprint; L2(C) ≈ L2(B) supports footprint (C keeps 64 MiB of weights but has W's MACs), L2(C) ≈ L2(W) supports MACs | sync for overlap | capacity vs bandwidth vs banks |
| DMA read, read/write | re-fetch vs proportional streaming | proportional: read(W)/read(B) ≈ 1.125; re-fetch: a larger multiple; read(S) ≈ read(B)+read(8) if recovery is per tile | aggregate per tile | overlap, memory tier, or that bytes are weights |
| DPE energy | real extra work vs waiting | grows with re-fetch or MACs; flat while time rises indicates waiting | aggregate; sync for average power | power of a specific unit |

These counters cannot by themselves prove DMA/compute overlap, bank
conflicts or a stall reason. That is why the evidence table in
[asahi-run.md](../asahi-run.md#3-join-and-calibrate) requires synchronized
busy intervals or dependency traces for those claims.

Minimal closing experiment if the counters behave ideally: one module load,
per-tile bracketed reads joined to TM events, alternating B, W, S, C and F
with bit-exact outputs, both IRQ lines and zero loss. First establish
semantics with two reads and no intervening work (equal values if persistent,
zero on the second if clearing; two zeros are inconclusive) and two known byte sizes for the
DMA unit. If excess DMA appears at W and vanishes on S within the frozen
bounds, report the extra traffic. Attributing it to weight re-fetch also
requires controls that isolate weight traffic from other reads and show
that the event explains both timing changes on holdouts. H1 versus H4 (both
can re-fetch), DRAM versus L2, the exact stall reason and generality beyond
K = 4096 stay open without a verified bank map or dependency trace.

## Earlier prototype

An isolated prototype explored bounds checks, completion events, DMA
mapping lifetime and power-state checks. Its tests used simulated registers
and mappings. No prototype was installed, and no experimental command was
submitted through it. Those tests cannot establish safe reset or removal
on physical hardware. The prototype is excluded from the CI changes.

The review established why the experimental commands should stay disabled.
Developing a replacement driver went beyond what FreeANE needed to answer
either question. Current driver work is limited to T6 telemetry.

## Evidence still needed

- **CI:** [hosted simulation](https://github.com/allbilly/Apple-Neural-Engine/actions/runs/50473925952)
  passed at `b8674ef`. The [macOS compiler comparison](freeane.md#hosted-h13-compiler-comparison)
  passed. [Pinned x86 integration](https://github.com/allbilly/Apple-Neural-Engine/actions/runs/50497593720) passed at `e936bea`.
- **Native reduction:** obtain an independently reviewed base-M1 capture
  of a one-input FP16 width-64 sum. Record the descriptor, placement
  events and raw input and output bits with two destination fills.
  Matmul against ones is a useful control and cannot establish native
  `reduce_sum` behavior.
- **Timing:** [FreeANE stage measurements](freeane.md#base-m1-profiling-results)
  cover validated workloads. The TM sweeps locate the knee and show split
  recovery. [Matched counter evidence](../todo.md#t6-attribution-blockers)
  is still needed to distinguish traffic, stalls and overlap.
