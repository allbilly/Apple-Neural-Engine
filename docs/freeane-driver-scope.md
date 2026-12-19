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

## Where the investigation stopped

An isolated prototype explored bounds checks, completion events, DMA
mapping lifetime and power-state checks. Its tests used simulated registers
and mappings. No prototype was installed, and no experimental command was
submitted through it. Those tests cannot establish safe reset or removal
on physical hardware. The prototype is excluded from the CI changes.

The review established why the experimental commands should stay disabled.
Developing a replacement driver went beyond what FreeANE needed to answer
either question. Driver work is out of scope for the current plan.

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
  cover validated workloads. Internal DMA overlap and SRAM banking still
  need independent evidence.
