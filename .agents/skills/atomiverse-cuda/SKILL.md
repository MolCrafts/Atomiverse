---
name: atomiverse-cuda
description: >-
  Rules for Atomiverse GPU code: loops that stay on the device, parallel kernels, libraries,
  precision modes, and how to check and profile a CUDA change. Use for files under
  include/atomiverse/cuda, src/cuda or tests/cuda, any .cu or .cuh file, and HIP builds.
compatibility: >-
  Compiling needs the CUDA toolkit (or ROCm for HIP). Tests and profiles need a GPU.
---

# Atomiverse CUDA conventions

The general rules are in skill `atomiverse-source`. The mechanisms are in
`docs/developer/project-contract.md`, "CUDA execution".

## Hard rules

- **The loop stays on the device:** MD step, SCF iteration, line search, force body. In a loop
  there is
  - no stream, event or device synchronize, and no synchronous `cudaMemcpy` or `cudaMemset`;
  - no copy into pageable host memory and no allocation;
  - no host branch on a value computed in this step.

  The device decides. The host receives output, faults and stop flags asynchronously. Only the
  setup, the retrieve at the end of a run and the error path may synchronize. The host may
  wait only on a host condition variable: for room in the capture buffer
  (`Component::before_launch`) or for an earlier chunk of steps.
- **Kernels are parallel (SIMT) and fast.** Never serialize a kernel to get results that are
  identical to the last bit. State the tolerance instead.
- **CPU and CUDA are written separately.** No CUDA class inherits from or copies a CPU class,
  and no state goes back and forth between them.
- **Classical MD is a cluster/tile engine:** no per-atom Verlet list as the default force
  path, no second `NonbondedStyle` architecture.
- **Generic algorithms come from NVIDIA libraries:** CUB, Cooperative Groups, Thrust, cuRAND
  Philox, cuFFT, cuBLAS, cuSOLVER. Call them directly, without a handwritten twin or a
  forwarding wrapper.
- **Output uses `AsyncConsumer`.** Never write your own copy, ring or worker thread.

## Conventions

- A header under `cuda/` that is free of CUDA code keeps `.h`.
- Reserve scratch in `build()`. Key random numbers by seed, global tag, step and component.
- **Order for electronic structure:** CPU architecture, CPU speed, then CUDA one method slice
  at a time, then speed on large systems. The CPU result at the same settings is the
  reference, together with external numbers. Small molecules show correctness only.
- A CPU fallback is not a CUDA capability: the roadmap mark stays open.

## Checking a change

1. Name the GPU when you build for another machine: `ATV_CUDA_ARCHITECTURES` is 80 for A100,
   90 for GH200, 120 for RTX 5090. Without it the build takes the GPU that it finds.
2. On a GPU host run `python3 .github/check.py changed` while you work and `check.py cuda` at
   the end, or a job (skill `atomiverse-cluster`).
   One job at a time on a card.
3. For a change of numerics, repeat in separate builds with `-DATV_CUDA_PREC_MODE=mixed` and
   `-DATV_CUDA_PREC_MODE=single`, the Python tests included.
4. Run `python3 .github/check.py tidy-cuda`. It needs the toolkit but no GPU, and no hook runs
   it.
5. For a change of a loop or of speed, take an Nsight Systems profile as described in
   `docs/developer/profiling.md` and show that the loop has no host wait or copy.

## Gotchas

- A host function such as `std::max` can compile in a kernel and still be wrong there. Use
  the device functions.
- Automatic clang-tidy fixes are not safe on `.cu` files. Run the GPU tests after them.
- A build for an older architecture is compiled again by the driver at the first launch,
  which can take a minute. Warm up before timing.
- The device freezes its state at the step that decides to stop. The host learns of it later;
  that is not an error.
- HIP has no conditional graph nodes: a line search launches its whole trial budget there.
  Elsewhere `cuda/device/conditional_graph.cuh` emulates them, and cooperative kernels in a
  graph, with one host wait for each pass of a loop.
- HIP waves have 64 lanes: name the width of a warp reduction, `warp::kSubgroupSize`.
