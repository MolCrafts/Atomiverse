# NDDO energy and charge benchmark

The `atv_perf` cases `semiempirical.nddo-energy-*` time the public CPU and
CUDA AM1 and RM1 energy/charge calls (`run()`, no forces) on the water
clusters of `../nddo_water.h` (`--size` waters, default 16: 48 atoms). They
are energy-only native timings; forces belong to
`semiempirical.nddo-forces-*` (`../nddo_forces/README.md`).

## System and controls

The distorted water geometry and grid spacing are those of
`../nddo_water.h`: O `(0,0,0)`, H `(.96,0,0)`, H `(-.24,.93,.1)`, with
4 Å between waters. Both backends use an isolated default Box, because CUDA
molecular NDDO rejects periodic cells. The charge is zero and the multiplicity
is one. Warm calls reuse the accepted density. The warm CPU and resident CUDA cases accept
`am1-moving`, `rm1-moving`, `mndo-moving` and `pm3-moving`. These variants
move the hydrogens on each step. The [moving benchmark](../nddo_forces/README.md#molecular-neighbor-rows-on-a-moving-cluster) gives the trajectory, timings and profile for both energies and forces.
Both resident cases register a complete molecular neighbor list with zero skin
and compare the final geometry with a fresh CPU calculation. The largest
component error must be within 1e-9 relative with absolute floors of
1e-9 eV, 1e-9 e and 1e-9 eV/Angstrom. Both backends use the same controls: FP64,
`max_iter=1000`, density change `1e-10` and energy change `1e-12 eV`. Both
residuals must converge. Every case needs `--threads 1`; the CUDA cases need
`ATV_CUDA_PREC_MODE=double`, `ATV_REAL_STORAGE=double` and
`ATV_REAL_WORK=double` (CMake gates the file) plus `ATV_BUILD_EVALUATE`.

## Cases and timing boundaries

| Case | Scope | One sample |
| --- | --- | --- |
| `semiempirical.nddo-energy-cold-cuda` | `warm_e2e` | a fresh CUDA method and a complete `run(Frame&)`: device solve plus host publication of E and q |
| `semiempirical.nddo-energy-warm-cuda` | `steady_loop` | `--steps` (20) `run()` calls on one CUDA method |
| `semiempirical.nddo-energy-resident-cuda` | `steady_loop` | `--steps` (20) complete steps of a benchmark-only Evaluate author component that keeps the method mounted on one device Frame and requests energy without forces or stress |
| `semiempirical.nddo-energy-cold-cpu` | `warm_e2e` | as `cold`, on the CPU method |
| `semiempirical.nddo-energy-warm-cpu` | `steady_loop` | `--steps` calls on one CPU method |

CUDA context initialization happens before the samples: "cold" means a fresh
method, not a fresh process or driver context, so library first-use costs can
remain in the first call. Method construction is inside a cold sample; Frame
construction and method destruction are not. The resident interval excludes
setup/build, the warm-up steps, teardown and the `last_result()` charge
download: one final energy/charge vector is downloaded after the samples.
Iteration counts are the `scf_iterations` metric; the resident case reports the
count of its last step as `last_step_scf_iterations`, because its SCF loop runs
inside one device graph.

```sh
"$BUILD/bin/atv_perf" run --case 'semiempirical.nddo-energy-*' --variant am1 --threads 1 --json "$OUT/energy.json"
```

## Checks

- **CPU twin** (CUDA cases): energy within `1e-6 eV` and maximum charge
  difference within `1e-7 e` of the same-settings CPU `run()`.
- **Cold restart** (`cpu-warm`): the last warm call against a fresh method,
  same tolerances.
- **Oracle** (`--size 1`): the OpenMOPAC 23.2.5 energy and charges of the
  water monomer.
- **Invariant**: the Mulliken charges sum to zero (≤ 1e-8 e).
- A solve that does not converge, gives a non-finite result or publishes E
  and q on the Frame that differ from the returned result is an error.

## Resident-interval trace

The capture must cover the whole process, so allocations and the closing
profiler marker are recorded:

```sh
nsys profile --trace=cuda,nvtx --cuda-memory-usage=true --cuda-graph-trace=node -o "$RAW" \
  "$BUILD/bin/atv_perf" run --case semiempirical.nddo-energy-resident-cuda --variant am1 \
  --size 16 --threads 1 --repeats 1 --profile
```

Look at the window from the return of `cudaProfilerStart` to the entry into
`cudaProfilerStop`: every kernel, memcpy, memset and synchronization launched inside
it also completes inside it, the final stream synchronization returns
after all of that activity and every runtime call in the window returns
zero. Repeat with `rm1`.
Profiled timings include profiler overhead; keep them separate from latency
samples. To determine residency, inspect the captured memory transfers and
allocator calls, not the source.
