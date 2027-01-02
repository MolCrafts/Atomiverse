# NDDO complete force-call benchmark

These cases time complete AM1, RM1, MNDO and PM3 force calls. None of them
is registered with CTest. The native timing lives in the `atv_perf` cases of
`../nddo_forces.cu` (CUDA) and `../nddo_forces_cpu.cpp` (CPU), with shared
systems and checks in `../nddo_water.h`; this directory keeps the one
program that stays separate.

| Program | Target / entry | Measures |
| --- | --- | --- |
| `count_allocations.cpp` | `bench_nddo_allocations` | C++ allocation counts for derivative primitives and complete CPU force calls |
| `../nddo_forces.cu` | `atv_perf` cases `semiempirical.nddo-forces-cold-cuda`, `-resident-cuda` | CUDA force calls against a CPU twin, and a resident Evaluate loop |
| `../nddo_forces_cpu.cpp` | `atv_perf` cases `semiempirical.nddo-forces-cold-cpu`, `-warm-cpu` | Native CPU force calls |

## System and controls

`--size` is the number of distorted waters (default 16, 48 atoms); the
historical sizes are 1, 4, 8, 16 and 32 waters.

- Water geometry: O `(0,0,0)`, H `(.96,0,0)`, H `(-.24,.93,.1)`, with 4 Å
  grid spacing and masses 15.999, 1.008 and 1.008.
- Cell: isolated, with a zero cell.
- Electronic state: neutral closed shell.
- SCF: FP64, `max_iter=1000`, density tolerance `1e-10`, energy tolerance
  `1e-12 eV`. Both residuals must converge.

A cold sample constructs a fresh method and calls `forces`. A warm or
resident case starts one method, runs five evaluations at the original
geometry per warm-up, and times `--steps` calls (default 20) per sample. The
variant selects the method and the geometry mode (`am1-fixed`, `pm3-moving`):

- **Fixed** mode keeps the coordinates.
- **Moving** mode starts from the original geometry at step `s = repeat + 1`
  and offsets each water's atoms:
  - H1.x by `.002*sin(.2*s)`;
  - H2.y by `.002*sin(.17*s)`;
  - H2.z by `.001*sin(.11*s)` Å.

  This is a prescribed sequence, not integrated BOMD throughput.

Run serially on reserved resources, with no competing builds or tests. Keep
raw outputs under `build/` or outside the source tree.

## Cost of reading the orbital spectrum

To isolate this part of result retrieval, use `water_cluster(256)` from
`../nddo_water.h` (1,536 orbitals). Build the restricted AM1 Fock matrix once
on each backend at the neutral atomic density. Time `spectrum_packed` on CPU
and `download_orbitals` on CUDA, including the transfer of all eigenvalues.
Restore the device matrix outside the timer. This measures the final
diagonalization and filling only. It excludes SCF and force assembly.

With one thread for OpenMP and OpenBLAS, one warm-up and five alternating
pairs, the best FP64 times were 112.63 ms on an AMD EPYC 9655 and 35.18 ms on
a GeForce RTX 5090 (3.20 times faster). Occupations matched exactly. The
largest level or gap difference was 1.96e-12 eV. The independent reference
is a table of OpenMOPAC 23.2.5 AUX records for water and the methyl radical,
so it has no execution time. In a separate Nsight Systems capture, kernels
occupied 98.4% of the interval from the first kernel start to the last
kernel end. The longest were `laed2_par` (2.09 ms) and `sytrd4_cta` (2.06 ms).

## CPU allocation counts

Build `bench_nddo_allocations` in a static, non-MPI Release build with
`ATV_BUILD_BENCHMARKS=ON` and `ATV_BUILD_SEMIEMPIRICAL=ON`.

```sh
cmake --build "$BUILD" --target bench_nddo_allocations
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ATV_LOG_LEVEL=off \
  "$BUILD/bin/bench_nddo_allocations" "$OUT/allocations.json"
```

The command accepts an optional `AM1|RM1|MNDO|PM3` selector, in uppercase,
after the output path.

`count_allocations.cpp` counts successful C++ `new`/`new[]` calls, including
the aligned and nothrow forms.

- Its positive control must observe 8 calls and 480 bytes.
- Direct `malloc`, `calloc` and `realloc` calls aren't counted, including
  library calls that use those APIs.
- Bytes are cumulative requested traffic, not live or peak memory.
- Primitive rows warm once, then time 1,000 Hcore/ERI derivative calls. They
  cover H–H, C–C and N–O under every method, plus AM1 Br–I, in tilted and
  axial geometries.
- The count excludes parameter lookup, pair setup and logging.

Run allocation counting separately from latency, because the instrumentation
changes costs.

## Native CPU/CUDA force timing

The CUDA cases need `ATV_BUILD_SEMIEMPIRICAL`, `ATV_BUILD_CUDA`,
`ATV_BUILD_EVALUATE` and FP64 (`ATV_CUDA_PREC_MODE=double`,
`ATV_REAL_STORAGE=double`, `ATV_REAL_WORK=double`); the CPU cases need only
`ATV_BUILD_SEMIEMPIRICAL`. All four require `--threads 1`.

```sh
cmake --build "$BUILD" --target atv_perf
"$BUILD/bin/atv_perf" run --case 'semiempirical.nddo-forces-*' --size 16 \
  --threads 1 --json "$OUT"
```

| Case | Scope | One sample |
| --- | --- | --- |
| `semiempirical.nddo-forces-cold-cuda` | `warm_e2e` | fresh method, `forces()` with host publication of E, q and F |
| `semiempirical.nddo-forces-resident-cuda` | `steady_loop` | `--steps` mounted Evaluate steps on one device Frame, ending in a checked stream synchronization; in moving mode a device component writes the geometry inside the step |
| `semiempirical.nddo-forces-cold-cpu` | `warm_e2e` | as `cold`, on the CPU method |
| `semiempirical.nddo-forces-warm-cpu` | `steady_loop` | `--steps` calls on one CPU method |

The resident timer excludes setup, the warm-up steps, teardown and result
downloads; full E, q and F are downloaded and checked only after the last
sample. `cudaMemGetInfo` snapshots become the metrics
`device_free_{before,live,after}_bytes`: whole-device free memory at three
labelled points, not peak allocations, and not attributable to an owner.

## Checks

- **CPU twin** (CUDA cases): energy within `1e-6 eV`, maximum charge
  difference within `1e-7 e`, maximum force component within `1e-5 eV/Å`.
  The resident twin is computed at the final geometry of the loop.
- **Oracle** (every case at `--size 1`, fixed geometry): OpenMOPAC 23.2.5
  energy, charges and forces of the water monomer.

- **CPU cases**: `cpu-cold` checks the net force (≤ 1e-6 eV/Å, translation
  invariance) and the largest force component against a central finite
  difference of the energy (h = 1e-4 Å, ≤ 1e-5 eV/Å); `cpu-warm` compares
  its last call with a fresh method at the same geometry (the final geometry
  of a moving run), the same tolerances as the CPU twin: a warm call that
  reuses the accepted density must land on the same SCF solution.
- Every result's Mulliken charges sum to zero (neutral closed shell,
  ≤ 1e-8 e).

A failed check makes the result `wrong_answer`: never form a ratio from it.

## CPU molecular neighbor comparison

On an AMD EPYC 9965, the median cold force call for 40 waters (120 atoms)
took **0.155 s** in Atomiverse (GCC 15.2.0, Release, FP64) and **0.920 s**
in AmberTools 26.0 SQM 19. Both used one thread. After warming up each
program, alternate five pairs on the fixed grid above. The first 16
waters fill a 4 by 4 layer, x fastest, then z increases by 4 Å per layer.
With 32 waters the Atomiverse call still took under 0.1 s.

For matching AM1 overlaps use `atv.semiempirical.AM1(sto6g=True)`.
Time construction, setting the controls and `calc_forces(frame)` on a
prepared Frame, including the full molecular list and result publication.
Time `sqm -O -i sqm.in -o sqm.out` from launch to exit with the input
already written. Use `maxcyc=0`, `tight_p_conv=1`, `scfconv=1.d-10`
in kcal/mol, `printcharges=1` and `itrmax=1000`. Set the same iteration cap
in Atomiverse, with density tolerance 1e-10 and energy tolerance
1e-10 / 23.061 eV.

The largest charge difference was 0.000493 e (limit 0.0006 e, SQM prints
three decimal places). For the heat of formation, SQM converts the
molecular energy minus isolated atomic energies with 23.061 kcal/mol per eV.
Atomiverse uses 23.060547830619029 kcal/mol per eV. Both add the same
atomic heats in kcal/mol. Applying the SQM factor to just the energy
difference brings the heats within 1.1e-10 eV for the whole cluster.

## Paired revision comparison

Build both revisions and run their `atv_perf` in turn on one device (before,
after, after, before). Iteration counts are recorded as the
`scf_iterations` metric (`last_step_scf_iterations` in the resident case, whose
SCF loop runs inside one device graph): a ratio alone cannot separate a change in iteration
count from a change in per-iteration cost.

## Full-process residency trace

The capture must cover the whole process: allocation lifetimes and the
closing profiler marker require complete collection.

```sh
nsys profile --trace=cuda,nvtx --cuda-memory-usage=true --cuda-graph-trace=node -o "$RAW" \
  "$BUILD/bin/atv_perf" run --case semiempirical.nddo-forces-resident-cuda --variant am1-moving \
  --size 16 --threads 1 --repeats 1 --profile
```

Look at the window from the return of `cudaProfilerStart` to the entry into
`cudaProfilerStop`: no failed runtime or driver API, no device activity
crossing the window and a final successful synchronization. Logical GPU allocations are not driver reservations
or total VRAM use. Runtime and driver API views overlap, so don't sum them.
CUDA traces don't record host `malloc`/`new`. Profiled timings include
overhead and are never compared.

## Molecular neighbor rows on a moving cluster

The resident evaluator registers a cluster list with zero skin. It covers
all 48 atoms of the 16-water cluster, including atoms in different tiles.
Each step packs both directed masks into a single set of pairs on the GPU.
The energy and force cases compare the last geometry with a fresh CPU solve
to 1e-9 relative with absolute floors of 1e-9 eV, 1e-9 e and 1e-9 eV/Angstrom.

For AM1 in FP64, two alternating runs of the cases above used
`--variant am1-moving --size 16 --threads 1 --steps 20 --repeats 1`.
The CPU used one AMD EPYC 9655 core. The GPU was a GeForce RTX 5090.
The build used GCC 15.2.0 and CUDA 13.5.79.

Each pair starts with the warm CPU method and then runs the resident CUDA
method. The energy cases use the same trajectory and controls.

| Moving AM1 calculation | CPU (ms/step) | CUDA (ms/step) | CPU time / CUDA time |
| --- | ---: | ---: | ---: |
| Force, first pair | 8.073 | 2.765 | 2.92 |
| Force, second pair | 8.092 | 2.695 | 3.00 |
| Energy, first pair | 4.320 | 1.882 | 2.30 |
| Energy, second pair | 4.309 | 1.809 | 2.38 |

With full diagonalization on every iteration the CUDA force steps took
59.88 and 56.55 ms and the energy steps took 54.39 and 55.80 ms. The
restricted solver now keeps the accepted basis with the density. For up
to 512 orbitals, it tests whether the occupied and virtual Gershgorin
intervals are separated by at least 0.5 eV. It refines the occupied
subspace and applies two polar corrections. A cold start, uncertain gap,
failed refinement, or excessive overlap or occupied-virtual residual
triggers a full eigensolve on the GPU. The physical energy and density
tests still decide SCF convergence.

## Moving steps in Nsight Systems

Nsight Systems 2026.5.2 traced five steps per case with the command above
and `--steps 5`. The first device synchronization inside the profiler
markers drains queued warm-up work. Measure from its return to the return
of the closing synchronization. In both intervals all copies were device
to device. Kernel activity is the union of kernel intervals divided by
the elapsed time. Rotation time includes the two initial basis transforms
through the decision on whether a full solve is needed.

| Five moving steps | Force | Energy |
| --- | ---: | ---: |
| Traced interval (ms) | 15.879 | 10.408 |
| Kernel activity | 72.39% | 79.56% |
| SCF iterations | 62 | 63 |
| Full solves before refinement | 116 | 116 |
| Full solves with refinement | 0 | 0 |
| Refinement passes | 204 | 207 |
| Rotation time (ms) | 5.748 | 5.835 |

Before refinement, tridiagonal reduction alone took 179.76 ms per trace.
The force trace now includes 43 force-response iterations spanning
1.251 ms from the initial response blocks through the stopping decision.
The analytic pair force averaged 436.40 microseconds per launch, the
core Hamiltonian pairs 57.65 microseconds, the two-center kernels 7.53
microseconds and row packing 2.98 microseconds. The six-vector Pulay
Gram reduction averaged 2.55 microseconds.

## Single-point comparison

A separate alternating single-point comparison used the starting geometry,
one thread and a warm process for the Python `calc_forces` calls. A new
method was constructed for each call. AmberTools 26.0 SQM 19 ran once per
deck with `maxcyc=0`, `tight_p_conv=1` and `scfconv=2.3060547830619029d-11`
kcal/mol, equivalent to the 1e-12 eV energy threshold. Its times include
process startup. The programs use different density convergence tests.
The CPU and CUDA calls took 11.51 and 12.33 ms in the first comparison,
11.30 and 12.30 ms in the second. SQM took 171.61 and 166.60 ms.
SQM uses STO-6G overlaps and legacy constants. It gave a heat of formation
of -963.593 kcal/mol, versus -963.954 kcal/mol with analytic overlaps.
The accuracy checks use the OpenMOPAC 23.2.5 pins.
