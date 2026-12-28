# NDDO complete force-call benchmark

These harnesses time complete AM1, RM1, MNDO and PM3 force calls. None of them
is registered with CTest. The native timing lives in the `atv_perf` cases of
`../nddo_forces.cu` (CUDA) and `../nddo_forces_cpu.cpp` (CPU), with shared
systems and checks in `../nddo_water.h`; this directory keeps the two
harnesses that stay separate.

| Harness | Target / entry | Measures |
| --- | --- | --- |
| `count_allocations.cpp` | `bench_nddo_allocations` | C++ allocation counts for derivative primitives and complete CPU force calls |
| `run.py` | Python script | CPU force calls through the Python/Frame boundary |
| `../nddo_forces.cu` | `atv_perf` cases `semiempirical.nddo-forces.cold`, `.resident` | CUDA force calls against a CPU twin, and a resident Evaluate loop |
| `../nddo_forces_cpu.cpp` | `atv_perf` cases `semiempirical.nddo-forces.cpu-cold`, `.cpu-warm` | Native CPU force calls |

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

## CPU allocation counts and Python boundary

Build `bench_nddo_allocations` in a static, non-MPI Release build with
`ATV_BUILD_BENCHMARKS=ON` and `ATV_BUILD_SEMIEMPIRICAL=ON`. `run.py` needs the
`atomiverse` package with the semiempirical module, plus `molpy`.

```sh
cmake --build "$BUILD" --target bench_nddo_allocations
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ATV_LOG_LEVEL=off \
  "$BUILD/bin/bench_nddo_allocations" "$OUT/allocations.json"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  PYTHONPATH="$BUILD:$PWD/python/src" \
  python benchmarks/perf/semiempirical/nddo_forces/run.py "$OUT/python-forces.json"
```

Both commands accept an optional `AM1|RM1|MNDO|PM3` selector, in uppercase,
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

`run.py` times the full Python/Frame boundary, including conversion and
force-return copies. It records the SHA256 of the loaded extension. Its peak
RSS covers the whole Python process, not one method. Use the `atv_perf` cases
for native CPU and CUDA latency.

## Native CPU/CUDA force timing

The CUDA cases need `ATV_BUILD_SEMIEMPIRICAL`, `ATV_BUILD_CUDA`,
`ATV_BUILD_EVALUATE` and FP64 (`ATV_CUDA_PREC_MODE=double`,
`ATV_REAL_STORAGE=double`, `ATV_REAL_WORK=double`); the CPU cases need only
`ATV_BUILD_SEMIEMPIRICAL`. All four require `--threads 1`.

```sh
cmake --build "$BUILD" --target atv_perf
python -m benchmarks perf run --build-dir "$BUILD" \
  --case 'semiempirical.nddo-forces.*' --variant all --size 16 --out "$OUT"
```

| Case | Scope | One sample |
| --- | --- | --- |
| `semiempirical.nddo-forces.cold` | `warm_e2e` | fresh method, `forces()` with host publication of E, q and F |
| `semiempirical.nddo-forces.resident` | `steady_loop` | `--steps` mounted Evaluate steps on one device Frame, ending in a checked stream synchronization; in moving mode a device component writes the geometry inside the step |
| `semiempirical.nddo-forces.cpu-cold` | `warm_e2e` | as `cold`, on the CPU method |
| `semiempirical.nddo-forces.cpu-warm` | `steady_loop` | `--steps` calls on one CPU method |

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

A failed check makes the result `wrong_answer`: `perf compare` never forms a
ratio for it.

## Paired revision comparison

Build both revisions, then interleave them on one device:

```sh
python -m benchmarks perf ab --binary-a "$BEFORE/bin/atv_perf" \
  --binary-b "$AFTER/bin/atv_perf" --case 'semiempirical.nddo-forces.*' \
  --variant all --rounds 3 --out "$PAIRED"
```

`perf ab` runs the rounds in ABBA order, pools the samples per side and writes
`a/`, `b/` and `comparison.{json,md}`. Iteration counts are recorded as the
`scf_iterations` metric (`last_step_scf_iterations` in the resident case, whose
SCF loop runs inside one device graph): a ratio alone cannot separate a change in iteration
count from a change in per-iteration cost.

## Full-process residency trace

The capture must cover the whole process: allocation lifetimes and the
closing profiler marker require complete collection.

```sh
python -m benchmarks profile nsys --build-dir "$BUILD" \
  --case semiempirical.nddo-forces.resident --variant am1-moving --size 16 \
  --full-process --audit window --out "$RAW"
```

`--audit window` (`benchmarks/framework/nsight.py`) checks the window from
the return of `cudaProfilerStart` to the entry into `cudaProfilerStop`: one
profiler interval, no failed runtime or driver API, no device activity
crossing the window, a final successful synchronization, and it accounts
logical GPU memory events. Logical GPU allocations are not driver reservations
or total VRAM use. Runtime and driver API views overlap, so don't sum them.
CUDA traces don't record host `malloc`/`new`. Profiled timings include
overhead and are never compared.
