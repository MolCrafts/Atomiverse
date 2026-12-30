# Benchmarks

How fast Atomiverse is, by itself and next to other programs.

```text
benchmarks/
  perf/         the native cases (C++ and CUDA), one executable: atv_perf
  suite.csv     what is timed next to another program, one row per case
  results.csv   how fast it was, one row per case and backend
  suite.py      checks both tables, adds a result, draws the picture of the main README
```

| Question | Where it is answered |
| --- | --- |
| How fast is it, and did a change make it faster? | `perf/` |
| How fast is it next to another program? | `suite.csv`, `results.csv` |
| Is one function or component right? | `tests/`, `python/tests/` (values of other programs are constants there) |
| Does a whole calculation obey physics and chemistry? | [`regressions/`](../regressions/README.md) |

## The unit: one case

A **case** is the smallest thing that is timed and reported. It is one capability
that a user can choose, on one backend, with one fixed input and a check of the
result. It belongs to at most one row of the [roadmap](../docs/roadmap/index.md).

There are three sizes of case. Take the first that fits:

| Size | One sample is | Input | Scope in `atv_perf` | Example |
| --- | --- | --- | --- | --- |
| **Component** | one force term, integrator, thermostat or optimizer, inside a stock driver | 32,768 atoms or more | `kernel` | `component.pair.lj-cut-cpu` |
| **Loop** | a fixed number of steps of a driver that is built and warm | 32,768 atoms or more, 100 steps | `steady_loop`, or `difference` when the setup must cancel | `md.lj-cluster-cuda` |
| **Call** | one complete public call, from a fresh Frame to its result | the smallest molecule or cell that takes 0.1 s or more | `warm_e2e` | `scf.mp2-cpu` |

- **Too small for a case:** a loop, a function or a phase inside a component. Its
  time is in the [profile](../docs/developer/profiling.md) of the case around it.
- **Too large for a case:** a workflow of several calls. Time each call.
- **Not a new case:** another molecule or option is a *variant*, another number of
  atoms is `--size`. One variant and one size are reported. Some older
  cases have a smaller default than the table asks for; give them `--size`.
- **Two backends are two cases** with the same input and the same check.
- **One sample** takes between 0.1 s and 2 min. A case runs one warm-up and five samples.

### Names

A case is called `AREA.NAME-cpu` or `AREA.NAME-cuda`, in lower case with hyphens:
`component.pair.lj-cut-cpu`, `scf.mp2-cuda`. The areas are the directories of
`perf/`, `component` and `sampling`. The tables use the name without the backend.

## Use

Build with `-DATV_BUILD_BENCHMARKS=ON`, then:

```bash
build/perf/bin/atv_perf list
build/perf/bin/atv_perf run --case md.lj-cpu --threads 1 --json before.json
```

The cases, their options and their checks are in [`perf/README.md`](perf/README.md),
the way to measure, compare and profile in
[`docs/developer/profiling.md`](../docs/developer/profiling.md).

For the Python RKS callback case, also enable `ATV_BUILD_HF` and
`ATV_BUILD_PYTHON`. Use a Python installation with embedding support, NumPy
and the matching molpy. From the repository root, with the build directory
on the Python module search path, run

```bash
PYTHONPATH="python/src:build/perf" build/perf/bin/atv_perf run --case scf.rks-provider-forces-cpu --threads 1
```

The case times `RKS.calc_forces` with the `rho_sigma` exchange callback on
18 parallel waters 4 Å apart (STO-3G, Fine grid). It checks the energy and
force norm against the PySCF 2.15.1 values for the same functional.

### Harmonic phonon mesh

Build with `ATV_BUILD_VIB`, `ATV_BUILD_PYTHON` and `ATV_BUILD_BENCHMARKS` enabled.
The configured Python interpreter needs NumPy, molpy and the matching Atomiverse
package on its import path. The case times one `atv.vibration.phonon_thermodynamics`
call for 32 sites (96 branches), a 20 × 20 × 20 mesh and 30 temperatures from
10 to 300 K. Interpreter startup and mesh construction precede warm-up.

```bash
build/perf/bin/atv_perf run --case vibration.phonon-harmonic-thermodynamics-cpu --threads 1 --repeats 3
```

The public call took 0.095362 s on one AMD EPYC 9655 thread (Python 3.12.3,
NumPy 2.5.5, best of three after warm-up). The SI-2019 oscillator partition
function gives 1.8450560502 eV/cell and 0.006058568024 eV/(cell K) at 300 K.
This closed form has no comparison time.

## Next to another program

**`suite.csv` is the plan.** One row per case, measured or not:

| Column | Holds |
| --- | --- |
| `case` | the name of the case without the backend |
| `roadmap` | the capability it times, as `molci roadmap find` prints it |
| `program` | the program to compare with |
| `options` | what `atv_perf run` needs besides `--case`; empty if the defaults fit |

**`results.csv` holds every result.** One row per case and backend, times in seconds:

| Column | Holds |
| --- | --- |
| `case`, `backend` | the case, `cpu` or `cuda` |
| `system` | the input, in a few words |
| `threads` | CPU threads, the same for both programs |
| `machine` | the CPU, and the GPU if one was used |
| `seconds` | the best sample of Atomiverse |
| `reference` | the other program and its version |
| `reference_seconds` | its best time for the same work, **always on the CPU** |
| `speedup` | `reference_seconds / seconds`; 2 is twice as fast |
| `commit`, `date` | the Atomiverse commit and the day |

`python3 benchmarks/suite.py status` lists what has a native case and a result.

To add or renew a result:

1. `python3 benchmarks/suite.py command scf.rhf` prints the `atv_perf` calls of a
   case, on eight threads unless its `options` say otherwise. For serial BLAS with
   parallel OpenMP, start `options` with `OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1`
   and omit `--threads`, which sets both counts.
2. Give the other program the same input, cutoffs and convergence, on one machine in one job.
3. Check that the results agree within the tolerance of the unit test. A wrong answer has no time.
4. Alternate the two programs, five warm runs each, and take the best time of each.
5. Write the row, also when Atomiverse is slower:

   ```bash
   python3 benchmarks/suite.py add scf.rhf-cpu.json --system "16 waters, STO-3G" \
       --reference "PySCF 2.15.1" --reference-seconds 1.84
   ```

   It takes the rest from the file and replaces the old row. It refuses a wrong
   answer, a profiled run, fewer than five samples and a build with uncommitted changes.

Every merge into `master` draws the picture from `results.csv`
([`readme.yml`](../.github/workflows/readme.yml)). Its large numbers are medians.
Slower work is normally not merged, so the picture shows what passed, not every attempt.

The rows up to 2026-12-29 come from the records of the work that added each
capability. Those kept the ratio only, so `seconds` is empty, and `system` and
`threads` where the record did not say. Measure them again first; from then on a
row needs every column.

## Rules

1. A component gets one row in `perf/components/catalog.h`, or in the file of its
   backend. One CPU call of a quantum chemistry method gets one row in
   `perf/scf/calls_cpu.cpp`. Any other benchmark is an `ATV_PERF_CASE` in a source listed
   by one `atv_perf_cases()` line of `perf/cases.cmake`. Only programs that cannot share
   a process stay apart.
2. A case checks its result (a constant of another program, the CPU twin or an
   invariant) before its time counts.
3. Nothing here runs, installs or reads another program. Run it yourself.
4. Raw results are never committed. Write them under `build/` or outside the tree. Only
   the row of `results.csv` is.
