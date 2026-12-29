# Benchmarks

How fast Atomiverse is, by itself and next to other programs.

```text
benchmarks/
  perf/         the native cases (C++ and CUDA), one executable: atv_perf
  speed.csv     how many times as fast as another program, one row per case
  speed.py      checks speed.csv and draws the picture of the main README
```

| Question | Where it is answered |
| --- | --- |
| How fast is it, and did a change make it faster? | `perf/` |
| How fast is it next to another program? | `speed.csv` |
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
| **Loop** | a fixed number of steps of a driver that is built and warm | 32,768 atoms or more, 100 steps | `steady_loop`, or `difference` when the setup must cancel | `md.lj-cluster` |
| **Call** | one complete public call, from a fresh Frame to its result | the smallest molecule or cell that takes 0.1 s or more | `warm_e2e` | `scf.mp2-cpu` |

- **Too small for a case:** a loop, a function or a phase inside a component. Its
  time is in the [profile](../docs/developer/profiling.md) of the case around it.
- **Too large for a case:** a workflow of several calls. Time each call.
- **Not a new case:** another molecule or option is a *variant*, another number of
  atoms is `--size`. One variant and one size are reported. Some older
  cases have a smaller default than the table asks for; give them `--size`.
- **Two backends are two cases** with one name, `-cpu` and `-cuda`, the same input
  and the same check.
- **One sample** takes between 0.1 s and 2 min. A case runs one warm-up and five samples.

## Use

Build with `-DATV_BUILD_BENCHMARKS=ON`, then:

```bash
build/perf/bin/atv_perf list
build/perf/bin/atv_perf run --case md.lj-cpu --threads 1 --json before.json
```

The cases, their options and their checks are in [`perf/README.md`](perf/README.md),
the way to measure, compare and profile in
[`docs/developer/profiling.md`](../docs/developer/profiling.md).

## Next to another program

`speed.csv` has one row per case, both backends in the same row:

| Column | Holds |
| --- | --- |
| `case` | the name of the case, without `-cpu` or `-cuda` |
| `field` | the row of the picture |
| `reference` | the other program and its version |
| `system` | the input, in a few words |
| `threads` | CPU threads, the same for both programs |
| `cpu` | time of the other program / time of Atomiverse on CPU; 2 is twice as fast |
| `gpu` | the same time of the other program, **on the CPU** / time of Atomiverse on one GPU |

To add or renew a row:

1. Give both programs the same input, cutoffs and convergence, on one machine in one job.
2. Check that the results agree within the tolerance of the unit test. A wrong answer has no time.
3. Alternate the two programs, five warm runs each, and take the best time of each.
4. Write the row, also when Atomiverse is slower. Replace the row of the case, never add a second.
5. Run `python3 benchmarks/speed.py --check`.

Every merge into `master` draws the picture from the table
([`readme.yml`](../.github/workflows/readme.yml)). Its large numbers are medians.
Slower work is normally not merged, so the picture shows what passed, not every attempt.

The rows up to 2026-12-29 come from the records of the work that added each
capability and carry its name. Where `system` or `threads` is empty, the record
did not say. Measure those again first.

## Rules

1. A component gets one row in `perf/components/catalog.h`. Any other benchmark is an
   `ATV_PERF_CASE` in a source listed by one `atv_perf_cases()` line of `perf/cases.cmake`.
   Only programs that cannot share a process stay apart.
2. A case checks its result (a constant of another program, the CPU twin or an
   invariant) before its time counts.
3. Nothing here runs, installs or reads another program. Run it yourself.
4. Raw results are never committed. Write them under `build/` or outside the tree. Only
   the ratio goes into `speed.csv`.
