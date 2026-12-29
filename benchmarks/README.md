# Benchmarks

Timing and profiles of Atomiverse itself. Nothing here runs, installs or reads
another program, and nothing is registered with CTest.

```text
benchmarks/
  perf/         the native cases (C++ and CUDA), one executable: atv_perf
```

| Question | Where it is answered |
| --- | --- |
| How fast is it, and did a change make it faster? | here |
| Is one function or component right? | `tests/`, `python/tests/` (values of other programs are constants there) |
| Does a whole calculation obey physics and chemistry? | [`regressions/`](../regressions/README.md) |

## Use

Build with `-DATV_BUILD_BENCHMARKS=ON`, then:

```bash
build/perf/bin/atv_perf list
build/perf/bin/atv_perf run --case md.lj-cpu --threads 1 --json before.json
```

The cases, their options and their checks are in [`perf/README.md`](perf/README.md),
the way to measure, compare and profile in
[`docs/developer/profiling.md`](../docs/developer/profiling.md).

## Rules

1. A component gets one row in `perf/components/catalog.h`. Any other benchmark is an `ATV_PERF_CASE` in a source listed by one `atv_perf_cases()`
   line of `perf/cases.cmake`. Only programs that cannot share a process stay apart.
2. A case checks its result (a constant of another program, the CPU twin or an
   invariant) before its time counts.
3. To compare with another program, run that program yourself on the same input. A
   text may quote the number with the program, its version and the hardware.
4. Results are never committed. Write them under `build/` or outside the tree.
