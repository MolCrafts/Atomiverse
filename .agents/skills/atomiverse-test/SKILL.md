---
name: atomiverse-test
description: >-
  Write, select and debug Atomiverse GoogleTest, CTest and pytest cases. Use for unit tests, failing
  CMake presets, Python bindings or end-to-end physics checks in regressions/.
compatibility: >-
  Run in an Atomiverse checkout. Presets need CMake 3.25+, a C++20 toolchain, Rust and local molpy.
  Python tests use Python 3.12+, pytest, molpy and the installed Atomiverse package. CI uses uv.
---

# Test Atomiverse

Start with the changed function, the expected behaviour and the backend.
Check [Testing](../../../AGENTS.md#testing) and run commands at the repository root.

## Choose the check

| Question | Where to work | What to check |
| --- | --- | --- |
| Does one method behave correctly? | `tests/` | One GoogleTest per function and direction |
| Does the Python surface behave correctly? | `python/tests/` | pytest against the matching installed build |
| Does a complete calculation obey a physical principle? | [Regression rules](../../../regressions/README.md) | Add a row to `catalog.py` or the principle's `ROWS`, and one to `suite.csv` |
| How fast is it? | `benchmarks/perf/` | Use `atv_perf` separately from CTest |

For new unit tests, follow [the authoring rules](references/writing-tests.md).
Never register source scans, full solves, timing or other engines with CTest.

## Run the smallest relevant selection

Select the [development toolchain](../../../AGENTS.md#development-toolchains)
before configuring. When comparing compilers, use a separate `-B` directory
for each and pass it to both `cmake --build` and `ctest --test-dir`.
The [build examples](../../../docs/developer/project-contract.md#compiler-selection)
show how to verify the compiler in each tree.

1. Check `cmake --list-presets=all` against [the preset definitions](../../../CMakePresets.json).
   Use the domain's dependency closure. Presets use `../molpy`. For a different checkout,
   pass `-DATV_MOLPY_PATH="$ATV_MOLPY_PATH"` at configure time and build the molpy
   wheel and CXX bridge from that same tree. Use separate configure, build and test
   commands for overrides. Rebuild all consumers after a layout change.
2. During development build and run the module you change, nothing else:
   `python3 .github/check.py changed`, or in a configured tree
   `cmake --build <tree> --target atv_tests_<module>` and `ctest --test-dir <tree> -L <module>`
   ([modules](../../../cmake/AtvModules.cmake)). For the complete classical suite run `cmake --workflow --preset cpu-unit`. The
   `cpu-unit-hf` workflow filters test names. Use `cpu-unit-all` to enable HF,
   PW, GPW and KSpace together. These workflows share `build/`, so run
   them sequentially. Use a separate build tree for concurrent configurations.
3. To reproduce a single failure, list the discovered tests after building.
   For example, to check the force convergence criterion, expect a nonempty
   selection in `ForceConverged` and a successful exit.

   ```bash
   cmake --preset cpu-unit &&
     cmake --build --preset cpu-unit &&
     ctest --preset cpu-unit -N -R '^ForceConverged\.' &&
     ctest --preset cpu-unit --no-tests=error -R '^ForceConverged\.'
   ```

   For HF, check the exact suite name. The preset's case-sensitive filter
   omits suites such as `KRHF`. Target those directly in the configured tree.

   ```bash
   cmake --preset cpu-unit-hf &&
     cmake --build --preset cpu-unit-hf &&
     ctest --test-dir build --no-tests=error --output-on-failure -R '^KRHF\.'
   ```

4. `cpu-unit-pw`, `cpu-unit-gpw` and `cpu-unit-kspace` are configure-only.
   Build and test the resulting directory directly. For example, to run PW tests
   with FFTW3 available, use the following commands.

   ```bash
   cmake --preset cpu-unit-pw -B build-pw &&
     cmake --build build-pw &&
     ctest --test-dir build-pw -j 8 --no-tests=error --output-on-failure -R '^PW\.'
   ```

5. Run the CUDA tests on a host with a GPU. During development build
   `atv_tests_cuda_<module>` and run `ctest -L cuda_<module>`; `check.py changed` does it
   where `nvcc` is installed. `atv_tests_cuda` builds them all. For the complete suite use
   `cmake --workflow --preset cuda-unit` or `python3 .github/check.py cuda` there. For batch jobs, multi-GPU or MPI
   follow [atomiverse-cluster](../atomiverse-cluster/SKILL.md).
   In a mixed build, CTest prefixes CPU GoogleTest names with `cpu.` to avoid
   collisions. GPU names and native GoogleTest filters stay unchanged.
   For HIP, `hip-unit` and `hip-unit-all` have configure and build presets only.
   Use a separate ROCm tree with CUDA disabled. Check which targets the preset
   built before running CTest there.
6. Install the matching wheel and dependencies first. Even pure-import tests
   load [pytest fixtures](../../../python/tests/conftest.py) that import molpy.
   Run `python -m pytest -q -rs python/tests/test_pure_import.py`
   for pure imports, or select the relevant compute file in `python/tests/`.
   For compute tests first verify `python -I -c 'from atomiverse._binding import require_cpp; require_cpp()'`.
   A missing extension can skip all compute cases. For physics regressions run
   `python -m pytest -q -rs regressions` with the native package installed.
   To reproduce CI with its own dependencies use `python3 .github/check.py python`
   or `python3 .github/check.py regressions`.

7. Use `python3 .github/check.py float` to check that single-precision atom
   columns compile. Run numerical tests in the double-precision build that
   their tolerances assume.

## Check the evidence

- For a bug fix, show the new case fails on the faulty behaviour and passes on
  the fix. Use a pre-fix run or an isolated copy for a negative control. Preserve
  the user's edits and remove any deliberate fault from the copy.
- If nothing ran, inspect the build flags, CTest filters, available devices and
  pytest skip reasons. Never count an empty selection as a pass. Reduce
  parallelism on a busy host before investigating a 10-second unit timeout.
- Report the backend, compiler and version, configuration, command, selected and passed counts, skips
  and first failure. State which suites remain unverified. Keep assertions and
  physically justified tolerances intact.
