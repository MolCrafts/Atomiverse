---
name: atomiverse-test
description: >-
  Write, select and debug Atomiverse GoogleTest, CTest and pytest cases. Use for files in tests/,
  python/tests/ or regressions/, reference numbers and tolerances, failing CMake presets, and
  end-to-end physics checks.
compatibility: >-
  Run in an Atomiverse checkout. Presets need CMake 3.25+, a C++20 toolchain, Rust and local molpy.
  Python tests use Python 3.12+, pytest, molpy and the installed Atomiverse package. CI uses uv.
---

# Test Atomiverse

## Choose the place

| Question | Where | What |
|---|---|---|
| Is one function or method right? | `tests/` | one GoogleTest per function and direction |
| Does the Python interface work? | `python/tests/` | pytest on the smallest input; no number that C++ has proven |
| Does a whole calculation obey physics? | `regressions/` | a row in `catalog.py` or in `ROWS` of the principle, and one in `suite.csv`; rules in `regressions/README.md` |
| How fast is it? | `benchmarks/perf/` | an `atv_perf` case; rules in `benchmarks/README.md` |

Before writing a unit test, read [the authoring rules](references/writing-tests.md): file and
suite names, registration, GPU counts and MPI ranks.

## Hard rules

- **`tests/` holds unit tests only:** no complete solve, convergence loop, trajectory, timing,
  source scan or style check. A test takes at most 10 seconds with one OpenMP thread.
- **Reference numbers are independent.** Use an analytic value, a cited paper, another program
  (name, version, input and output line) or a CPU twin with the same Hamiltonian and
  settings. Not independent: earlier output of Atomiverse, a finite difference of Atomiverse
  alone, a NumPy copy of the formula.
- **Nothing here installs or runs another program.** Its numbers are constants. Large tables
  are in `tests/data/reference/*.npy`, read through `tests/support/reference.h`.
- **No skip at run time and no opt-in switch.** Register only what the build supports.
- **One file per principle in `regressions/`,** one row per method. Numbers of other programs
  belong to the unit tests.
- **A tolerance follows from the numerical method:** step, threshold, grid or statistics.
  Never widen it until a test passes.

## Run the smallest selection

While you develop, compile and test the module you change and nothing else: skill
`atomiverse-build`, "One module". The steps below run whole domains.

1. Configure and build with the preset of the domain, then select by name. Expect tests to be
   listed; `--no-tests=error` makes an empty selection fail.

   ```bash
   cmake --preset cpu-unit &&
     cmake --build --preset cpu-unit &&
     ctest --preset cpu-unit -N -R '^ForceConverged\.' &&
     ctest --preset cpu-unit --no-tests=error -R '^ForceConverged\.'
   ```

2. The preset `cpu-unit-hf` filters names and omits suites such as `KRHF`. Name those in the
   configured tree:

   ```bash
   cmake --preset cpu-unit-hf &&
     cmake --build --preset cpu-unit-hf &&
     ctest --test-dir build --no-tests=error --output-on-failure -R '^KRHF\.'
   ```

3. `cpu-unit-pw`, `cpu-unit-gpw` and `cpu-unit-kspace` only configure. Build and test their
   directory yourself:

   ```bash
   cmake --preset cpu-unit-pw -B build-pw &&
     cmake --build build-pw &&
     ctest --test-dir build-pw -j 8 --no-tests=error --output-on-failure -R '^PW\.'
   ```

4. Python tests need the native package. Check it first; without it pytest skips every
   compute test and still succeeds:

   ```bash
   python -I -c 'from atomiverse._binding import require_cpp; require_cpp()' &&
     python -m pytest -q -rs python/tests/test_scf.py
   ```

   `python -m pytest -q -rs regressions` runs the physics. `python3 .github/check.py python` and
   `regressions` build everything themselves, as CI does.
5. CUDA tests: skill `atomiverse-cuda`. MPI, several GPUs and batch jobs: skill
   `atomiverse-cluster`. `hip-unit` has no test preset; check what it built first.

## Check the evidence

- For a bug, show that the new test fails with the bug and passes with the fix. Put the bug
  into a copy, not into the user's tree.
- An empty selection or a skip is not a pass. Look at the build options, the filter, the
  devices and the reasons that pytest prints.
- Report the backend, compiler with version, configuration, command, the numbers of selected
  and passed tests, skips and the first failure. Say what was not run.

## Gotchas

- A test that times out only under `ctest` may be blocked by its own output: `ctest` reads
  slowly and a full pipe stops the process. Turn the report off with
  `enable_profiling(ProfileLevel::off)`.
- On a busy machine lower the number of parallel tests before you look for a slow test.
- In a build with CPU and CUDA, `ctest` puts `cpu.` before the names of the CPU tests. The names
  inside GoogleTest stay the same.
- The tolerances are for the double-precision build. `check.py float` only compiles.
- Start a force check away from a minimum and from symmetry. There a wrong force is zero too.
- Leave `OMP_PROC_BIND` and `OMP_PLACES` unset for paths that spend their time in BLAS.
