---
name: atomiverse-build
description: >-
  Configure and build Atomiverse, choose presets, compilers and ATV_BUILD_* options, add a
  domain option, and find the cause of a failed commit hook, push check or GitHub check. Use for
  CMakeLists.txt, cmake/, CMakePresets.json, .github/ and .pre-commit-config.yaml.
compatibility: >-
  Requires CMake 3.25+, Ninja, a C++20 compiler, Rust, BLAS/LAPACK, a molpy checkout and uv.
  FFTW3 is needed for plane waves, GPW, PME and PPPM.
---

# Build and check Atomiverse

The options, compiler examples and container images are in
`docs/developer/project-contract.md`, "Build & test".

## Build

- **Always configure through a preset or a new build directory.** Use a separate directory
  for each compiler and each backend; a changed compiler in an old tree is ignored.
- `cpu-unit` builds the classical domains, `cpu-unit-all` adds HF, plane waves, GPW and KSpace,
  `cuda-unit` and `hip-unit` the GPU code. The CPU presets share `build/`: run them one after
  the other. `cmake --list-presets=all` prints them.
- The bridge (`molcxx`) and the wheel of molpy must come from the same checkout and the same
  Rust. CI uses `MOLPY_COMMIT` of `.github/ci.toml`.
- C++ is compiled with `-march=native`. For another machine set `ATV_CPU_ARCH`.
- Install `ccache` and `lld`: worktrees then share compiled objects and link faster.
- After a change of a class layout, rebuild everything that includes it. A binary with mixed
  layouts gives numbers that mean nothing.

## One module

`cmake/AtvModules.cmake` splits the library into modules and says what each may use.
`atv_tests_<module>` compiles its module, what that uses and its tests;
`atv_tests_cuda_<module>` does the same for its CUDA code.

```bash
python3 .github/check.py changed             # configures build/check once, then every module the branch changes
cmake --build <tree> --target atv_tests_scf  # one module in a configured tree
ctest --test-dir <tree> -L '^scf$'           # its tests; -R '^RKS\.' one suite
```

- **A use that `USES` does not name fails to link.** Move the shared code to the lower module.
  Add the name only where the use belongs, and never make a cycle.
- A test that needs several modules together goes into `test_<class>_hybrid.cpp`, module
  `classical` or `hybrid`, so that the module's own tests stay small.
- Do not switch `ATV_BUILD_<DOMAIN>` to save time: another set of options compiles everything
  again.
- `changed` tests the changed modules, not those that use them. The push does that.

## Toolchains

On Linux use **GCC 15.2** or **Clang 23.1.8**, with **clang-format** and **clang-tidy 23.1.8**
for either. Set `CC` and `CXX` before the first configure, check which compiler CMake
reports and name its full version with every result. A change for one compiler is checked
with both. Apple Clang is another compiler: name it separately.

## Options

- Every method domain has its own `ATV_BUILD_<DOMAIN>`. OFF removes its sources, headers,
  tests and regressions.
- **To add a domain:** declare the option in `cmake/AtvProductModules.cmake`, state what it needs
  with `atv_force_on`, put its sources and tests under it, and build once with only this
  domain ON and once with it OFF. All in the change that adds the domain.
- molpy is derived: a product turns `ATV_BUILD_MOLPY` on, never the other way round. No
  probe of the system decides which sources are built.

## Checks

`.github/ci.toml` says which paths start a check, `.github/check.py` what it does.

| `check.py` | What it does |
|---|---|
| `changed` | while you work: compiles and tests the modules that the branch changes |
| `cpp`, `python`, `regressions` | build in `build/check`, unit tests and examples, Python tests, physics |
| `tidy` | clang-tidy on every C++ file that git shows as changed since it last passed, and on all that include one; on a push the changed lines only |
| `tidy-cuda` | clang-tidy on the `.cu` files; by hand, needs the CUDA toolkit |
| `sanitize` | the unit tests with AddressSanitizer and UndefinedBehaviorSanitizer |
| `mpi` | builds with MPI and runs the multi-rank tests |
| `float` | compiles with single-precision atom columns; runs nothing |
| `docs`, `package`, `versions` | the manual, the wheel and sdist, the pinned versions |
| `cuda` | the CUDA tests; by hand, needs a GPU |

`tidy` compares with `master`. It reads every file again when `.clang-tidy`, the version of
clang-tidy or `MOLPY_COMMIT` changes, but does not notice a change of the compiler flags:
after one, start the workflow `test` by hand, which has no commit to compare with.

## Finding the cause of a red check

1. Take the first error of the log, not the last. Repeat that check alone.
2. Then look at what is special about it:

   | Failed only in | Look for |
   |---|---|
   | `mpi` | a parameter or branch that a build without MPI does not see |
   | `float` | a column type spelled `double` instead of `StorageReal` |
   | `sanitize` | an index past the end, a read of freed memory, an overflow of a signed integer |
   | macOS | `long double`, a header that Linux includes by accident, another contraction of `a*b + c` |
   | GitHub, not here | the compiler version, or warnings that depend on `-march` |

3. Fix the cause. A longer time limit, a skip or a wider tolerance is not a fix.

## Gotchas

- `libopenblas.so.0` or `GLIBCXX` not found at run time: the libraries of the compiler are on
  the link path only. Add them to `LD_LIBRARY_PATH`.
- Sources that are copied into a build tree in use must not keep older timestamps, or the
  changed files are not compiled.
- Two worktrees have separate `build/check` directories; two checks in one worktree do not.
