# Atomiverse Instructions for AI Coding Agents

This file is the compact core that every agent reads first. The rules and steps for one
kind of work are in the skills under `.agents/skills/`, the mechanisms behind them in
`docs/developer/`. The [index](#task-specific-guides) at the end says what to read:
read the matching skill BEFORE changing files in its area.

Each rule stands in one place. Run commands from the repository root.

## What This Is

Atomiverse is an engine for multiscale, multiphysics atomistic simulation: classical MD,
Monte Carlo, geometry optimization, vibrations and electronic structure (Gaussian SCF,
plane-wave DFT, GPW, NDDO, DFTB/xTB) as one staged loop over one system object. C++20 with
two backends, CPU and CUDA (the CUDA sources also compile for AMD GPUs with HIP), a nanobind
Python package on top and a Rust toolchain for the bridge to molpy.

| Path | What |
|---|---|
| `include/atomiverse/`, `src/` | mirrored headers and sources: `cpu/`, `cuda/`, and what both read (`core/`, `electronic/`, `potentials/`, `semiempirical/`, `portable/`) |
| `app/`, `python/` | the `atomiverse` CLI; the bindings, the Python package and its tests |
| `tests/` | unit tests only: a program per module, `atv_tests_<module>` and `atv_tests_cuda_<module>` |
| `regressions/` | end-to-end checks of physical principles, one file per principle |
| `benchmarks/` | `atv_perf`, the timing of Atomiverse itself, and `results.csv`, the only results in git |
| `examples/` | API examples in C++, Python and for the CLI; checks compile the C++ ones and run none |
| `docs/` | the manual; `docs/roadmap/` is the only place that says what works on which backend |
| `cmake/AtvModules.cmake` | the modules of the library and what each may use |
| `cmake/`, `CMakePresets.json` | the `ATV_BUILD_<DOMAIN>` options and their dependencies |
| `.github/` | what a commit, a push and `master` check |

**molpy** (MolCrafts/molpy) supplies the Frame, file I/O and analysis. The engine measures;
molpy analyzes and stores, and never imports Atomiverse.

## Build and Test

```bash
python3 .github/check.py changed                       # while you work: the modules that the branch changes, nothing else
cmake --workflow --preset cpu-unit                     # configure, build, run the classical unit tests
ctest --preset cpu-unit -R '^ForceConverged\.'         # a subset by name
python3 .github/check.py cpp python regressions        # the complete CPU tests as CI runs them
python3 .github/check.py cuda                          # the CUDA tests, on a machine with a GPU
```

- A checkout of molpy must be at `../molpy` or in `ATV_MOLPY_PATH`. `check.py` fetches its own.
- While you work, compile and test only the modules you change: `check.py changed`. Never build
  `all`, `atomiverse`, `atv_tests` or `atv_tests_cuda` for that. The push runs the rest.
- A unit test takes at most 10 seconds. `tests/` holds no complete solve, no timing, no
  source scan and no call of another program.
- Prove a number once, in a C++ unit test. Tests of an interface (Python, CLI) check that
  the call works, units and results arrive and errors are raised, on the smallest input.
- Never skip a test, weaken an assertion or widen a tolerance to make a check pass.

## Continuous Integration

Install the hooks once per clone:

```bash
uv tool install git+https://github.com/MolCrafts/molcrafts-ci@v1    # provides molci
uvx pre-commit install
```

| When | What runs |
|---|---|
| commit, merge | formatters and linters on the changed files (`.pre-commit-config.yaml`) |
| push | `molci push`: every check of `.github/ci.toml` that the push can break |
| pull request into `master`, push to `master` | all of them on GitHub; on `master` also macOS |

- Never bypass a hook with `--no-verify`. If a hook fails or changes a file, the commit was
  not made: fix, stage and commit again.
- What passed is not repeated. Do not run the push checks by hand before a push.
- `python3 .github/check.py <name>` repeats one check. What each covers and how to read a
  failure: skill `atomiverse-build`.

## General Conventions

- **Design from the published method.** `src/`, `include/` and `python/src/` name the method,
  equation or paper, never another program, and carry no copyright line or licence notice
  (hook `program-names`). Code that reads or writes a file format may name that format; add
  a new one to `FORMAT_FILES` and `FORMAT_NAMES` in `.github/check_program_names.py`. Other
  programs are numerical references only, in `tests/` and `benchmarks/`.
- **Set one value, derive the rest.** No writable public member or attribute in a class with
  behavior, no `*Config` bag, no factory function. This holds in C++ and Python.
- **No silent fallback.** Unsupported input, a missing neighbor list or a missing column is
  an error that says what to do.
- **No backward compatibility:** no shims, aliases or deprecated forwarding.
- **Precision** is stated by a name. Floating point: `StorageReal` for a per-atom column,
  never `double`. Integers: `LocalInt`, `TagInt`, `ImageInt`, `BigInt` by their role; step
  counters are `BigInt`. `Real` and `Int` do not exist.
- **Portable repository.** No host name, internal address, mirror, proxy, module or partition
  of a site. Set them in the environment of the machine. Notes for one machine or person go
  into an untracked file, never into these guides.
- **No leftovers.** No commented-out code, debugging output, logs or evidence files of a run.
- **Text** is for scientists who may be new to programming or to chemistry: plain words,
  short sentences, units with every number. These guides are 7-bit ASCII.

### Lists that many branches extend

Two branches must never edit the same line. Add one line at its sorted place to the list
file; `.gitattributes` names them all. Never repeat such a list, and never write its count.

## Development Workflow

- Branch from `dev`. `dev` takes direct pushes; without write access open a pull request
  into `dev`. `master` is the released state and takes only pull requests from `dev`.
- Never rewrite history that has been pushed: no force-push, no amend or rebase of a
  published branch. Merge instead.
- Commit, push, submit jobs or publish only when asked. These guides do not authorize it.
- **No silent debt.** Fix a bug, failing test or broken invariant in what you touch or depend
  on if it is local; otherwise report `path:line`. "It was there before" is no reason to
  leave it. Say in the summary what was found, fixed and still blocks.
- **A bug is rarely alone.** After finding the cause, check the twin on the other backend,
  the sibling styles and the bindings for the same code shape, and fix them together.
- A finding of a tool or of another agent is a lead, not a fact: reproduce it first.
- A new capability is complete with its unit test, its row in `regressions/`, its page or API
  entry and its mark in the roadmap, all in the same change.

## Task-Specific Guides

| Working on | Read |
|---|---|
| C++ in `include/`, `src/`, `app/`; bindings and package in `python/src/`; adding a method | skill `atomiverse-source` |
| anything under a `cuda/` directory, `*.cu`, `*.cuh` | skill `atomiverse-cuda`, after `atomiverse-source` |
| `CMakeLists.txt`, `cmake/`, presets, compilers, `.github/`, a red check | skill `atomiverse-build` |
| `tests/`, `python/tests/`, `regressions/` | skill `atomiverse-test` |
| batch jobs, MPI or multi-GPU runs, profiling on a GPU node | skill `atomiverse-cluster` |
| `docs/`, `zensical.toml`, API comments, roadmap marks | skill `atomiverse-docs` |
| version, tag, wheel, PyPI | skill `atomiverse-release` |
| timing cases and comparisons with other programs | `benchmarks/README.md`, `docs/developer/profiling.md` |
| the Frame, its columns and the molpy boundary | `docs/developer/frame-architecture.md` |
| drivers, phases, components, ghost data, CUDA execution | `docs/developer/project-contract.md` |
| a step-by-step example of a new integrator, minimizer or mixer | `docs/developer/extending-cpu-subsystems.md` |
| units and conversions | `docs/developer/unit-contract.md` |

## Changing These Guides

Skills follow the [Agent Skills specification](https://agentskills.io/specification). Keep
this file a core: a rule that matters in one area only belongs in the skill of that area,
an explanation in `docs/developer/`. Write a rule as an instruction with its reason or the
check that enforces it, and leave out what an agent does right without it. Name files of
the repository from its root in backticks; link only files inside the same skill.

## Trust These Instructions

They are checked against the code. Search further only when a command fails or a guide
contradicts what you see; then fix the guide in the same change.
