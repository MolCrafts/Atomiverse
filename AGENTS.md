# AGENTS.md — Atomiverse

The rules of this repository, each stated once, here. Step-by-step procedures are in
`.agents/skills/`; the mechanisms behind the rules are in
[`docs/developer/project-contract.md`](docs/developer/project-contract.md) and the other
pages of `docs/developer/`.

Run commands from the repository root unless the guide specifies otherwise.

| Task | Guide |
| --- | --- |
| Write, select or diagnose unit tests and physics regressions | [atomiverse-test](.agents/skills/atomiverse-test/SKILL.md) |
| Prepare a batch job, run CUDA or MPI tests, or profile on a GPU | [atomiverse-cluster](.agents/skills/atomiverse-cluster/SKILL.md) |
| Edit the manual, API reference or roadmap and check the site | [atomiverse-docs](.agents/skills/atomiverse-docs/SKILL.md) |
| Bump a version, rehearse packaging or publish a release | [atomiverse-release](.agents/skills/atomiverse-release/SKILL.md) |

Combine guides as needed. For a CUDA test, use the test guide to select the
case and the cluster guide to run it. For a release rehearsal, stop at local
checks. The guides do not authorize job submissions, pushes or publication.

## What this is

Atomiverse is an engine for multiscale, multiphysics atomistic simulation:
classical MD, Monte Carlo, geometry optimization, vibrational analysis and
electronic structure (Gaussian SCF, plane-wave DFT, GPW, NDDO, DFTB/xTB) as
one staged loop over one system object. Static finite elements
(`cpu/finite_element/`) solve `K u = f` on a mesh and have no loop; `ElasticSolid`
and `ContinuumTie` (`cpu/multiscale/`) move an elastic mesh with the atoms of an
MD run. C++20, namespace `ATV::`, with a
nanobind Python package on top and a Rust toolchain for the molpy CXX bridge.
Two backends, CPU and CUDA, sit behind one Driver/Component/Frame API.
`ATV_BUILD_HIP` compiles the CUDA sources for AMD GPUs.

| Path | What |
|---|---|
| `include/atomiverse/`, `src/` | mirrored header / implementation trees: `cpu/`, `cuda/`, and what both read: `core/`, `electronic/`, `potentials/`, `semiempirical/`, `portable/` |
| `tests/` | unit tests only (gtest `atv_tests_<module>`, `atv_tests_cuda_<module>`, `atv_tests_mpi`) |
| `regressions/` | end-to-end checks with `pytest regressions`, one file per principle; `suite.csv` names every case and its roadmap row, as described in [the regression guide](regressions/README.md) |
| `benchmarks/` | timing of Atomiverse itself: one program, `atv_perf`, with one case per driver or component (`ATV_PERF_CASE`); no other program runs here; never registered with ctest; `suite.csv` says what is timed next to other programs and `results.csv`, the only results in git, how fast it was: work that was timed against one renews its row with `suite.py add` in the same commit ([the unit of a case](benchmarks/README.md#the-unit-one-case)) |
| `examples/` | API examples by audience: `cpp/` (numbered), `python/`, `cli/`, `extensions/`; compiled by the unit gate, never run by it |
| `docs/` + `zensical.toml` | the manual (Zensical); `docs/roadmap/` is the **only** place that states what is implemented on which backend |
| `app/`, `python/` | the `atomiverse` CLI and the nanobind wheel (`python/tests/` for Python tests) |
| `.github/`, `.agents/skills/` | what a commit, a push and `master` check; task guides and batch-job templates |
| `cmake/AtvModules.cmake` | the modules of the library and what each may use: a build of one compiles nothing of the others |
| `cmake/AtvProductModules.cmake` | the `ATV_BUILD_<DOMAIN>` flags and module DAG |

**molpy** (MolCrafts/molpy) supplies the Frame, I/O and analysis. The engine
*measures*; molpy *analyzes and stores*. Interactive builds use the local
checkout in `ATV_MOLPY_PATH` (default `../molpy`): the `molcxx/` bridge and
the `molpy/` wheel must come from that same checkout. CI checks molpy out
at `MOLPY_COMMIT` from `.github/ci.toml`; `.github/check.py` uses that commit to
reproduce CI. molpy never imports Atomiverse. Capsule names come from the linked
bridge (`molrs::frameref_capsule_name()`), are engine-private, and are never
inferred from package names; capsule validation remains required.

**Implementations and other programs.** Design every implementation for this project from
the published method; no rule asks for the algorithm, the code structure or the
output format of another program. Other programs are numerical references only, in
`tests/` and `benchmarks/`. `src/`, `include/` and
`python/src/` name the method, equation or paper, never a program: no program name
in a comment, message, identifier or file name, and no copyright line or licence
notice. One exception: code that reads or writes another program's files keeps the name
of that format (`cpu/io/lammps_data.h`, `load_lammps_data`), and texts elsewhere may say
"a LAMMPS data file". `.github/check_program_names.py` (a commit hook) lists the allowed
names; a new format reader or writer is added to its `FORMAT_FILES` and `FORMAT_NAMES`.

**Keep builds portable.** Keep site-specific host names, addresses, mirrors,
proxies, modules and partitions out of the repository, including the
[container images](docs/developer/project-contract.md#container-images).
Set them in the machine's environment.

## Design preferences

### Iron laws

Binding; enforced by this file and code review, never by grep gates
registered as tests.

1. **Tests are unit tests — nothing else** (see Testing).
2. **Frame is the only public token.** System state (positions, species,
   charges, masks/regions, topology, energies, forces, box, meta) lives on
   `Frame` = `blocks` + `meta` + `box`. Algorithm parameters live on the
   owning type; other components go in categorical slots (`set_evaluator`,
   `set_integrator`). `cpu::Context` / `cuda::Context`,
   `LaunchContext`, `SolverContext` and service slices are engine-private:
   users never define, fill, subclass or pass a Context, and never hand-drive
   Component lifecycle. No parallel `*System`, public `AtomList` or
   `SinglePoint` class.
3. **Set one value, derive the rest; no writable public members.** A class
   that computes takes its parameters as constructor arguments
   (`RHF{BasisSet::STO3G, charge, tol}`) or through `set_*` functions, and
   shows them through const getters.
   - A value that follows from others is computed from them unless the caller
     sets it (`residual_tol` from `tol`, occupations from the electron count).
     "Not set" is `std::optional`, never a magic 0.
   - One `set_*` takes the values that only make sense together
     (`set_k_points(MonkhorstPack{...})`), checks them there and then, and
     invalidates what was built from the old ones. No setter per field.
   - Choices that exclude each other are one value (`set_dispersion(D3{...})`),
     never several `bool`s.
   - Plain value types without state (`MonkhorstPack`, `D3`) keep public fields.
   - Python follows the same shape: properties are read-only, `set_*` changes them.
     clang-tidy refuses a public member in a class with state, a commit hook a
     writable attribute in the bindings and in the Python package.

   **No public Config bags, no factories.** Forbidden: `*Config` / nested `::Config`, `obj.param = …` after default
   construction as the parameter story, `make_*` / `build_*` / `create_*` /
   `*_config()` returning objects. Narrow exceptions: true free math with no
   owner, lookup-table constructors (`GthPotential(Element, name)`),
   subsystem-private logging/async infra, `ATV::make_binding`, the comm
   `make_*_plan` makers.
4. **Region and selection are Frame fields**, never `set_region` /
   `set_mask` / `set_links` / constructor index lists. A missing or invalid
   required field throws with a how-to. Derived membership is fine when it is
   a pure function of Frame data. Named exception: Gaussian SCF ghost indices
   (`MeanFieldMethod::set_ghost_atoms`).
5. **Frame columns are `span`, meta is `get`**: `frame.span(ColKey)`,
   `frame.meta.get(MetaKey)`. No `get_column`; pythonic names belong on
   nanobind.
6. **Composition over inheritance.** AIMD = `MD` + an electronic evaluator;
   QM/MM = the same + MM evaluators + a connection-layer evaluator — no
   `QmmmDriver`, no second MD. A new preset needs a genuinely new loop
   topology. Inheritance is `Concrete → Kind → Component`. A level more is
   allowed only where it states a contract that other code reads, or holds
   the state and steps its subclasses share (`Pair`, `KSpace`,
   `DistanceConstraints`, `MeanFieldMethod`); never for a category, nor for a
   class that only calls a public setter of its base. No category driver bases.
7. **One word and one verb per role**, the same on CPU, CUDA and in Python.
   *Evaluator*: a Frame in, its energy, forces or stress out, whatever the
   physics (`LJCut`, `RHF`, `GFN1`, `PW`). *Solver*: an algorithm that solves
   equations (`EigenSolver`, `PoissonSolver`, QEq's), never a method.
   A whole method has `calc_energy(frame)`, and `calc_forces(frame)` /
   `calc_stress(frame)` where it has them; an excited-state eigenproblem on a
   converged reference has `solve(n_states)`; `run` belongs to loops (`MD`,
   `Minimize`, `MC`, paths) and to analyses that yield no energy.
   No freestanding integral bag: integral state is private fields on the
   concrete method, rebuilt from Frame; builders take a non-owning
   `internal::IntegralView`.
8. **Every method domain has its own build flag** `ATV_BUILD_<DOMAIN>`; OFF
   excludes its sources, headers, tests and regressions. A new domain adds
   its flag in the same change. Dependencies live in the module DAG
   (`atv_force_on`). molpy is derived: products force `ATV_BUILD_MOLPY=ON`,
   never the inverse; no capability probe gates sources.
9. **No silent debt.** On finding an anti-pattern, failing test, broken
   invariant or clear bug in the surface you touch or depend on: fix it now
   if local, otherwise stop and report `path:line`. Never "pre-existing",
   never skip-mark, never weaken an assert, never land on known rot. Name it
   in the summary (found / fixed / blocking). Outranks "stay in scope" and
   "minimal diff".
10. **A CUDA loop stays on the device** (MD step, SCF iteration, line search,
    force body). State does not go to the host and back, and the host does not
    wait: no stream/event/device synchronize, no synchronous `cudaMemcpy` /
    `cudaMemset`, no D2H into pageable memory, no allocation, no host branch on a
    value computed this step. The device decides; the host gets output, faults
    and stop flags asynchronously. Only setup, the end-of-run retrieve and the
    error path may synchronize. The host may wait only on a host condition
    variable: for a free place in the capture buffer (`Component::before_launch`),
    or for an earlier chunk of steps to finish. The mechanism is in the
    contract, "CUDA execution".

### Defaults

- **OOP by default.** Domain concepts are types with methods
  (`NeighborList.build`); free functions only for true free operations.
- **Primitive, single-responsibility public APIs**: construct → configure →
  one concern → read result. No `run_everything` / `compute_all` /
  `pipeline` façade.
- **Inline until the second real use** (or until a unit test must target it).
- **No fallback values.** Lookup tables throw on unsupported input. A pair style
  needs a registered `NeighborList`; `build()` throws without one.
- **CPU and CUDA are written separately.** A CUDA class never inherits from or
  copies a CPU class; `core/` and the shared trees hold only the rules, tables and
  scalar laws that both read.
- **Hot-path data carry only fundamental physical quantities**, never
  indices, caches or derived maps.
- **No backward compatibility**: no shims, alias headers, deprecated
  forwarding or `#error` tombstones.
- **No analysis math in C++** on either backend; it belongs to molpy.
- **Known debt is not extended.** The contract lists it ("Known debt"); do not
  build on it.

### Conventions

- **Namespaces** `ATV`, `ATV::cpu`, `ATV::cuda`, `ATV::md`, `ATV::minimizer`,
  `ATV::sampling`, `ATV::path`, `ATV::scf`, `ATV::pw`, `ATV::evaluate`; code
  under `internal/` lives in the matching `internal` namespace.
- **Extensions**: CPU `.h`/`.cpp`, CUDA `.cuh`/`.cu`, core `.h`; CUDA-free
  bridge headers under `cuda/` keep `.h`.
- **Units** follow the run's unit style (`set_units` in C++, `units=` in
  Python). Frame results use the run style and electronic solvers convert at
  their native-unit boundaries. Public results with fixed units document them.
  See [`docs/developer/unit-contract.md`](docs/developer/unit-contract.md).
- **Precision**: state it or state the integer role (`LocalInt`, `TagInt`,
  `ImageInt`, `BigInt`); `Real`/`Int` do not exist. Step counters are
  `BigInt`.
- **SIMD is portable xsimd only**: no arch intrinsics, per-arch
  kernels or global `XTENSOR_USE_XSIMD`. A vectorized reduction lands only
  with a stated tolerance; never behind a loop-invariant branch.
- **Exchange–correlation**: native functionals agree with the reference library of
  the opt-in test (`ATV_BUILD_XC_ORACLE`) to 1e-12.
- **API naming**: `declare_*` = structure, `require_*` = dependency, `on_*` =
  event; never mix. Hand-written `static_cast<int>` over a Phase enum is
  banned; use `ATV::slot_of(phase)` and `ATV::make_binding(phase, order)`.
- **Directories**: each backend root holds directories only, full English
  names, mirrored across backends; a CPU-only domain is absent under `cuda/`,
  never renamed.
- **Messages** of the library go through `core/log.h`, never to `stderr` or `stdout`.
- **C++ style** follows Microsoft: `.clang-format` (their style, pointers at the
  type) and `.clang-tidy` (the checks of Microsoft's CCF, each deviation with its
  reason in the file). Zero findings and zero compiler warnings (`-Wall -Wextra
  -Wshadow`). `// NOLINT(<check>): <reason>` only for a false positive or a
  deliberate choice.

## Testing

Use [atomiverse-test](.agents/skills/atomiverse-test/SKILL.md) for test design,
registration, presets and reproduction commands.

- `tests/` holds single-function or single-method unit tests. Mirror the
  source layout, one file per source, one suite per class, one test per
  function and direction. Register each file once with `atv_unit_test` in
  `tests/unit_tests.cmake`. Only a distinct link line warrants its own
  executable. Python tests live in `python/tests/`.
- Keep complete solves, convergence loops, timing, source scans and style or
  architecture checks out of CTest. Read input data only from the repository
  at build and test time. Never add a runtime skip or opt-in gate for a
  registered test. Configure for real GPU counts and MPI ranks and assert
  those requirements. Gate OpenMP and ID width at compile time.
  In mixed builds CTest prefixes CPU GoogleTest names with `cpu.` to keep
  their labels separate from CUDA tests with the same suite and case.
- Ordinary unit presets allow 10 seconds per case and run up to eight at
  once. [The test definitions](tests/CMakeLists.txt) set one OpenMP thread
  per test or MPI rank by default. Reduce parallelism on a busy host.
- Pin independent numbers in unit tests. Give the program, version or SHA,
  input and output line, or cite the analytic or literature source. A CPU
  twin must use the same Hamiltonian and settings. Never install or run a
  reference engine from repository scripts. Prior Atomiverse output, an
  Atomiverse-only finite difference or a NumPy rewrite cannot serve as an
  independent oracle. Keep large tables in `tests/data/reference/*.npy` and
  read them through `tests/support/reference.h`.
- Check end-to-end physical principles with pytest in `regressions/`. Keep
  one file per principle. Add a row for a method. Leave other programs'
  numbers in unit tests.
- After a class-layout change rebuild every consuming translation unit.
  Mixed-layout binaries give no numerical evidence. Leave `OMP_PROC_BIND`
  and `OMP_PLACES` unset when timing BLAS-bound SCF, GPW, plane-wave or
  DFTB SCC paths.

## Build and gates

### Development toolchains

Use **GCC 15.2** (`gcc`, `g++`) for GNU builds and **Clang 23.1.8**
(`clang`, `clang++`) for LLVM builds on Linux. Use **clang-format 23.1.8**
and **clang-tidy 23.1.8** with either compiler. The hooks and Python CI
dependencies pin the tools independently of the compiler on `PATH`.

- Select the compilers before the first configure with a matching `CC`
  and `CXX` or a CMake toolchain file. Verify the compiler CMake selected.
  Use a fresh build directory when switching toolchains. For `check.py`, use separate
  worktrees to keep the fixed `build/check` paths independent. See the
  [build examples](docs/developer/project-contract.md#compiler-selection).
- Record the compiler family and full version with results. For compiler
  compatibility changes, check both toolchains and report any gaps.
  Identify platform-specific compilers such as Apple Clang separately.
  For CUDA, check that the installed toolkit supports the host compiler.

### Local checks and CI

Install `molci` with `uv tool install git+https://github.com/MolCrafts/molcrafts-ci@v1`
and run `uvx pre-commit install` once per clone. Commits and merges check their
own files. On push, `molci push` runs every [check](.github/ci.toml) that the push can
break, to the end, with clang-tidy on the changed C++ lines. What passed is not repeated.
C++, Python and physics regressions run together with
`python3 .github/check.py cpp python regressions` in `build/check`.
GitHub repeats them for `master`, on Linux and then macOS. Do not run the same
tests by hand before a push. Never bypass the hooks with `--no-verify`.

For CUDA, run `python3 .github/check.py cuda` on a GPU host or follow
[atomiverse-cluster](.agents/skills/atomiverse-cluster/SKILL.md) for a batch job.
A change to CUDA numerics also runs with `-DATV_CUDA_PREC_MODE=mixed` and
`-DATV_CUDA_PREC_MODE=single`.

| Tool | Files | When |
|---|---|---|
| clang-format, ruff, gersemi, shellcheck, typos | C++/CUDA, Python, CMake, shell, all text | every commit |
| Agent Skills and local links | guides and their supporting files | commit and merge, with batch selection checks on push and `master` |
| clang-tidy | C++; the changed lines, on `master` every file | push and `master` (`check.py tidy`) |
| clang-tidy on CUDA | every `.cu` file, read as clang reads the host side | by hand (`check.py tidy-cuda`; needs the CUDA toolkit, no GPU) |
| compiler warnings as errors | C++ | native `check.py` builds, except [GCC with sanitizers](cmake/AtvWarnings.cmake) |
| AddressSanitizer, UndefinedBehaviorSanitizer | the unit tests | push and `master` (`check.py sanitize`, `-DATV_SANITIZE=address,undefined`) |

Both also build with MPI and run the multi-rank tests (`check.py mpi`). A build without MPI
does not see that code: a parameter that looks unused there may be needed. They also compile
single-precision atom columns (`check.py float`): spell a column type `StorageReal`, never `double`.
`check.py versions` keeps the pins of `python/pyproject.toml` and the hooks together.
Worktrees share compiled objects through `ccache` and link with `lld`, when these are
installed.

**Compile and test only the module you work on.** The library is split into
[modules](cmake/AtvModules.cmake); `atv_tests_<module>` compiles its module, what that
uses, and its tests, and `atv_tests_cuda_<module>` does the same for its CUDA code.
Never build `all`, `atomiverse`, `atv_tests` or `atv_tests_cuda` during development:
the push does. In a configured tree:

```bash
cmake --build <tree> --target atv_tests_scf
ctest --test-dir <tree> -R '^RKS\.'          # the suites you touched; -L scf: the module
python3 .github/check.py changed             # configures build/check, then does it for every module the branch changes
```

A new use between modules fails to link. Move the shared code to the lower module;
widen `USES` only when that is where it belongs. Do not switch `ATV_BUILD_<DOMAIN>` to
save time: every other set of options compiles everything again. Check the
[presets](CMakePresets.json) and [build options](docs/developer/project-contract.md#build-options).
C++ defaults to `-march=native`. Build on the kind of CPU that runs the program
or set `ATV_CPU_ARCH` for the target machines.

### Lists that many branches extend

Two branches must never edit the same line. Add one line at its sorted place to the
list file (`.gitattributes` names them all). Never repeat a list, and never write its count.

Python names live at `atv.<category>.<name>` (`atv.potentials.pair.LJCut`, `atv.scf.RHF`) and
nowhere else; the package itself holds the categories, `Evaluate` and `single_point`. Write
`import atomiverse as atv` everywhere.

## Architecture

Pillars: **Driver** (owns the loop), **Component** (one single-step
operation), **Frame** (state). `core/` holds only what both backends name.

- **A Driver is a staged loop, not a category**: typed phase enum + iteration
  + termination policy. Presets (`MD`, `Minimize`, `MC`, `Evaluate`,
  `Hessian`, `PathDriver`) attach default criteria — defaults, not
  semantics. `EvaluateDriver` / `DynamicsDriver` / `OptimizeDriver` are never
  the answer.
- **Algorithms never judge themselves.** `LBFGS`/`CG` publish
  `ConvergenceMetrics`; a `Criterion` judges; a component may request a stop,
  never declare convergence. An `OutcomePolicy` (MC accept/reject) decides
  whether an iteration counts.
- **A method is concrete.** `RHF`, `UHF`, `RKS`, `AM1`, `PW`, `GpwDft`,
  `DFTB2` own their Hamiltonian, parameters and stages; no generic solver
  base or method category. A genuine SCF/SCC loop is a `Driver<Phase>` node;
  single-pass methods do not gain artificial Drivers. Properties (charges,
  dipoles) are component outputs written to the Frame.
- **A new algorithm is a Component** (integrator, optimizer, mover), never a
  driver subclass. Lifecycle `build()` → `launch()` × N → `destroy()`; no
  allocation in `launch()`. `on(phase)` is the only public C++ registration
  path: `add(rvalue)` transfers, `add_ref(lvalue)` borrows. Observer
  computes; Recorder writes I/O; never both. A protocol or declared
  requirement earns a place only when something scans for it.
- **Ghost data is a lifetime contract**: a component that reads a ghost
  column declares it in `declare_ghosts()` (`core/ghost_contract.h`) in the
  same change, or it reads garbage silently. The contract→wire mapping lives
  once, in `make_wire_plan` (`src/cpu/communication/atom_pack.cpp`); never
  borrow the migration wire for anything else.
- **Box** stores lattice vectors in columns (`r = H s`) on both backends.
  `Frame` alone owns `nlocal`, `nghost` and capacity. Consumers resolve atoms
  by tag where rows move.
- **Frame identity** is two columns: `kAtom_type` (force-field type index)
  and `kAtom_atomic_number` (species Z). A source lacking one leaves it out —
  never zero-fill or derive one from the other — and the consumer throws.
  `from_molpy()` / `to_molpy()` are a strict schema boundary, once per run.
  No method scratch on the Frame.
- **CUDA classical MD is a cluster/tile engine**: no per-atom Verlet
  default path, no `NonbondedStyle` dual architecture. Generic algorithms use
  CUB, Cooperative Groups, Thrust, cuRAND Philox and cuFFT directly — no
  handwritten twin, no forwarding wrapper.
- **Electronic-structure order**: CPU architecture → CPU performance → CUDA
  by method slice (same-settings CPU is the correctness oracle, plus external
  pins) → large-system CUDA performance. Small molecules are
  correctness-only.

Detail: the contract and [`docs/developer/index.md`](docs/developer/index.md).

## Documentation

Follow [atomiverse-docs](.agents/skills/atomiverse-docs/SKILL.md) for publication,
roadmap operations and strict builds. Run `python3 .github/check.py docs`
with uv and Doxygen. The check installs documentation dependencies in an
isolated environment and needs no Rust toolchain.

- Pair every new page in `docs/` with its `nav` entry in `zensical.toml`.
  Use the shared MolCrafts theme. No custom CSS, JavaScript, raw HTML,
  template overrides or theme classes in product docs. Preserve the theme
  accent and the map in `docs/roadmap/index.md`.
- Give public C++ symbols a header `@brief`, `@param` with units and `@return`
  as applicable. Register new public entry points with a `:::` directive on
  the API page or in its symbol list.
- Only `docs/roadmap/` states backend capabilities. Use `molci roadmap` for
  changes. Read the [roadmap](docs/roadmap/index.md) before planning work on
  a method. Reuse existing rows, require evidence for claims and update the
  row in the same commit as the code, tests and docs. The commit hook runs
  `molci roadmap verify`. Never render the map by hand: every merge into
  `master` does it there (`.github/workflows/readme.yml`).

## Workflow

Develop on `dev`; worktrees branch off `dev`. `dev` takes direct pushes. `master` is the
released state: it takes only pull requests from `dev`, never a commit of its own but the drawn roadmap. Where
they differ, `dev` describes the current behaviour. A contributor without write access
opens a pull request against `dev`.

Releases ship the pure `atomiverse` wheel and sdist to PyPI; the native extension is built
on the user's machine from the matching tag. Follow
[atomiverse-release](.agents/skills/atomiverse-release/SKILL.md) for version bumps,
local package checks and publication.

## Maintaining these guides

Keep shared policy here and task-specific steps in the relevant
`.agents/skills/<name>/SKILL.md`. Follow the [Agent Skills specification](https://agentskills.io/specification).
Use relative links from each skill to its scripts and supporting material.
After changing skills, run the [harness check](.github/check_harness.py)
and verify the affected examples against the checkout. The check uses
`skills-ref` to validate each directory and generate the discovery prompt,
then checks local links and headings. The full check also runs the
[batch selection tests](.agents/skills/atomiverse-cluster/scripts/check_jobs.sh)
with Bash and CMake 3.25+ on the local machine.

```bash
uv run --script .github/check_harness.py --skills-only  # commit and merge
uv run --script .github/check_harness.py                # full check
```
