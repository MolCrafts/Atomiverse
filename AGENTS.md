# AGENTS.md — Atomiverse

This file holds the project's shared instructions for coding agents. Step-by-step
procedures live in `.agents/skills/`. Codex reads `AGENTS.md` by name. Claude Code
v2.1.277 and later can load it directly according to its
[project instruction settings](https://code.claude.com/docs/en/memory#agentsmd).

## What this is

Atomiverse is an engine for multiscale, multiphysics atomistic simulation:
classical MD, Monte Carlo, geometry optimization, vibrational analysis and
electronic structure (Gaussian SCF, plane-wave DFT, GPW, NDDO, DFTB/xTB) as
one staged loop over one system object. Static finite elements
(`cpu/finite_element/`) solve `K u = f` on a mesh and have no loop; `ElasticSolid`
and `ContinuumTie` (`cpu/multiscale/`) move an elastic mesh with the atoms of an
MD run. C++20, namespace `ATV::`, with a
nanobind Python package on top and a Rust toolchain for the molpy CXX bridge.
Two backends, CPU and CUDA, sit behind one Driver/Component/Frame API; the
CPU side is far ahead, and the CUDA electronic-structure surface is narrow.

The full binding contract is `docs/developer/project-contract.md`; this file
carries its stable core; the contract holds the full mechanism detail.

| Path | What |
|---|---|
| `include/atomiverse/`, `src/` | mirrored header / implementation trees: `core/` (the CUDA-free contract both backends share), `cpu/`, `cuda/` |
| `tests/` | unit tests only (gtest `atv_tests`, plus `atv_tests_cuda` / `atv_tests_mpi`) |
| `regressions/` | end-to-end checks against physical principles, one file each (`pytest regressions`); a new method is one row in `catalog.py` |
| `benchmarks/` | timing of Atomiverse itself (`perf/`: `atv_perf` cases via `ATV_PERF_CASE`, driven by `python -m benchmarks perf\|profile`; GPU devboxes: `--cluster`, `framework/devbox/atv_devbox.py`); no other program runs here; never registered with ctest; no results in git |
| `examples/` | API examples by audience: `cpp/` (numbered), `python/`, `cli/`, `extensions/`; compiled by the unit gate, never run by it |
| `docs/` + `zensical.toml` | the manual (Zensical); `docs/roadmap/` is the **only** place that states what is implemented on which backend |
| `app/`, `python/` | the `atomiverse` CLI and the nanobind wheel (`python/tests/` for Python tests) |
| `.github/`, `.agents/skills/` | what a commit, a push and `master` check; task guides with the cluster job templates |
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
names; a new format reader is added there.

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
10. **CUDA-only means no device→host synchronization** inside a run loop (MD
    step, SCF iteration, force body): no stream/event/device synchronize, no
    synchronous `cudaMemcpy` / `cudaMemset`, no D2H into pageable memory, no
    allocation, no host branch on a value computed this step. Decisions are
    made on the device; host consumers get data asynchronously. Only setup,
    the end-of-run retrieve and the error path may synchronize. The one
    sanctioned wait is lossless capture backpressure on a host condition
    variable in `Component::before_launch`.

### Defaults

- **OOP by default.** Domain concepts are types with methods
  (`NeighborList.build`); free functions only for true free operations.
- **Primitive, single-responsibility public APIs**: construct → configure →
  one concern → read result. No `run_everything` / `compute_all` /
  `pipeline` façade.
- **Inline until the second real use** (or until a unit test must target it).
- **No fallback values.** Lookup tables throw on unsupported input.
- **Hot-path data carry only fundamental physical quantities**, never
  indices, caches or derived maps.
- **No backward compatibility**: no shims, alias headers, deprecated
  forwarding or `#error` tombstones.
- **No analysis math in C++** on either backend; it belongs to molpy.
- **Known debt is not extended.** The CPU/CUDA execution split, CUDA
  multi-GPU (`cuda::MultiGpu`), nested electronic methods, residual `int`
  step counters and divergent ES public shapes are listed in the contract's
  "Known debt"; do not build on them. Namespace/directory alignment is a
  deliberate follow-up, not a drive-by.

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
- **SIMD is portable xsimd only** (14.3.0): no arch intrinsics, per-arch
  kernels or global `XTENSOR_USE_XSIMD`. A vectorized reduction lands only
  with a stated tolerance; never behind a loop-invariant branch.
- **Exchange–correlation**: native functionals agree with the reference library of
  the opt-in test (`ATV_BUILD_XC_ORACLE`) to 1e-12.
- **API naming**: `declare_*` = structure, `require_*` = dependency, `on_*` =
  event; never mix. Hand-written `static_cast<int>` over a Phase enum is
  banned; use `ATV::slot_of(phase)` and `ATV::make_binding(phase, order)`.
- **Directories**: each backend root holds directories only, full English
  names, mirrored across backends; a CPU-only domain is absent under `cuda/`,
  never renamed. Shared code goes in the matching pillar directory.
- **C++ style** follows Microsoft: `.clang-format` (their style, pointers at the
  type) and `.clang-tidy` (the checks of Microsoft's CCF, each deviation with its
  reason in the file). Zero findings and zero compiler warnings (`-Wall -Wextra
  -Wshadow`). `// NOLINT(<check>): <reason>` only for a false positive or a
  deliberate choice.

## Testing

`tests/` holds only single-function / single-method unit tests mirroring the
source layout, linked into one gtest executable `atv_tests` (plus
`atv_tests_cuda` / `atv_tests_mpi`; a dedicated executable only for a test
that needs its own link line). The suite runs in seconds; presets time out a
test at 10 s. The test presets run 8 tests at a time (`OMP_NUM_THREADS=2`
each for the CPU presets, so 16 threads): the 10 s budget assumes a test that
is not starved by an oversubscribed host, and ctest's unbounded default
(`jobs: 0`, one test per core plus their OpenMP teams) breaks that on large
nodes. Pass `ctest --preset cpu-unit -j N` to change it for one run.

- **One test file per source file**: `tests/<path>/test_<stem>.{cpp,cu}` tests
  `include/atomiverse/<path>/<stem>.*` (or `src/<path>/<stem>.*`);
  `tests/mpi/<path>/` holds the multi-rank tests of `cpu/<path>/`,
  `tests/app/` mirrors `app/atomiverse/`. No topic files
  (`test_<stem>_<topic>`), no module-level files.
- **One suite per class**: the suite (or fixture) is the name of the class
  under test; free functions use the CamelCase of the file stem.
- **One test per function and direction**: the test name starts with the
  function (`Constructor` for construction and argument checks) and states
  the behaviour (`StepRejectsUphillTrial`, `ComputeMatchesFiniteDifference`).
  No two tests check the same function in the same direction.
- A check shared by sibling classes is written once as a template in a
  `<topic>_helpers.h` beside the tests, with one short test per class.
- Each file is one line of `tests/unit_tests.cmake`
  (`atv_unit_test(<file> [REQUIRES <domain>...] [RANKS <n>...] [SERIAL]
  [OWN_EXE ...])`).
- **Hardware is a configure-time fact, never a runtime skip.** A CUDA test
  named `*On<Two|Four|Eight>Gpus` needs that many devices; it is registered
  (label `multigpu`) only when `-DATV_TEST_GPUS=<count>` (default 1, the
  GPUs of every host that runs the build) covers it, and asserts the count.
  `atv_tests_cuda` fails at start-up on a host with fewer devices than
  `ATV_TEST_GPUS`. MPI files list their world sizes in `RANKS`; a test that
  holds only at some of them is named `*On<One|Two|...>[Or<...>]Rank(s)`
  (`OnOneRank`, `OnTwoOrFourRanks`), is registered at those sizes only and
  asserts the size with `atv_test::world_size_is` (`tests/mpi/world_size.h`).
  Build-config facts (OpenMP, ID width) gate a test at compile time, never
  by `GTEST_SKIP`.

- **No end-to-end of any kind** in `tests/`: no full SCF/MD/vib/MC solve,
  convergence loop, timing or external-engine comparison.
- **No reading outside the repository** at build or test time. In-tree
  parameter data (`basis_data/`) is part of the source.
- **No style / surface / architecture gates**: no grep scrubs, no scripts via
  `add_test`, no test reading the source tree. No opt-in switch: if it is
  registered, it runs.
- **Python** tests live in `python/tests/` (pytest); benchmark-framework
  units in `tests/benchmarks/`.
- **`regressions/` checks principles, end to end**: energy conservation, force =
  −dE/dR, stress, symmetry, size consistency, the variational principle, ensembles,
  vibrations. One principle, one file; a method is a row, never a new file. No
  number of another program goes there: reference values are constants in the unit tests.
- An oracle is a number another code printed (program + version/sha + input +
  output line), a literature value with citation, an analytic result, or a
  `cpu-twin` of a pinned CPU case. Never an oracle: Atomiverse's own earlier
  output, an Atomiverse-only finite difference as the sole check, a numpy
  re-implementation, or a twin with a different Hamiltonian. No script
  of this repository installs or runs another program: write the number into the
  test, with the program, its version and the input; a large table goes to
  `tests/data/reference/*.npy` (`tests/support/reference.h`).
- After class-layout changes, rebuild every consuming translation unit;
  mixed-layout binaries are not numerical evidence.
- Never set `OMP_PROC_BIND` / `OMP_PLACES` when timing a BLAS-bound path
  (SCF, GPW, plane-wave, DFTB SCC): it single-threads OpenBLAS.

## Build and gates

`uvx pre-commit install` once per clone. A commit, a merge included, checks its own files; a push
runs the checks of `.github/ci.toml` that it affects (`.github/check.py cpp python regressions`,
incremental, in `build/check`). Nothing else runs before `dev`. `master` runs every
check on every platform. Do not run the same tests by hand before a push. CUDA and
MPI run on the GPU node through `.agents/skills/atomiverse-cluster/gpu_job.sh`.
Never bypass the hooks with `--no-verify`.

| Tool | Files | When |
|---|---|---|
| clang-format, ruff, gersemi, shellcheck, typos | C++/CUDA, Python, CMake, shell, all text | every commit |
| clang-tidy | C++; the changed lines, on `master` every file | push (`check.py tidy-diff`), `master` (`check.py tidy`) |
| clang-tidy on CUDA | every `.cu` file, read as clang reads the host side | by hand (`check.py tidy-cuda`; needs the CUDA toolkit, no GPU) |
| compiler warnings as errors | C++ | every build of `check.py` (`-DATV_WARNINGS_AS_ERRORS=ON`) |
| AddressSanitizer, UndefinedBehaviorSanitizer | the unit tests | `master` (`check.py sanitize`, `-DATV_SANITIZE=address,undefined`) |

`master` also builds with MPI and runs the multi-rank tests (`check.py mpi`). A build without MPI
does not see that code: a parameter that looks unused there may be needed.
The devbox image has the same tools; `check.py versions` keeps the pins together.
A change to CUDA numerics also runs the GPU job with
`-DATV_CUDA_PREC_MODE=mixed` and `-DATV_CUDA_PREC_MODE=single`.

```bash
cmake --workflow --preset cpu-unit # classical configure+build+test
cmake --preset cpu-unit-hf && cmake --build --preset cpu-unit-hf && ctest --preset cpu-unit-hf
```

Presets (`CMakePresets.json`): `cpu-unit` (classical, optional physics OFF),
`cpu-unit-hf`, `cpu-unit-pw`, `cpu-unit-gpw`, `cpu-unit-kspace`,
`cpu-unit-all`. Work on one domain with its closure only (e.g. SE-only:
`SEMIEMPIRICAL` + `EVALUATE` ON, everything else OFF). Key options:
`ATV_BUILD_CUDA`, `ATV_BUILD_HF` (needs OpenMP), `ATV_USE_MPI`,
`ATV_BUILD_PW` / `ATV_BUILD_KSPACE` (FFTW3), `ATV_BUILD_GPW` (HF + PW),
`ATV_BUILD_TESTS` / `_EXAMPLES`, `ATV_REAL_STORAGE` / `ATV_REAL_WORK`,
`ATV_ID_SIZE`. `-march=native` is required for the SCF ERI kernels.

**Cluster.** Interactive builds run in a login shell (`bash -lc`) so Lmod is
defined: `module load buildenv-gcc/2026.03-mpich`, export
`OPENBLAS_ROOT="$OPENBLASDIR"`,
`RUSTUP_TOOLCHAIN=stable-x86_64-unknown-linux-gnu` and mirror `LIBRARY_PATH` into `LD_LIBRARY_PATH` (skipping that is the usual
cause of `libopenblas.so.0` / `GLIBCXX` errors). Never pipe `module load`.
CUDA builds and runs only on the aarch64 GH200 node: submit and inspect jobs
through the public `molq` CLI within the authorized budget, reuse a running
job, never duplicate an uncertain submission. `gpu_job.sh` /
`cpu_job.sh` in `.agents/skills/atomiverse-cluster/` are parameterised templates (`ATV_CMAKE_FLAGS`,
`ATV_TARGETS`, `ATV_CTEST_RE`), not one script per task.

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
  correctness-only. Mid-path device↔host exchange is a defect.

Mechanism detail lives in `docs/developer/` (`architecture.md`,
`cpu-internals.md`, `md-execution-model.md`, `frame-architecture.md`,
`extending-components.md`) and the contract.

## Documentation

The manual is built with Zensical and the shared MolCrafts theme from
`zensical.toml`. The C++ API reference is part of the site: pages under `docs/api/` use
`::: ATV::<qualified name>` blocks, which the `cpp` mkdocstrings handler of
`molcrafts-zensical-theme` renders from the header comments (it runs the
`doxygen` executable internally; there is no Doxyfile).
A new public entry point gets a `:::` line in `docs/api/<page>-symbols.txt`, or on
the page itself when prose there introduces it.

```bash
uv run --with zensical --with molcrafts-zensical-theme zensical serve   # live preview
```

- **Adding a page is two edits**: the markdown under `docs/` and its `nav`
  entry in `zensical.toml`; a page absent from `nav` is not published.
- **No custom CSS or HTML** in product docs: no stylesheets,
  `extra_css`/`extra_javascript`, `custom_dir`, raw HTML or `molcrafts-*`
  class names. Missing visual treatment is fixed in the theme. The
  exceptions are `[project.extra.molcrafts].accent` in `zensical.toml` and the
  map of `docs/roadmap/index.md`.
- **`docs/roadmap/`** is the only place that states what runs on which
  backend; a capability is claimed only with evidence. Read it before
  planning work around a method. Change it with `molci roadmap`, never by hand
  and never by drawing:
  - Found a gap (census, research, review)?
    `molci roadmap add "<name>" --chapter <file> --section <words>` writes an empty
    dot. It stops when a similar row exists: use that row.
  - Code, tests and docs of a capability are finished? In the same commit,
    `molci roadmap mark <id> cpu=done cuda=partial --evidence <test file>`.
  - `molci roadmap find <words>` prints ids and states.
    `molci roadmap verify` runs in the commit hook.
  - The map (`docs/assets/roadmap/` and the README part) is rendered on `dev` with
    `molci roadmap render --out docs/assets/roadmap --readme README.md`, not on a
    feature branch.
- **API comments**: every public symbol has `@brief`, `@param` (with units) and
  `@return`.

## Workflow

Develop on `dev`; worktrees branch off `dev` explicitly. `master` is the
released snapshot, advanced only by merging `dev` — never commit to it. When
they diverge, `dev` describes current behaviour. Dev changes go through PRs:
push a feature branch to `MolCrafts/Atomiverse` and open the PR against
`dev` (the `Roy-Kid/Atomiverse` mirror is outside the fork network and cannot
open one).

Releases ship the pure `atomiverse` wheel + sdist to PyPI; the native
extension is built on the user's machine from the matching tag. The single
version source is `__version__` in `python/src/atomiverse/__init__.py`. To
cut one: bump `__version__` on `dev` (keep the CMake project version
consistent), build and test it with `cpu-unit-all` and the GPU job, merge `dev` into `master`, then tag
`master` (`git tag -a vX.Y.Z -m "atomiverse X.Y.Z" master`) and push the tag
upstream. There is no release workflow in the repository: build the packages
with `python -m build python --outdir dist && twine check --strict dist/*` and publish them by hand.
