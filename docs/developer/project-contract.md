# Atomiverse project contract

How the architecture works, for the people and agents who change it. The rules themselves are
in [`AGENTS.md`](https://github.com/MolCrafts/Atomiverse/blob/dev/AGENTS.md) and the skills it
lists; this page does not repeat them. What runs on which backend is in the [roadmap](../roadmap/index.md).

## Build & test

Use a C++20 compiler, CMake 3.25 or newer, Ninja, OpenBLAS (or another
BLAS/LAPACK), the Rust toolchain of `rust-toolchain.toml` for the molpy bridge, and a
checkout of molpy. The example below enables HF and PW and needs OpenMP and FFTW3.

### Compiler selection

Choose one of the [development toolchains](https://github.com/MolCrafts/Atomiverse/blob/dev/.agents/skills/atomiverse-build/SKILL.md#toolchains)
before configuring on Linux. Adjust executable names to the installation.
Verify the full versions, since a major-version suffix alone does not identify a release.

```bash
# GCC 15.2
export CC=gcc-15 CXX=g++-15
build=build-gcc-15.2
```

```bash
# Clang 23.1.8 with the matching OpenMP runtime
export CC=clang-23 CXX=clang++-23
build=build-clang-23.1.8
```

[CMake uses `CXX` on the first configure](https://cmake.org/cmake/help/latest/envvar/CXX.html).
When using the examples above, check `"$CC" --version` and `"$CXX" --version`.
A CMake toolchain file can also select the compiler without adding it to the
cache. Check the compiler identification in the configure output and use the
same build directory for every step. Build all targets so CTest can also run
tests with their own executables.

```bash
export ATV_MOLPY_PATH="$PWD/../molpy"          # checkout of MolCrafts/molpy, the default
cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBLA_VENDOR=OpenBLAS \
      -DATV_BUILD_TESTS=ON -DATV_BUILD_HF=ON -DATV_BUILD_PW=ON &&
  cmake --build "$build" &&
  ctest --test-dir "$build" --no-tests=error --output-on-failure
```

- The molpy bridge (`molcxx/`) and the molpy wheel (`molpy/`) must come from the same
  checkout and the same Rust.
- `libopenblas.so.0` or `GLIBCXX_… not found` at run time means that the libraries of the
  compiler environment are on the link path only: add them to `LD_LIBRARY_PATH`.
- CUDA needs the toolkit. The code is compiled for the GPUs that `nvidia-smi` finds on the
  building machine, and without one for all tested generations (`80;90;120`). To build for
  another machine, name its GPU in `ATV_CUDA_ARCHITECTURES` (environment) or
  `-DCMAKE_CUDA_ARCHITECTURES`: 80 for an A100, 90 for a GH200, 120 for an RTX 5090.
  The `cuda-unit` and `cuda-perf` presets read the environment on each configure.
  An explicit `-D` overrides it for that invocation. Without a preset, use `-D`
  to change a cached target.
- Copying sources into a build tree that is used again must not keep older timestamps:
  the changed files would not be compiled.

For batch builds, run `cpu_job.sh` or `gpu_job.sh` from
`.agents/skills/atomiverse-cluster/scripts/` in the same checkout as their shared
`run_job.sh`. Submit from the repository root. Put site-specific settings in a
file outside the checkout and pass its path in `ATV_ENV_FILE`. The
[cluster guide](https://github.com/MolCrafts/Atomiverse/blob/dev/.agents/skills/atomiverse-cluster/SKILL.md)
explains how to select CPU, CUDA and MPI tests.

### Build options

| CMake option | Default | Enables |
| --- | --- | --- |
| `ATV_BUILD_CUDA` | OFF | CUDA backend (`ATV_HAS_CUDA`) |
| `ATV_BUILD_HIP` | OFF | the same sources for AMD GPUs (ROCm); not together with CUDA |
| `ATV_BUILD_HF` | OFF | Gaussian SCF (`ATV_HAS_HF`); needs OpenMP |
| `ATV_BUILD_PW` | OFF | plane-wave DFT; needs FFTW3 |
| `ATV_BUILD_GPW` | OFF | GPW; needs HF and PW |
| `ATV_BUILD_KSPACE` | OFF | PME and PPPM require FFTW3. Direct Ewald is FFT-free. |
| `ATV_BUILD_{MD,MC,MINIMIZER,VIB,FEM,PATH,SEMIEMPIRICAL,POTENTIALS,NEIGHBOR,EVALUATE,ANALYSIS}` | ON | one domain each |
| `ATV_BUILD_CLASS2` | OFF | class2 force-field terms |
| `ATV_BUILD_IO` | ON | File I/O and trajectory recorders. Enables the molpy C++ bridge. |
| `ATV_USE_MPI` | OFF | MD domain decomposition and distributed CPU J/K |
| `ATV_BUILD_{TESTS,EXAMPLES,BENCHMARKS,PYTHON}` | OFF | target groups |
| `ATV_REAL_STORAGE`, `ATV_REAL_WORK` | `double` | CPU per-atom storage and kernel precision; `check.py float` compiles the `float` build, the tolerances of the tests are for `double` |
| `ATV_CUDA_PREC_MODE` | `double` | CUDA precision: `double`, `mixed` or `single` |
| `ATV_CPU_ARCH` | `native` | `-march` of the C++ code; name an older CPU for a build that moves to other machines |
| `ATV_ID_SIZE` | `bigbig` | 64-bit `TagInt` (`smallbig`: 32-bit) |

The domains and their dependencies are in `cmake/AtvProductModules.cmake`.

### Container images

| Image | From | Use |
| --- | --- | --- |
| tools only: GCC, clang, Rust, uv, optionally CUDA | `.ci/docker/build.sh <name>` | build and check a mounted checkout; the name says what is in it |
| `runtime-image`: Atomiverse installed | `docker.Makefile`, stage `official` of `Dockerfile` | run calculations |
| `devel-image`: the same, with source and tools | `docker.Makefile`, stage `dev` of `Dockerfile` | change Atomiverse and build it again |

```bash
image=atomiverse-ubuntu26.04-gcc15-clang23        # append -cuda13.5 for CUDA
.ci/docker/build.sh $image
docker run --rm -v "$PWD:$PWD" -w "$PWD" $image python3 .github/check.py cpp

make -f docker.Makefile                           # CUDA_VERSION=13.5 or CUDA_VERSION= to choose
```

`docker.Makefile` looks for the GPUs of the machine: with one, the image holds the CPU and the
CUDA code for these GPUs, without one the CPU code only. The tag names what it holds. A build
in a container that sees a GPU (`--gpus all`) finds its architecture the same way.

The scripts in `.ci/docker/common/` install one thing each and serve both. They use public
sources only. A proxy or mirror of a site belongs to the configuration of its docker.

## Architecture

Pillars: **Driver** (owns the loop), **Component** (one single-step
operation), **Frame** (the state, on the device for CUDA). The backends `cpu/` and `cuda/`
sit behind the CUDA-free contract layer `core/`.

### Backend directory layering

A feature lives in the same directory on every backend:

```
<backend>/
  frame/ driver/ component/ evaluate/       pillars (+ Evaluate preset)
  device/ communication/ neighbor/          Device/Domain runtimes, PairList
  asynchronous/                             CaptureBuffer (shared, lossless), AsyncConsumer
  dynamics/ minimize/ scf/ planewave/ gpw/  method domains on both backends
  longrange/ potentials/ observe/ record/   (CUDA gpw = method over internal stages)
  montecarlo/ path/ semiempirical/ xc/ vibration/ bias/ electrodes/
  linalg/ units/
  io/ electronic/ replica/ finite_element/ multiscale/ task/      CPU only
```

- Physics both backends share lives once, in a backend-neutral domain tree
  `include/atomiverse/<domain>/` + `src/<domain>/` (`electronic/`,
  `semiempirical/`, `potentials/`, `portable/`): coefficient rows, parameter tables and the
  per-pair / per-tuple laws as `__host__ __device__` functions. A backend
  style owns only its parallel walk and calls those laws.
- Electrostatics is split: real-space pair styles in `potentials/`;
  reciprocal solvers **and their math** in each backend's `longrange/`.
- `core/` holds the scalar laws both backends call (e.g. `longrange_math.h`: Ewald self
  energy and neutralizing background; `dynamics_math.h`: Nosé–Hoover chain half-step,
  thermal degrees of freedom, pressure, ramps), and the contract types: precision tiers,
  `Mat3`, units, Frame schema, device tags, `Driver<PhaseEnum, DeviceTag>`, `Plan`, `Phase`,
  `role.h`, `verdict.h`, `iteration_status.h`, `ghost_contract.h`. Parallel kernels stay
  per backend.
- `molpy.hpp` is the only include for CXX-generated code.

### Box and decomposition

- **Box** stores lattice vectors in columns (`r = H s`, as molpy) on both
  backends; CellList, comm, PW, Ewald/PME/PPPM, DFTB lattice sums and
  vibrational supercells use that convention.
- CPU Box: inverse/face-height/reduced-lattice caches, exact general-skew
  nearest image, host `revision` bumped on mutation. CUDA Box: FP64 cell,
  narrowed `as<force_t>()` copy for kernels, lattice-vector `wrap_position`,
  `revision` keying cell-derived tables (PME/Ewald).
- Neighbor-listed CPU kernels use raw differences between explicit atom/image
  rows and never min-image; bonded styles apply `Box::min_image`.
- CPU `DomainDecomposition` owns topology and fractional bounds; **`Frame` alone
  owns `nlocal`, `nghost` and capacity.** `CommBrick` creates explicit periodic
  ghost rows on every axis, single-rank self images included; reach may span
  several images. No non-periodic brick path.

### Driver — a staged loop, not a category

A Driver is **stages** (typed phase enum) + **iteration** + **termination**
(a policy object). No base class per kind of run.

| | What it is | How many |
| --- | --- | --- |
| **Runtime** (CPU) | Composes the Domain and Device runtimes; owns frame binding, the rebuild boundary, initial forces, the component ledger, the dispatch lock, nested `ScopedPlan`s | one per run |
| **Backend** (CUDA) | Owns the streams, the device Frame and `ComponentLifecycle` | one per run |
| **Driver<P>** | **One loop node**: stages + plan + criteria | any number, nestable |
| **Criterion** | A Component the driver polls once per iteration | any number |

```
Driver<PhaseEnum, DeviceTag>               plan / dispatch primitive (core)
  └─ cpu::Driver<P> / cuda::Driver<P>      THE loop node
       └─ {MD, Minimize, MC, Evaluate, Hessian, PathDriver}   presets
```

A **preset** is not a layer: its constructor attaches default criteria and
infrastructure — defaults, not semantics.

| Preset | Phase enum | Default policy |
| --- | --- | --- |
| `cpu::Evaluate` / `cuda::Evaluate` | `evaluate::Phase` | — (one pass) |
| `cpu::md::MD` / `cuda::md::MD` | `md::Phase` | — (step budget) |
| `cpu::minimizer::Minimize` / `cuda::…` | `minimizer::Phase` | criterion `ForceConverged` |
| `cpu::vib::Hessian` | `vib::Phase` | — (fixed 6N + finalize) |
| `cpu::mc::MC` | `sampling::Phase` | **outcome** `Metropolis` |
| `cpu::PathDriver` | `path::Phase` | criterion `AllReplicasConverged` |
| Gaussian SCF (`MeanFieldMethod<D>`, `cuda::scf::RHF`) | `scf::Phase` | residual / ΔE criteria |

- **`Criterion`** — *should the loop stop?* `add_criterion(…)`, plural; sees a
  `LoopState`, never a phase, so one criterion serves every preset. Criteria
  declare `contributes_to_convergence()`: success = every declared
  requirement `Converged` on every rank of the driver domain (on the CPU, one MPI
  reduction); stop-only guards are neutral; an undeclared `Converged` is an
  error; any `Stop` aborts. Minimize with only guards still installs
  `ForceConverged`.
- **`OutcomePolicy`** — *does this iteration count?* `set_outcome(…)`,
  singular, `Commit`/`Rollback`. MC accept/reject is an outcome.
- **Status belongs to the loop.** Each node owns `IterationStatus` +
  `ConvergenceMetrics`; `ctx.loop` borrows the active loop's; `run_nested`
  re-points and restores, so an inner loop cannot stop its parent.
- **A Driver is an executable node, not a Component** (`launch` = one step, no
  allocation; a nested driver runs its own loop). `on(phase).add` of a
  `DriverNode` mounts a registration-private slot (core
  `PhaseBuilder::mount_nested`, `nested_driver`) copying `provides_energy` /
  `provides_force`. Type erasure happens at the **node** boundary, never at the
  stage boundary.
- **Nesting** runs the child's Plan on the parent's Runtime (no second
  Runtime/DD/communicator). A physical child (MD, Evaluate, Minimize, Vib, MC)
  rebuilds halo/list for its plan, invalidates the parent's halo/list/forces on
  exit, and may run only in an outer workflow or at MD `end_of_step`;
  electronic children borrow the parent's communication.
- **Replicas are a nested loop**: replica loop + budget criterion + a `couple`
  component; replicas come from a `ReplicaExpansion` (owning per-replica
  parameters); `run()` takes one Frame and writes one back.
- **Known ceiling:** components cannot be cloned, so one inner Driver body over
  N replicas (N L-BFGS histories) is not expressible. Undecided.

### Phases

| Enum | Stages |
| --- | --- |
| `evaluate::Phase` | prepare, evaluate, finalize |
| `md::Phase` | initial_integrate, post_integrate, pre_exchange, pre_neighbor, neighbor, pre_force, force, post_force, final_integrate, end_of_step |
| `minimizer::Phase` | search_direction, line_search, force, convergence_check, end_of_step |
| `vib::Phase` | setup, displace, force, accumulate, diagonalize, thermochem, end_of_step |
| `sampling::Phase` | propose, energy, end_of_step |
| `path::Phase` | force, couple, search_direction, line_search, convergence_check, end_of_step |
| `scf::Phase` | fock, mix, diagonalize, density, check |
| `scc::Phase` | shift, diagonalize, charges, mix, check |

The other electronic loops have their enums in `core/stage.h` too.

### Stage typing

Phase enums all start at 0, so an `int` phase is ambiguous. Typed entry points:
`ATV::slot_of(phase)` (the one enum→slot conversion),
`ATV::slot_count<PhaseEnum>()`, `backend.run_stage(phase, step)`,
`ctx.at(phase)`, `ATV::make_binding(phase, order)`. `DefaultBinding`
(`{PhaseKind, int phase, int order}`) is built only by `make_binding`.

### CPU MD execution

- **One rebuild boundary** (setup and run): wrap → exchange →
  sort → borders → neighbor. Runtime does migration, borders and force reverse
  comm; `pre_exchange` / `pre_neighbor` / `post_force` are hooks.
- Only MD applies the provider's delay/every/check; linear workflows rebuild at
  their force slot; a plan without a
  NeighborProvider migrates every step. Minimize, MC and Hessian/Phonon forbid
  row reordering; elsewhere rows move and consumers resolve atoms **by tag**.
- **Neighbor requests:** consumers declare Half/Full and ghost-centred rows;
  Runtime aggregates them for exactly one NeighborProvider per plan.
  `ctx.md.pair_list` is always half; `full_pair_list` is separate. Consumers fit
  the provider cutoff (excluding skin).
- Initial, live-mounted and nested physical components share identity checks
  and timestep negotiation before build; one integrator object may bind both
  integration phases, two distinct objects may not own the same integration.
- **Mutation lock:** structural edits (`unfix`, live `on(phase).add`) throw while
  `Runtime::dispatch_active()`. Every ghost-contract refold marks the
  communicator stale for the next rebuild.
- **Ledger:** unique-instance lifecycle with alive token and separate nested
  DriverNode counting; a failed Driver-owned run destroys built components and
  rebuilds on retry.
- **Execution declarations:** `requires_full_frame()` throws on a spatial
  partition unless `set_serial_on_replica()`; stress output = slot
  `stress_requested` AND `exec.stress_requested`. Resolve Frame columns once per
  launch (per-launch resolution budget).
- **Initial forces:** MD evaluates forces before the first half kick, including
  `run(frame, 0)`; the same Frame continues without re-preparing. Force slots
  run; other bindings opt in via `initialize_forces()`; integrators and ordinary
  observers do not run. CPU walks `pre_force`..`end_of_step` and re-prepares
  when force-assembly bindings change or the box revision moved since
  `end_of_step`. CUDA: `cuda::prepare_forces` (`cuda/driver/plan_walk.cuh`).
- **History flags:** stateful evaluators (CPMD/XL/ASPC, metadynamics,
  Langevin/DPD RNG, constant-potential, auxiliary dipoles) never advance history
  while `exec.initializing_forces` (setup) or `exec.trial_evaluation` (MC trial)
  is set.
- Step counters, step budgets and returned step counts are `BigInt`, those of a
  nested loop included. The iterations of an electronic solver stay `int`:
  `detail::iteration_cap` turns the budget of its nested loop into its cap.

### A loop is a Driver; a method is concrete

- A genuine SCF/SCC or workflow loop inherits or owns a Driver; its stages publish
  residuals and a Criterion judges convergence. Single-pass methods (DFTB0, GFN0), XC
  functionals, parameter data, Hamiltonian terms and force kernels have none, nor has the
  iteration inside a numerical library. Variants with the same topology reuse one loop,
  with independent state per calculation.
- Gaussian SCF is a Driver node on both backends (`MeanFieldMethod<D> :
  cpu::Driver<scf::Phase>`, `cuda::scf::RHF : cuda::Driver<scf::Phase>`),
  stages `fock → mix → diagonalize → density → check`; CPU stages under
  `cpu/scf/stages/`, CUDA stages owned by `RHF` (`DIISMixer`, `EigenSolver`
  stay `internal::`). `scf::Phase` is legal **because** a node carries it.
  `cpu::pw::PW` is `Driver<pw::Phase>`; `GpwDft` DIIS paths are Driver stages.
  DFTB2 owns `Driver<scc::Phase>` (`shift → diagonalize → charges → mix →
  check`) and its persistent stages. The other SCC DFTB/xTB methods own a
  helper Driver (`SccDriver`).

```cpp
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G, /*charge=*/0, /*tol=*/1e-10};
rhf.calc_energy(frame); // Frame in / Frame out; workspace private
```

| Member | Does | Frame writes (overwrite) |
| --- | --- | --- |
| `calc_energy(Frame&)` | SCF | `kEnergy` [eV] |
| `calc_energy(const Frame&)` | SCF, geometry read-only | nothing |
| `calc_forces(Frame&)` | SCF + forces | `kAtom_f*` [eV/Å], `kEnergy` |
| `calc_stress(Frame&)` (periodic) | SCF + analytic stress; returns σ [eV/Å³] | `kStress` = σΩ [eV], `kEnergy` |

- Finite-difference oracles are free functions in public units (`pw_stress_fd`,
  `gpw_stress_fd`); analytic assemblies are `internal`. Hartree/Ry live only on result objects.
- CUDA presents the same shape. An outer MD/Minimize/Evaluate binds the method
  (or a thin force-slot component owning it) that accumulates (`+=`) onto the
  Frame through the non-writing entries, never duplicating its parameters.

### Component

- **Role is a bitset**: `FrameImmutable` (does not modify x/v/f/box/topology),
  `Deferred` (optional; unset ⇒ main-loop required), `ExternalIO`. Outputs are
  Frame keys (no `Capability` set).
- **Validation** requires at least one energy source, force source or charge
  updater for `Evaluate`. A standalone `GasteigerCharges` evaluator satisfies
  this rule by writing atomic charges to the Frame without computing energy
  or forces. `MD` requires at least one `Integrator`, `Minimize` at least one
  `Optimizer` and `MC` at least one `Mover`.
- **Kinds**: one class per header under `component/`. Pipeline glue
  (`NeighborList`, `Zero*`, `Reduce`) inherits `Component` directly; no
  `Infrastructure` kind.

| Kind | Default Role | Examples |
| --- | --- | --- |
| `Potential` | required | PairLJCut, BondHarmonic, CoulLong, KSpace |
| `HF` (tag on the Driver node) / `Semiempirical` / `GPW` | required | concrete methods |
| `Bias` / `PathCoupling` | required | HarmonicBias, NebCoupling |
| `Observer` | FrameImmutable\|Deferred | RDF, MSD, KineticEnergy |
| `Recorder` | +ExternalIO | Thermo, XYZ |
| `Integrator` / `Thermostat` / `Barostat` / `Optimizer` / `Constraint` / `Mover` | required | VelocityVerlet, LBFGS |

- **Opt-in protocols** the engine probes for (no `dynamic_cast`):
  `NeighborConsumer`, `NeighborProvider`, `LongRangeParticipant` (exactly one
  matched real/reciprocal pair), `ConstraintProvider`,
  `TimestepProvider` / `TimestepConsumer`. `AsyncConsumer` (the one base of
  every asynchronous recorder / observer, per backend) is a class.
- `Component` carries default-false **declared-requirement** virtuals
  (`requires_full_frame`, `requires_tag_index`, `requires/provides_system_stress`,
  `updates_owned_charges`, `provides_hessian`, …); each exists because the Runtime or
  the Driver scans for it.
- `ForwardPacker` / `ReversePacker` (`component/comm.h`) are self-initiated
  (`ctx.md.comm->forward_comm(*this)`), so `Component` carries none of their
  virtuals. Packers: `ChargePacker`, `FixSettle`, `FixRattle`, `EAM`.
- **Ownership is explicit:** `on(phase).add(rvalue, order)` transfers;
  `on(phase).add_ref(lvalue, order)` borrows; `add(lvalue)` is deleted.
  `set_xxx` owns, `set_xxx_ref` borrows.
- `on(phase)` is the **only** public C++ registration path; `bind_defaults` /
  `bind_defaults_ref` are protected (`core/driver_template.h`). Python
  `sim.add(...)` is a binding convenience.

### Context tiers

Flat core (threading/MPI topology, the Runtime's `profile`) + per-workflow slices,
reached via `LaunchContext::runtime` (`ctx.runtime.md.pair_list`).

| Slice | Struct | Key fields |
| --- | --- | --- |
| `md` | `DynamicsServices` | `dd`, `comm` (CommBrick), `ghost`, `pair_list` (half) / `full_pair_list`, `atom_sort`, `reneighbor`, `n_dof_global`, `is_last_step` |
| `mc` | `SamplingServices` | `proposal` (`mc::Transaction`), `rng` |
| `opt` | `OptimizeServices` | `reeval_forces`, `line_search_trial` |
| `path` | `PathServices` | replica coupling state |
| `loop` | `LoopServices` | borrowed `status` + `metrics` of the active loop |
| `exec` | `ExecServices` | `runtime`; vetoes `forces_requested` / `stress_requested`; history flags `initializing_forces` / `trial_evaluation`; `serial_on_replica` |
| `capture` | `CaptureServices` | `buffer` (the driver's shared `CaptureBuffer`, read by every asynchronous consumer) |

Slices are plain aggregates; Context stays non-polymorphic (static-asserted).
`cuda::Context` carries streams, `host_box`, `loop`, `md` and execution requests.
Nested electronic Driver nodes borrow the parent's Backend and device Frame;
they must not create a second execution owner. Internal Gaussian SCF stages
may use `SolverContext{stream, frame, step}`; this is not the public method API.

### Frame

Boundary vocabulary: typed **blocks**, exact-dtype **meta**, **box**.

| Frame | Representation | Topology |
| --- | --- | --- |
| `molpy.Frame` | flat typed Block columns + typed `MetaValue` map + box | flat bonds/angles/dihedrals |
| `cpu::Frame` | exactly `BlockMap blocks; MetaMap meta; Box box;` | per-atom columns (`num_bond`/`bond_atom`, global-tag partners) |
| `cuda::Frame` | raw device pointers + host-cached counts | single-GPU flat lists; multi-GPU per-atom SoA |

- `from_molpy()` / `to_molpy()` — strict schema boundary, once per `run()`.
  Unknown blocks/columns, wrong dtypes and row counts fail immediately.
  `to_molpy` writes x/v/f, charge, image, tag (checked i32 narrowing), box and
  serializable meta; the identity columns, mass and topology are static
  inputs. `cpu::to_cuda()` / `cuda::to_cpu()` move host ⇄ device.
- Identity columns: [frame-architecture.md](frame-architecture.md) §1.
- **CPU precision:** `StorageReal` / `WorkReal` / `AccReal` (accumulators
  double).
- **CUDA classical MD precision:** one type per role (`cuda/frame/types.cuh`,
  mixed-precision strategy, knob `ATV_CUDA_PREC_MODE`): `force_t` force math,
  `pos_t` coordinates (+ FP32 correction column in mixed mode), `mixed_t`
  integration state, `geom_t` cell (FP64), `acc_t` reductions (FP64),
  `fixed_t` fixed-point forces (a 64-bit coarse sum plus a 64-bit residual in
  double mode, the coarse sum alone otherwise). Integrators reconstruct/split
  coordinates (`precision.cuh`) and refuse a faulted force (`ForceFault`;
  `cuda::to_cpu` reports tag and step). Every per-atom move (sort, migration,
  snapshot, transfer) carries correction and velocity columns untruncated.
  Where the device reports slow FP64, mixed mode solves rigid waters and stars of constraints
  and the forces of periodic torsions in `TwoFloat` (`cuda/device/two_float.cuh`): a pair of
  FP32 numbers with 48 bits, the digits of the stored coordinates. The input must fit the range
  of FP32; otherwise, and for energies and virials, they compute in FP64. HIP does not report
  the rate of FP64, so there all of this stays in FP64.
  A star, or the velocities of a water, that `TwoFloat` does not resolve to the limit is solved
  again in FP64, and only that solve raises a fault.
  Gaussian SCF CUDA tiers `real_t` / `work_t` / `prec_t` are FP64 in every mode.
- Integer IDs by role: `LocalInt`, `TagInt`, `ImageInt` (one int32
  counter per image component, unpacked, on both backends), `BigInt`
  (always 64-bit). Every wrap of atom state counts its lattice translation
  into the image (`cpu::Box::wrap_into` / `cuda::BoxGeometry::wrap_position`).
- **Frame purity:** no method scratch (integrals, AO maps, grids, DIIS history
  belong to the method); the pair list stays on `NeighborList`. No implicit
  transfer in low-level operators; CUDA stays on device between explicit
  transfers.

### molpy integration

Bridges are raw-array FFI wrappers (`cpu/io/frame_writer.h`,
`cpu/observe/trajectory_metrics.h` PIMPL), no `rust/cxx.h` in public headers. RDF observers
stream positions + cell into the molpy accumulator; the one g(r) emitter is `cpu::rdf_write_curve`.

### Ghost data is a lifetime contract, not a wire

A component returns a `static constexpr` table from `declare_ghosts()`
(`core/ghost_contract.h`); each `GhostField` states **freshness** (owner →
ghost: `read_stable` / `read_each_step`) or **data flow** (ghost → owner:
`reduce_to_owner`).

- **A style that reads a ghost column without declaring it gets garbage,
  silently** — symmetric garbage passes every force-balance check, for self
  images and remote ghosts alike.
- Presence is implied by the read. The same field from two components merges to
  the **stricter** freshness (order-independent); opposite directions on one
  column conflict. Named constructors are the only way to build a field.
- The Driver folds every table onto `base_fields::kEngine` into one
  `GhostContract` (`ctx.md.ghost`). The contract→pass mapping lives once, in
  `make_wire_plan` (`cpu/communication/atom_pack.cpp`): `Border` = every read,
  `Comm` = `step` reads, `Reverse` = every reduction. Nothing above it names a
  wire; nothing below it names a freshness.
- `Block::resolve_column(GhostField)` = the column a component asked for;
  `resolve_columns(flags)` = which columns belong on wire X (migration only).
  No third selector.
- **CPU comm is `CommBrick`:** one swap at a time on tag 0 (standing
  `Irecv` → pack → blocking `Send` → `Wait`), `sendproc != recvproc` swap table,
  the round only as forwarding unit.
- **Only halo and migration compile a `PackPlan`** (`make_wire_plan`,
  `make_exchange_plan` on `kColExchange`). `gather_to_root` / `bcast_frame` move
  columns column-major via `Block::resolve_columns` +
  `comm::column_schema_fingerprint`; `mc::Transaction` uses
  `Frame::copy_row_from` on a `clone_structure` patch.

### CUDA execution

The mechanism behind the rule that a CUDA loop stays on the device:

- **Decisions.** Neighbor rebuild, capacity overflow, fault and stop are decided on the
  device for the current step. The device state freezes at the deciding step, so a host
  that hears of it late is never wrong.
- **Reports.** Thermo, records, faults and stop flags reach the host by
  `cudaMemcpyAsync` into pinned memory, `cudaEventQuery` or a stream callback, and
  worker threads.
- **Capture.** All asynchronous consumers of a driver (recorders and online analysis) read
  their steps from its one capture buffer. When the byte budget of that buffer is used up,
  the stepping thread waits on a host condition variable in `Component::before_launch`,
  before it enqueues the step, until a consumer frees space. Output is never dropped.
- **Chunks.** A loop may keep a fixed number of chunks of steps in flight: two of four
  iterations for GPW SCF, two of up to 32 moves for `Minimize`. A stream callback retires a
  finished chunk, and the host waits for it on a condition variable. The host may stop
  submitting on a published stop flag; it never evaluates the current move.
- **Forces side by side.** A component declares with `force_access()` what its force-only
  launch reads and writes. After the accumulators are zero, the step graph forks the declared
  forces into parallel branches; only forces that read the pair list wait for it. Whoever does
  not declare anything is a barrier. A third graph puts work ahead: the pair list, the forces
  that declare `force_is_chain()` and the short pair kernels get a higher priority than the
  tile kernel, and a component with `prepares_next_step()` computes a part of its next launch
  beside the forces. That launch checks on the device whether the part belongs to its step and
  atoms, and computes it itself otherwise. Short timed trials on the run itself choose between
  the serial graph and the forked ones. A new force must add to `fx`/`fy`/`fz` atomically to
  opt in.
- **Kinetic energy on demand.** `KineticEnergy` runs on a step only if an operation can read
  its result before `ZeroScalars` clears it, and on the last step of a run. A component reads
  it unless `kinetic_access()` says otherwise.
- **Line search.** The trial loop of CG and L-BFGS is a WHILE node of a CUDA graph: the
  device ends it, and the host launches the graph once per move.

## SIMD

One source with xsimd, raw pointers or spans, and a scalar tail; examples are the ERI ket loop
of `native_integrals.cpp`, and `collocate.cpp` and `one_electron.cpp` of GPW. Do not set
`XTENSOR_USE_XSIMD` globally: it breaks `reshape_view` in `xc_grid_engine.h`. A change of an
energy path needs a fresh check of the forces; check virials with the flags that ship.

## CUDA classical MD is a cluster/tile engine

- Neighbor rebuild and nonbonded force are a **cluster/tile engine**:
  spatial reorder → clusters (target 32) → AABB → one search of the clusters
  per pair style → tile/shared-memory force for LJ and real-space Coulomb.
  The search also lists, pair by pair, the J atoms with few partners in a
  cluster; an MD run times both kernels at its start to choose how few.
  The cluster CSR with its interaction masks is built only for the consumers
  that read it: they call `RebuildHooks::require_cluster_pairs` in `build()`.
  Forbidden: a `NonbondedStyle` dual architecture, per-atom Verlet as default force path,
  production `memset` all-ones masks.
- PME (cuFFT) and Ewald stay in `longrange/` and follow a changing cell (mesh /
  mode set fixed at build, cell tables refreshed on `Box::revision`).
- NVIDIA libraries do the generic algorithms (skill `atomiverse-cuda`).
  Physics, spatial predicates, fused topology/force packing stay domain kernels.
  Reserve hot-path scratch in build, keep stream order, key noise by seed,
  global tag, step and component domain.

### When the CUDA neighbor list is rebuilt and sorted

The list holds each pair that is closer than the cutoff plus the buffers of its two atoms.
It is rebuilt when one atom has moved by its buffer, less half the motion of the cell corners.

- **Buffers.** In MD each class of masses (half an octave wide) gets a buffer in proportion to
  the largest motion measured in the last lists. Light atoms get more than half the skin and
  heavy atoms less. The mean search volume stays that of the cutoff plus the skin.
  The list then has the same size and serves for more steps.
- **Equal buffers** of half the skin are used where a reader needs one radius for all atoms:
  the cluster-pair list (`RebuildHooks::Reads::cluster_pairs`), rebuilds on request, and every
  loop other than MD.
- **Order of the atoms.** A rebuild searches new pairs but may keep the clusters. The pair
  kernels publish their expected time in `PairList::step_time`. The atoms are sorted again when
  the time lost since the last sort reaches the measured time of a sort. A change of the
  input or of the number of live atoms always sorts.
- **Consequence for kernels:** the atoms of one cluster may lie on both sides of a cell edge.
  Take positions relative to one atom of the cluster, or use the nearest image of each pair.

## Electronic structure on CUDA

The order of work is in the skill `atomiverse-cuda`. Each method slice:

- keeps the whole scientific computation on the device after setup, the handoff from SCF
  to a post-SCF method included;
- calls a library (cuBLAS, cuSOLVER, cuFFT, CUB) where it fits, and has its own kernel where
  measured time or memory of the complete call says so;
- has green CPU checks and external pins, and a stated CUDA–CPU tolerance;
- claims performance only on large systems.

### Semiempirical methods

- Energy and charges, analytic forces, stress, spin, periodicity and bindings have separate
  evidence in [the semiempirical roadmap](../roadmap/semiempirical.md). An energy alone
  does not complete a method.
- The parameter tables and the physical result types of the NDDO methods live once, in
  `include/atomiverse/semiempirical/` and `src/semiempirical/`. Kernels and scheduling
  belong to the backend. Public methods return physical results, not matrix indices or SCF
  work arrays.
- The electronic history changes only after a successful normal evaluation. Preparing the
  initial forces, trial moves and failed solves commit nothing. A nested solve keeps a
  candidate until the whole physical step of its parent succeeds; the last accepted
  line-search step commits before the run returns. A failed device evaluation hands out no
  partial result. Test a retry with the same driver and method.
- At a chunk boundary the engine compares the host input with its last write-back before it
  reads the device. New coordinates, velocities or cell keep the integrator's state and
  invalidate forces and guesses; new identities rebuild the mappings.
  `supports_input_changes` asks every mounted component before anything changes, and
  `invalidate_inputs` refreshes each. An unknown identity change is refused. A failed
  refresh stays pending until a run succeeds.
- Python mounts the same native method object that the user made; there is no copy of its
  parameters. Test the mounting, not only the construction.
- The Frame and every borrowed method must outlive the driver, in tests too.
- An NVE check compares equal physical times when it halves the step, and gives the absolute
  energy error with its unit, not a fraction of the binding energy.

## Known debt (do not extend)

- **CUDA minimizer host waits.** `Minimize` waits for the device at every iteration when a
  criterion runs on the host or a component does not support the device predicate
  (`src/cuda/minimize/minimize.cu`). On that path an evaluator that cannot be captured in a
  graph, such as an SCF method, also makes the line search read one word per trial. On HIP
  the line search launches the whole trial budget behind the predicate.
- **Conditional graphs on HIP.** ROCm has no conditional graph nodes and leaves cooperative
  kernels out of a graph. `cuda/device/conditional_graph.cuh` cuts such a graph into plain
  ones. The host then waits, on a condition variable, for the flag of each pass of a loop.
  This is the one exception to "A CUDA loop stays on the device"; the stream is not
  synchronized. Replace it when ROCm records these nodes.
- **CUDA multi-GPU.** `cuda::md::MultiGpu` (`cuda/communication/multi_gpu.cuh`: partition,
  halo, `run_nve_pe`) is a second MD stack outside the Plan.
- **Nested electronic methods.** QM/MM drives its QM method on a private Context
  (`cpu/multiscale/internal/qm_subsystem.h`).
- **Shapes of the electronic methods.** DFTB2 is itself a `Driver<scc::Phase>`; DFTB3, GFN1
  and GFN2 use the helper `SccDriver` (`cpu/semiempirical/scc_method.h`). No semiempirical
  method takes external point charges (`as_embedding()` is null), so electrostatic QM/MM
  needs a Gaussian method.
