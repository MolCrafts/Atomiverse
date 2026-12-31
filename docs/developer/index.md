# Developer Manual

This manual explains how Atomiverse is put together internally. Read it when you
want to **change** the codebase rather than just use it. Code examples and
contributor guidance assume **C++20 or later** throughout.

It still assumes the reader may be new to computational chemistry: where
chemistry terms appear, the goal is to explain why the software is organized the
way it is, not to assume domain knowledge.

## What to read

- **[Architecture](architecture.md)** — start here. One CUDA-free contract
  layer in `core/`, two execution backends, a host-side `cpu::Frame` throughout.
- **[Project contract](project-contract.md)** — the mechanisms in detail, the build
  options and the known debt. The rules are in
  [`AGENTS.md`](https://github.com/MolCrafts/Atomiverse/blob/dev/AGENTS.md)
  and the skills it lists.
- **[CPU Backend Internals](cpu-internals.md)** — *why* the CPU side has one
  loop node and a handful of presets rather than a driver-category hierarchy,
  why termination is a policy object rather than something an algorithm decides
  for itself, why Role is a bitset rather than an exclusive enum, why a concrete
  SCF method is itself a Driver node with typed stages, and how the
  iteration-status channel signals convergence.
- **[MD Execution Model](md-execution-model.md)** — one timestep as a fixed
  sequence of named **phases**, and the `(phase, order)` binding model a
  component uses to attach to it. Read this before adding or moving any MD
  component.
- **[Extending Components](extending-components.md)** — the component lifecycle
  (`build` → `launch` × N → `destroy`), the registration paths, and where tests
  and examples go.
- **[Extending CPU Subsystems](extending-cpu-subsystems.md)** — three case
  studies (add an MD integrator, add a minimizer, add an SCF inner-step helper)
  at the level of "what file do I create, what do I inherit, what does the test
  look like?"
- **[The Frame](frame-architecture.md)** — what `cpu::Frame` physically is:
  named typed Blocks, exact-dtype meta, and the Box that owns the cell; the
  typed resolution boundary that keeps a column read as cheap as a raw array;
  and the schema that drives MPI packing and the molpy boundary.
- **[KSpace long-range electrostatics](kspace-long-range.md)** — CoulLong +
  Ewald/PME/PPPM pairing, stress, and what follows a changing cell.
- **[Units](unit-contract.md)** — unit styles, Frame metadata and native units.
- **[CPU Workflow Reference](cpu-workflow-reference.md)** — the detailed
  execution fragments accompanying the tutorial.
- **[Exchange–correlation and spin](xc-spin-domain.md)** — the valid domain of the
  spin-polarized functionals.
- **[Plane-wave stress](pw-analytic-stress.md)** — the terms of the analytic stress.
- **[Profiling](profiling.md)** — `atv_perf`, the built-in profile and Nsight.
- **[Python / molpy boundary](python-molpy-boundary.md)** — the acyclic
  dependency order between molpy, the C++ library, the CLI and the
  Python package.
- **[Releasing the Python package](release.md)** — what goes to PyPI, how
  users build the native extension with pip, and how a tag is published.

## Codebase map

| Directory | Role |
|---|---|
| `core` | the CUDA-free contract layer both backends share: precision tiers, `Mat3`, units, device tags, Frame schema, the `Driver<PhaseEnum, DeviceTag>` template, `Plan`, phases, `Role`, `Verdict` |
| `cpu`, `src/cpu` | CPU backend — frame, drivers and one directory per method domain |
| `cuda`, `src/cuda` | CUDA backend — the same directories; device kernels, transfers, asynchronous output |
| `electronic`, `potentials`, `semiempirical`, `portable` | tables and formulas that both backends read |
| `tests` | **unit tests only** — one function or method each, at millisecond scale |
| `regressions` | end-to-end checks against physical principles, one file for each principle |
| `benchmarks` | timing of Atomiverse itself; never registered with ctest |
| `examples` | API examples in C++, Python and for the CLI |
| `docs` | this site |

Each backend root holds **directories only** — one per pillar (`frame/`,
`driver/`, `component/`), infrastructure cluster (`communication/`,
`neighbor/`, `asynchronous/`, `device/`), or method domain (`dynamics/`,
`montecarlo/`, `minimize/`, `scf/`, `planewave/`, `gpw/`, `semiempirical/`, …).
Names are full English words, and the same feature lives in the same directory
on every backend: virial stress is always `observe/`, neighbor structures
always `neighbor/`. A CPU-only domain is simply absent under `cuda/`, never
renamed there.

## Where does my change belong?

Ask in order:

1. Is it a concept **both backends** must name? → `core`.
2. Is it CPU-only algorithm work (dense linear algebra, post-processing)? → `cpu`.
3. Is it staged GPU execution, device memory, or async host transfer? → `cuda`.
4. Is it a new **method** (a way to get energy and forces)? → a **concrete
   class** owning its own Hamiltonian, parameters and stages — `RHF`, `PW`,
   `GpwDft`, `DFTB2`. There is no generic solver base and no method *category*;
   a method that runs a loop is itself a `Driver<Phase>` node.
5. Is it a new **algorithm** (integrator, optimizer, mover)? → a **Component**,
   never a driver subclass. A new Driver preset is justified only when the loop
   *topology* is genuinely new.
6. Does it need a test? A single-function unit test in `tests/`. Anything
   end-to-end — a full solve, a trajectory — is a row in `regressions/`, never a file in `tests/`.

## Maintaining these docs

The rules are in the skill `atomiverse-docs`. The site is built with
[Zensical](https://zensical.org) and the shared
[MolCrafts theme](https://github.com/MolCrafts/molcrafts-zensical-theme); configuration and
navigation live in `zensical.toml`.
