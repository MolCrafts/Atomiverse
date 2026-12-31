---
name: atomiverse-source
description: >-
  Rules for Atomiverse C++ and Python source: public API shape, Driver/Component/Frame
  architecture, naming, and the steps to add a method, component or binding. Use before writing
  or reviewing code in include/, src/, app/ or python/src/, on either backend.
---

# Atomiverse source conventions

For writing and for reviewing. Code under `cuda/` also follows skill `atomiverse-cuda`.

## Hard rules

Refused by a check or in review.

- **Frame is the only public token.** Positions, species, charges, masks, topology, energies,
  forces, box and metadata live on `Frame` (`blocks` + `meta` + `box`). No parallel `*System`,
  `AtomList` or `SinglePoint` class. `Context`, `BuildContext`, `LaunchContext` and
  `SolverContext` are private to the engine: users never fill, subclass or pass one.
- **Set one value, derive the rest.** A class that computes takes its parameters in the
  constructor (`RHF{BasisSet::STO3G, charge, tol}`) or through `set_*`, and shows them through
  const getters. clang-tidy refuses a public member in a class with state, two hooks a
  writable attribute in Python.
  - What follows from other values is computed unless the caller sets it (`residual_tol` from
    `tol`). "Not set" is `std::optional`, never a magic 0.
  - One `set_*` takes the values that only make sense together
    (`set_k_points(MonkhorstPack{...})`), checks them at once and invalidates what was built
    from the old ones. No setter per field.
  - Choices that exclude each other are one value (`set_dispersion(D3{...})`), never several
    `bool`s. Plain value types (`MonkhorstPack`, `D3`) keep public fields.
- **No Config bags, no factories:** no `*Config`, no `make_*`, `build_*` or `create_*` that
  returns an object. Exceptions: free mathematics without an owner, constructors of lookup
  tables, private logging and async infrastructure, `ATV::make_binding`, and the
  `make_*_plan` functions of the communication layer.
- **Region and selection are Frame fields,** never `set_region`, `set_mask` or index lists in a
  constructor. A missing or invalid field throws and says how to provide it. One exception:
  `MeanFieldMethod::set_ghost_atoms`.
- **Columns are `span`, metadata is `get`:** `frame.span(ColKey)`, `frame.meta.get(MetaKey)`.
- **A pair style needs a registered `NeighborList`;** `build()` throws without one. Never walk
  all pairs instead.
- **Ghost data is declared.** A component that reads a ghost column lists it in
  `declare_ghosts()` in the same change. Without it the column holds garbage that passes
  every force-balance check.
- **No allocation in `launch()`.** Everything is sized in `build()`.
- **Messages go through `core/log.h`,** never to `stderr` or `stdout` (hook
  `log-through-logger`).
- **SIMD is portable xsimd:** no intrinsics, no kernel per architecture, no global
  `XTENSOR_USE_XSIMD`. A vectorized reduction needs a stated tolerance.
- **Zero findings** of clang-tidy and zero compiler warnings. `// NOLINT(<check>): <reason>`
  only for a false positive or a deliberate choice.

## Architecture

**Driver** owns the loop, **Component** is one operation of a step, **Frame** is the state.

- **A Driver is a staged loop, not a category:** a typed phase enum, iteration and a
  termination policy. `MD`, `Minimize`, `MC`, `Evaluate`, `Hessian` and `PathDriver` are
  presets. A new preset needs a new loop topology.
- **A new algorithm is a Component** (integrator, optimizer, mover), never a driver subclass:
  `build()`, then `launch()` N times, then `destroy()`. `on(phase)` is the only way to
  register: `add(rvalue)` transfers, `add_ref(lvalue)` borrows.
- **An Observer computes, a Recorder writes.** Never both in one class.
- **Algorithms never judge themselves.** `LBFGS` and `CG` publish `ConvergenceMetrics`, a
  `Criterion` judges, an `OutcomePolicy` decides whether an iteration counts.
- **Composition over inheritance.** AIMD is `MD` with an electronic evaluator; QM/MM adds MM
  evaluators and a connection layer. Inherit `Concrete -> Kind -> Component`. One more level
  only where it holds a contract that other code reads or state that its subclasses share
  (`Pair`, `KSpace`, `MeanFieldMethod`).
- **A method is concrete.** `RHF`, `RKS`, `AM1`, `PW`, `GpwDft` and `DFTB2` own their
  Hamiltonian, parameters and stages. No generic solver base. Only a real SCF loop is a
  `Driver<Phase>`.
- **One word and one verb per role,** the same on CPU, CUDA and in Python:

  | Role | Verb |
  |---|---|
  | *Evaluator*: a Frame in, its energy, forces or stress out (`LJCut`, `RHF`, `PW`) | `calc_energy(frame)`, `calc_forces(frame)`, `calc_stress(frame)` |
  | excited states on a converged reference | `solve(n_states)` |
  | loops, and analyses without an energy | `run` |
  | *Solver*: an algorithm for equations (`EigenSolver`, `PoissonSolver`), never a method | |

- **Frame identity** is `kAtom_type` (force-field type) and `kAtom_atomic_number` (species). A
  source that lacks one leaves it out, the consumer throws. Never fill in zeros or derive one
  from the other. No scratch data of a method on the Frame.
- **`Frame` alone owns `nlocal`, `nghost` and capacity.** Resolve atoms by tag where rows move.
  The Box stores lattice vectors in columns (`r = H s`).
- **Backends are separate.** A CUDA class never inherits from or copies a CPU class. Only
  rules, tables and scalar laws that both read are shared, in `core/` and the shared trees.
- **No analysis in C++;** it belongs to molpy. The capsule name comes from
  `molrs::frameref_capsule_name()`, never from a package name.

## Conventions

- **Files:** CPU `.h`/`.cpp`, CUDA `.cuh`/`.cu`. A backend root holds directories only, with
  full English names, the same on both backends. A domain that only the CPU has is absent
  under `cuda/`, never renamed.
- **Namespaces** follow the directories: `ATV::cpu::scf`, `ATV::cuda::md`; code under
  `internal/` is in the matching `internal` namespace.
- **Names:** `declare_*` is structure, `require_*` a dependency, `on_*` an event. Use
  `ATV::slot_of(phase)`, never a cast of a phase to `int`.
- **Units** follow the run's unit style (`set_units`, in Python `units=`). An electronic method
  converts at its own boundary. Document the unit of every public number.
- **Style** is Microsoft's: `.clang-format` and `.clang-tidy`, each deviation with its reason
  in the file.
- **Inline until the second real use,** or until a unit test must reach it. Domain concepts
  are types with methods; a free function is for a true free operation. No `run_everything`.
- **Python** names live at `atv.<category>.<name>` (`atv.potentials.pair.LJCut`) and nowhere
  else; the package itself holds the categories, `Evaluate` and `single_point`. Write
  `import atomiverse as atv`. Properties are read-only.

## Adding a method or component

1. Look for the row in `docs/roadmap/` and for an existing class to extend.
2. Choose the kind and the phase. `docs/developer/extending-components.md` explains both.
3. Write the header under `include/atomiverse/<backend>/<domain>/` with `@brief`, `@param` and
   units, and the source at the mirrored path under `src/`. List the source in
   `CMakeLists.txt` under the option of its domain.
4. Bind it in `python/src/bindings/` and name it in the package. Add nothing in Python that
   computes.
5. Add the unit test and the regression row (skill `atomiverse-test`), the API entry and the
   roadmap mark (skill `atomiverse-docs`).

A new domain also needs its own `ATV_BUILD_<DOMAIN>` option (skill `atomiverse-build`).

## Gotchas

- An energy change needs a fresh check of the forces and the stress, also when only the
  speed was touched.
- `long double` has no more digits than `double` on Apple silicon. Code that rests on it
  belongs under `ATV_BUILD_EXTENDED_PRECISION`.
- Never compare a rounded quantity with an exact one: a tolerance on coordinates includes
  the spacing of the numbers at that magnitude.
- `XTENSOR_USE_XSIMD` set globally breaks `reshape_view` in `xc_grid_engine.h`.
- Native exchange-correlation functionals agree with the reference library of the optional
  test (`ATV_BUILD_XC_ORACLE`) to 1e-12.
- "Known debt" in `docs/developer/project-contract.md` lists what must not be extended.
