# Core Concepts

Atomiverse is a **staged loop** with pluggable physics. Three names cover
almost every public surface:

| Pillar | Owns | You write |
|--------|------|-----------|
| **Frame** | System state (positions, box, meta, topology) | Fill once, read results back |
| **Component** | One step of work (force, integrate, observe, write) | Construct and register |
| **Driver** | The loop (stages + plan + when to stop) | Pick a preset, call `run` |

Behind them, one **Runtime** per run holds the shared infrastructure (frame
binding, MPI, profiling). Nested drivers borrow it. You never create it.

## Frame

`cpu::Frame` is the system: positions, box, topology and results. Its numbers
are in the unit style of the run, which you choose with
`driver.set_units("metal")` (eV, Å, ps), `"real"` (kcal/mol, Å, fs) and so on.
The default is `lj`, reduced units. An electronic method called on its own
(`rhf.calc_energy(frame)`) reads Å and writes eV; its own getters report
Hartree. There is no separate "system" object beside the frame.

```cpp
cpu::Frame frame(n);
auto x = frame.span(kAtom_x);
// … fill x, type, mass …
frame.box = cpu::Box::cubic(L);
```

CUDA workflows use an analogous device frame; transfers are explicit
(`cpu::to_cuda` / `cuda::to_cpu`). See [Backend switching](backend-switching.md).

## Component

A component does **one** thing at a **typed stage** of the plan:

- force / energy sources: `PairLJCut`, `cpu::scf::RHF` (and the other
  concrete Gaussian methods), `cpu::pw::PW`, …
- dynamics: `VelocityVerlet`, thermostats, barostats
- optimizers / movers: `LBFGS`, `TranslateMove`
- observers / recorders: `RDF`, `Thermo`, `XyzRecorder`

Lifecycle: `build()` once → `launch()` every iteration → `destroy()`.
No allocation in `launch()`.

Registration is ownership-explicit:

```cpp
sim.set_evaluator(cpu::PairLJCut{eps, sigma, rcut});  // takes ownership
sim.on(md::Phase::force).add(cpu::scf::RHF{cpu::scf::BasisSet::STO3G});  // takes ownership
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
sim.on(md::Phase::force).add_ref(rhf);                // borrows
```

## Driver (presets)

You do not subclass `Driver<>` for ordinary work. You construct a **preset**
— a loop node whose constructor attaches the defaults that job wants:

| Preset | Job | Stops when |
|--------|-----|------------|
| `cpu::Evaluate` | single point | one pass |
| `cpu::md::MD` | molecular dynamics | step budget |
| `cpu::minimizer::Minimize` | geometry optimization | `ForceConverged` (or budget) |
| `cpu::mc::MC` | Monte Carlo | trial budget |
| `cpu::vib::Hessian` | vibrations | fixed 6N displacements |
| `cpu::PathDriver` | CI-NEB / path | all replicas converged |

```cpp
cpu::md::MD sim;
sim.set_units("metal");                               // eV, Å, ps
sim.set_integrator(cpu::md::VelocityVerlet{0.0005});  // 0.5 fs
sim.set_evaluator(cpu::PairLJCut{0.0104, 3.4, 6.8});
sim.set_neighbor(cpu::NeighborList<>{6.8, 0.3});
sim.build();
sim.run(frame, 1000);
```

There is no *category* of driver for electronic structure. A method is a
**concrete class** — `RHF`, `UHF`, `RKS`, `PW`, `GpwDft`, `DFTB2` — that owns
its own Hamiltonian, parameters and workspace. Several of them run a loop of
their own, and a loop node is exactly what a Driver is, so those methods simply
*are* Driver nodes: `cpu::scf::RHF` is a `cpu::Driver<scf::Phase>` whose five
typed stages are `fock → mix → diagonalize → density → check`.

Because a Driver is an executable node, the same object serves standalone use
and use inside an outer loop. Bind it at the force stage and the MD loop is
unchanged; only the physics differs:

```cpp
// classical
sim.set_evaluator(cpu::PairLJCut{eps, sigma, rcut});
// ab initio — same slot, same Frame
sim.set_evaluator(cpu::scf::RHF{cpu::scf::BasisSet::STO3G});
```

`PW` and `GpwDft` mount the same way. `cpu::gpw::GPWEvaluator` wraps a `GpwDft`
for the electronic propagators (Car–Parrinello, second-generation CP, XL-BOMD).
See [Methods](methods.md).

## When the loop stops

Termination is a **policy**, not a hard-coded `if` inside a driver class.

- **`Criterion`** (plural) — *should we stop?* A Component the driver polls
  once per iteration. Compose with
  `add_criterion(...)`. Severity: **Stop > Converged > Continue**.
  Built-ins: `ForceConverged`, `StopOnNaN`, `AllReplicasConverged`.
  You can write your own outside the library.
- **`OutcomePolicy`** (singular) — *does this iteration count?*
  `Commit` / `Rollback`. MC attaches `Metropolis`; reject undoes the trial.

Algorithms publish metrics (`max_force`, energy, …); **criteria judge them**.
`driver.converged()` and `driver.stop_reason()` are on the loop, not on L-BFGS.

## Mental model for a new calculation

1. Build a **Frame** with geometry (and topology if needed).
2. Pick a **preset** for the job shape (MD / Minimize / Evaluate / …).
3. Attach **components** for forces, integration, I/O.
4. `build()` then `run(frame, budget)`.
5. Read results from the frame (and optional result objects on evaluators).

For which preset + evaluator to choose, see [Methods](methods.md).
For the scientific story behind each method, open the [Tutorial](../tutorial/).
