# CPU Workflow Reference

What each loop runs, phase by phase. It goes with
[Simulation Workflows](../tutorial/ch00-architecture.md) of the tutorial; the reasons and the
contracts are in [CPU Internals](cpu-internals.md). Fragments with `…` are schematic.

## Electronic iteration

An electronic method such as `cpu::scf::RHF` is itself a loop node, a
`cpu::Driver<ATV::scf::Phase>` with the stages `fock → mix → diagonalize → density → check`
([SCF Is a Driver](cpu-internals.md#scf-is-a-driver-the-method-owns-the-loop)). Alone it runs
its own loop; at the force phase of another driver it runs nested. So the *same object* serves
three workflows:

- **Single-point energy.** `cpu::scf::RHF rhf{BasisSet::STO3G}; rhf.calc_energy(frame);`
- **Geometry optimization.** `cpu::minimizer::Minimize + LBFGS`, with
  `opt.on(minimizer::Phase::force).add(cpu::scf::RHF{basis})` (the example in
  [Geometry Optimization](../tutorial/ch12-geometry-optimization.md))
- **Ab initio molecular dynamics.** `cpu::md::MD + VelocityVerlet + NoseHoover`,
  with an `RHF` at `md::Phase::force` after `rhf.set_predictor(3)` —
  the ASPC predictor warm-starts the density across steps (the example in
  [Comparing Models](../tutorial/ch15-cross-method.md))

Same method. Three different drivers. Same `cpu::Frame`.

## Step ordering

Each preset compiles its plan against a fixed, named **phase order**
(`core/stage.h`). For `cpu::md::MD` the phase order is:

```text
initial_integrate → post_integrate → pre_exchange → pre_neighbor → neighbor
    → pre_force → force → post_force → final_integrate → end_of_step
```

For `cpu::minimizer::Minimize` the order is:

```text
search_direction → line_search → force → convergence_check → end_of_step
```

For `cpu::Evaluate` (single-point work) the order is:

```text
prepare → evaluate → finalize
```

There is **no `driver.add(component)`**. Every registration goes one of two
ways:

- A **categorical setter** — `set_evaluator`, `set_neighbor`, `set_integrator`,
  `set_thermostat`, `set_barostat`, `set_optimizer`, `set_observer`,
  `set_record`, `set_thermo`. The setter consults the component's
  `default_bindings()` (or a fixed phase of its own) to decide where it lands,
  so you never name the phase.
- **Explicit placement** — `driver.on(phase).add(Component{...}, order)`. The
  `PhaseBuilder` returned by `on(phase)` is the only public carrier of `add`,
  and the phase is always written out. This is the road for anything without a
  categorical setter of its own.

Both roads have the same ownership rule: the `add` / `set_*` form takes an
**rvalue** and transfers ownership into the driver; `add_ref` / `set_*_ref`
**borrows** a component you own (declare it before the driver so the driver
dies first). Plain `add(lvalue)` is `= delete`d — there is no implicit borrow.

Negative orders run before positive orders, so user observers (default `0`) sit
naturally after infrastructure (negative orders).

(Python's `sim.add(...)` *is* a single dispatching convenience on the binding
layer. It has no C++ counterpart; do not translate it back.)

## Evaluation, optimization, and dynamics

Here is the same picture for all three CPU drivers, with the bits that
differ called out.

### Classical molecular dynamics — `cpu::md::MD`

```text
loop for n_steps:
    initial_integrate  ← VelocityVerlet first half-kick + drift
    neighbor           ← NeighborList rebuild, when it is due
    pre_force          ← ZeroForces, ZeroEnergy
    force              ← PairLJCut / BondHarmonic / AngleHarmonic / …
    post_force         ← components that change the summed force
    final_integrate    ← VelocityVerlet second half-kick
    end_of_step        ← KineticEnergy, Thermo, XyzRecorder, RDF
```

`MD::run(frame, n_steps)` exits after `n_steps` iterations. There is no
convergence concept — the step budget specifies elapsed integration work, not statistical convergence — so `MD` attaches no criterion by default. If you want it to
bail out early (energy has gone to NaN, the box has melted), attach a
criterion: `sim.add_criterion(cpu::StopOnNaN{})`.

### Geometry minimization — `cpu::minimizer::Minimize`

```text
loop until converged or max_iter:
    search_direction   ← LBFGS / CG computes a descent direction
    line_search        ← the trial steps of LBFGS / CG
    force              ← PairLJCut / SCF / … (same evaluators as MD!)
    convergence_check  ← LBFGS / CG *measure*: max force, displacement, ΔE
    end_of_step        ← recorders
```

`Minimize::run(frame, max_iter)` exits as soon as its criterion says
`Converged`. The distinction is between measurement and decision: at the `convergence_check` phase the optimizer
**measures** (it publishes max force, RMS force, displacement and ΔE
into the loop's `ConvergenceMetrics`), and the **criterion decides** whether
those numbers are good enough. `Minimize` attaches `cpu::ForceConverged`
— the five-criteria test — for you, so a single `LBFGS{...}` instance is
still all you have to add. But the tolerances live on the criterion, and
you ask the *driver* for the verdict afterwards:

```cpp
opt.run(frame, 100);
if (opt.converged()) { /* … */ }
std::cout << opt.stop_reason() << "\n";   // which criterion ended the loop
```

### Single-point evaluation — `cpu::Evaluate`

```text
exactly once:
    prepare    ← ZeroForces, ZeroEnergy
    evaluate   ← SCF / PairLJCut / BondHarmonic / …
    finalize   ← (recorders that read the final state)
```

`Evaluate::run(frame)` runs the registered evaluators once and stops.
This is the tool for "compute the energy and forces at this geometry, do
not change the geometry". `cpu::single_point(frame, evaluator)` is the
tiny convenience helper around it.

## Subsystem composition

The three loops compose by *swapping force providers*, not by writing a new driver.

```text
cpu::md::MD              + PairLJCut         = classical MD
cpu::md::MD              + scf::RHF          = AIMD
cpu::minimizer::Minimize + LBFGS + PairLJCut = classical relaxation
cpu::minimizer::Minimize + LBFGS + scf::RHF  = ab initio geometry opt
cpu::Evaluate            + PairLJCut         = classical single-point
scf::RHF{basis}.calc_energy(frame)                   = quantum single-point
```

The driver does not know whether the force is empirical or quantum-mechanical; it only
requires that something registered on the `force` phase provides energy or forces.
