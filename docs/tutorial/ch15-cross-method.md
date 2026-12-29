# Comparing Models

Reusable software makes it possible to change an energy evaluator without
rewriting every numerical loop. A fair scientific comparison requires more:
the models must describe a common system and the reported quantities must
have compatible definitions.

**Learning goals.** Separate interface reuse from physical equivalence,
design a controlled model comparison, and report reproducible evidence.

**Before you begin.** At least one force model,
[Geometry Optimization](ch12-geometry-optimization.md), and
[Trajectory Analysis](ch13-observables.md).

## What a comparison holds fixed

An argon-like Lennard–Jones evaluator does not become a water model simply
because it fits the same driver as an electronic evaluator. Replacing a pair
potential by HF shows the interface; it is not an accuracy
comparison for a covalent molecule. Choose models intended for the target
material and distinguish their Hamiltonians and reference energy zeros.

For water, supported AM1, HF, and DFT descriptions can be compared through
geometry, dipoles, forces, and consistently defined relative energies.
Start at one geometry. Then optimize independently and re-evaluate each
geometry with one common reference method. This separates the effect of
geometry from the effect of the energy model. A Hessian used as an equilibrium
spectrum should be evaluated at that method's own stationary geometry.

## Moving nuclei on an electronic surface

Born–Oppenheimer dynamics uses an adequately converged electronic state at
each nuclear step. Its conservative energy is
$H=\sum_A\mathbf p_A^2/(2m_A)+E_{\mathrm{BO}}(\mathbf R)$.
Extrapolating earlier electronic states can save iterations but does not
relax the target force accuracy. Extended-Lagrangian and Car–Parrinello
schemes add electronic dynamics and require their own parameter analysis;
they are not merely alternative names for converged BO steps.

Long trajectories are sensitive to tiny numerical differences. Compare
distributions and correlations with uncertainty, rather than demanding
pointwise trajectory agreement. Keep physical duration, preparation,
constraints, and sampling definitions fixed in a comparison.

## Models and interfaces

A time integrator, a geometry optimizer, and a single-point driver do not
depend on where forces come from. They need something that fills
`kAtom_fx/fy/fz` and `kEnergy` at the right phase. That replaceable object is the
**Evaluator**.

Once method is a force provider, **cost versus accuracy** becomes a property
of that one object, cleanly separated from everything else:

- A **classical** evaluator (`PairLJCut` + bonded terms) costs $O(N)$ per
  step with a small constant. It is accurate only insofar as its
  parameters were fit to the chemistry you are studying.
- A **quantum** evaluator (such as `RHF`) costs a full self-consistent-field
  solve per step — orders of magnitude more — but is *transferable*: it needs
  no per-system parameters and describes bond breaking, polarization, and
  charge transfer that no fixed force field captures.

You choose that trade-off with one constructor, without touching the workflow
around it.

## Practice plan

Build a water study in stages: fixed-geometry energies and force checks,
independent optimizations, common-reference re-evaluations, and harmonic
modes. Add dynamics only after the force consistency tests pass.

Record source revision, inputs, data checksums, commands, settings, and
stopping reasons. Label analytic expectations, published numbers, and new
measurements separately. Unsupported or failed cases belong in the report,
not silently outside the table. Begin with the smallest experiment that can
resolve the physical question; larger calculations are not inherently more informative.

> **Build flags.** The quantum half of the comparisons below needs a CPU build with
> `-DATV_BUILD_HF=ON`; AM1 needs `ATV_BUILD_SEMIEMPIRICAL`, which is ON by default.

## Evaluator composition

The CPU drivers have different phase enums, but each has one phase for the
evaluator (`evaluate` or `force`):

```text
cpu::Evaluate            : prepare → evaluate → finalize
cpu::md::MD              : initial_integrate → … → neighbor → pre_force → force → post_force → final_integrate → end_of_step
cpu::minimizer::Minimize : search_direction → line_search → force → convergence_check → end_of_step
cpu::vib::Hessian        : setup → displace → force → accumulate → diagonalize → thermochem → end_of_step
```

Any component whose `provides_force()` (or, for single points,
`provides_energy()`) is true fits that phase on *any* of the
four drivers. The driver checks that the phase is filled and runs it; it
does not depend on what the evaluator *is*.

## Workflow comparison

Take a molecular system in a `cpu::Frame` and walk it through the three
workflows. Keep the evaluator abstract for a moment by defining two:

```cpp
using namespace ATV;

// Classical force provider (parameters are illustrative)
auto make_classical = []{ return cpu::PairLJCut{0.0104, 3.4, 6.8}; };

// Quantum force provider: RHF/STO-3G, forces on by default
auto make_quantum = []{ return cpu::scf::RHF{cpu::scf::BasisSet::STO3G}; };
```

### Single-point energy — `cpu::Evaluate` / `cpu::single_point`

The `cpu::single_point` helper wraps the one-pass `cpu::Evaluate` driver
around a single evaluator or method-driver. For an energy-only quantum single
point, turn the gradient off so the method stops writing the force columns and
skips the gradient work:

```cpp
auto scf = make_quantum();
scf.set_compute_force(false);             // energy only

cpu::single_point(frame, scf);            // metal units: kEnergy in eV
double e_ha = scf.energy();   // and in Hartree on the method
```

For a classical single point, drive `cpu::Evaluate` directly with the
categorical setters (a pair potential needs a neighbor list):

```cpp
cpu::Evaluate eval;
eval.set_units("metal");                  // eV, Å
eval.set_evaluator(make_classical());
eval.set_neighbor(cpu::NeighborList<>{6.8, 0.3});
eval.build();
eval.run(frame);                          // frame.meta.get(kEnergy) (eV)
```

### Geometry optimization — `cpu::minimizer::Minimize`

The optimizer driver takes an `Optimizer` component (LBFGS/CG) plus *any*
force evaluator at the `force` phase:

```cpp
cpu::minimizer::Minimize opt;
opt.set_units("metal");
opt.set_optimizer(cpu::minimizer::LBFGS{5, 0.01, 10});
opt.add_criterion(cpu::ForceConverged{0.05, 0.03, 0.1, 0.05, 1e-3});

// Ab initio geometry optimization:
opt.on(minimizer::Phase::force).add(make_quantum());
//   ── OR ── classical relaxation:
// opt.set_evaluator(make_classical());
// opt.set_neighbor(cpu::NeighborList<>{6.8, 0.3});

opt.build();
BigInt iters = opt.run(frame, /*max_iter=*/100);
```

### Molecular dynamics — `cpu::md::MD`

Classical MD and AIMD differ only in the evaluator; a pair potential also needs
a neighbor list. The integrator, thermostat, and observers are the same:

```cpp
cpu::md::MD sim;
sim.set_units("metal");                                        // eV, Å, ps
sim.set_integrator(cpu::md::VelocityVerlet{/*dt=*/0.0005});    // 0.5 fs
sim.set_thermostat(cpu::md::NoseHoover{300.0, 0.1, 0.0005});   // NVT, tau = 100 fs

// Classical MD:
// sim.set_evaluator(make_classical());
// sim.set_neighbor(cpu::NeighborList<>{6.8, 0.3});
//   ── OR ── AIMD:
auto quantum = make_quantum();
quantum.set_predictor(3);
sim.on(md::Phase::force).add(std::move(quantum));

sim.set_thermo(100);
sim.build();
sim.run(frame, n_steps);
```

Two settings of the method matter here:

- **`set_compute_force(bool)`** — on by default (writes the `kAtom_fx/fy/fz`
  columns); turn it off for energy-only single points.
- **`set_predictor(order)`** — the ASPC density predictor-corrector. For MD it
  extrapolates the density matrix from previous steps (see below). It helps
  only when the geometry changes smoothly from step to step, as in MD.

## Born–Oppenheimer dynamics

*Ab initio* molecular dynamics (AIMD) takes its forces from an electronic
method at every step. The most common variant, a converged SCF at each
nuclear configuration, is **Born–Oppenheimer MD (BOMD)**. The example
[`07_aimd.cpp`](https://github.com/MolCrafts/Atomiverse/blob/master/examples/cpp/07_aimd.cpp)
propagates H₂ for
50 fs of NVT at 100 K on RHF/STO-3G forces. Some practical points follow.

**ASPC saves SCF iterations.** The Always Stable Predictor-Corrector
(ASPC) of Kolafa exploits the smoothness of nuclear motion: because the density
matrix changes slowly between adjacent steps, a Lagrange extrapolation from the
last $K$ steps is a better SCF guess than a generic one. The full signature is:

```cpp
scf.set_predictor(/*order=*/3, /*corrector_steps=*/2,
                  /*corrector_tol=*/1e-4, /*fallback=*/true);
```

The corrector is a loose SCF of a few iterations; with `fallback` the full SCF
runs when it does not converge. Small systems converge so fast that the
predictor saves little. Measure the time and the energy drift of your own system
with and without it.

**Reading the output.** The example prints lines of this form:

```text
[aimd] step=1   PE_eV=  -30.3887  KE_eV=  0.0129  T_K=  99.61
[aimd] step=100 PE_eV=  -30.1052  KE_eV=  0.0242  T_K= 186.94
```

`PE_eV` is the SCF total electronic energy plus nuclear repulsion (the same value
`frame.meta.get(kEnergy)` carries). `KE_eV` is the classical nuclear kinetic energy
that the driver writes at `end_of_step`. `T_K` is the
instantaneous kinetic temperature, $T = 2 E_{\mathrm{kin}} / (N_{\mathrm{dof}}
k_B)$ with $N_{\mathrm{dof}} = 3N - 3$ (centre of mass removed).

**Small-system fluctuations are huge — and correct.** H₂ has only three degrees
of freedom after centre-of-mass removal, so its instantaneous temperature can
swing between 50 K and 700 K even when the ensemble average is 100 K. This is
correct equilibrium thermodynamics for a tiny system, not a thermostat bug: trust
ensemble averages over many trajectories, never a single short one. (This is the
analysis-side lesson of [Trajectory Analysis](ch13-observables.md): an observable is a
trajectory average, not an instantaneous reading.)

**Periodic wrapping.** The neighbor and integration steps can wrap an atom across
a face of the cell, but a molecular SCF treats the molecule in open space. The
method uses the image flags `kAtom_image` to join a molecule that a run
wrapped, so you do not have to centre the atoms.

**Choose the method for the temperature.** RHF cannot describe homolytic bond
cleavage: the closed-shell ansatz forces both electrons into one spatial orbital,
giving an unphysical H⁺ + H⁻ admixture at large separation, a wrong dissociation
curve, and wrong-sign forces in an intermediate range. In a hot RHF trajectory
the molecule appears to "fly apart" once thermal motion samples that region. The
example runs at 100 K, well below where the RHF curve fails; for hot AIMD, swap
the SCF configuration to UKS with a GGA functional
([Density Functional Theory](ch05-kohn-sham-dft.md)).

## A reusable calculation protocol

Each driver combines with each evaluator:

```text
cpu::Evaluate            + PairLJCut     = classical single point
cpu::Evaluate            + scf::RHF  = quantum single point
cpu::minimizer::Minimize + PairLJCut     = classical relaxation
cpu::minimizer::Minimize + scf::RHF  = ab initio geometry optimization
cpu::md::MD              + PairLJCut     = classical molecular dynamics
cpu::md::MD              + scf::RHF  = ab initio molecular dynamics
cpu::vib::Hessian        + PairLJCut     = force-field vibrational analysis
cpu::vib::Hessian        + scf::RHF  = ab initio vibrational analysis
```

A new functional, force field, or machine-learned potential is a new evaluator
that fits all of these. A new loop, such as the Monte Carlo driver `cpu::mc::MC`
or the nudged-elastic-band driver `cpu::PathDriver`, uses the evaluators
that exist.

## Comparing accuracy and cost

Run the *same* molecule through classical and quantum optimization:

- **The workflows are the same.** Both optimizations use the same
  convergence criterion, return an iteration count,
  and leave the relaxed geometry on the `cpu::Frame`. Both MD
  runs print the same thermo columns.
- **The cost and the accuracy differ.** The quantum step is a full SCF. In exchange, the
  quantum run gets the physics right where the force field's parameters were
  never fit — the canonical example being bond dissociation, where a
  fixed-form classical potential cannot break a bond and an SCF (with an
  appropriate method) can.

The disciplined way to report a cross-method comparison is to name each
number's class. "Classical and quantum optima differ by X Å" is a
**physical-approximation** statement about the two *methods*. "The AIMD total
energy drifts by less than Y eV/atom/ps under NVE" is a
**numerical-tolerance** statement about the *integrator*, independent of which
evaluator produced the forces. And "a fresh single point on a mid-trajectory
snapshot reproduces the propagation force to ~1e-5 eV/Å" is the internal
consistency check that the evaluator carries no illegal step-to-step state.

## Reference checks

- [`regressions/test_conservation.py`](https://github.com/MolCrafts/Atomiverse/blob/master/regressions/test_conservation.py)
  runs one NVE check, the energy error at two time steps and the total momentum,
  for a classical force field and for an electronic method.
- [`regressions/test_force.py`](https://github.com/MolCrafts/Atomiverse/blob/master/regressions/test_force.py)
  checks that the forces of every method are the derivative of its energy.
- Recorded runs: [H₂ RHF/STO-3G BOMD](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/dynamics/bomd/REFERENCE.md) and
  [RHF with a Lennard-Jones term in one driver pass](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/multiscale/qmmm/REFERENCE.md).

The accuracy of each evaluator is a separate question: see
[Molecular Dynamics](ch10-classical-md.md) for the classical forces and Chapters
[2](ch02-rhf.md), [6](ch06-hybrid-dft.md) and [14](ch14-vibrations.md) for the
electronic ones.

## Questions for reflection

How would you isolate a geometry effect from a Hamiltonian effect? Why does divergence between two long trajectories not by itself establish an implementation error?
