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
because it fits the same driver as an electronic evaluator. The inherited
pair/HF substitution is an interface illustration, not an accuracy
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

In most simulation software, "run a classical MD" and "run an *ab initio*
MD" are different programs with different input decks, different data
structures, and different mental models. Atomiverse rejects that split. It
observes that a time integrator, a geometry optimizer, and a single-point
evaluator do not actually *care* where forces come from — they only care that
*something* fills `kAtom_fx/fy/fz` and `kEnergy` at the
right phase. So "method" is factored down to a single replaceable object: the
**Evaluator**.

Once method is a force provider, **cost versus accuracy** becomes a property
of that one object, cleanly separated from everything else:

- A **classical** evaluator (`PairLJCut` + bonded terms) costs $O(N)$ per
  step with a small constant. It is accurate only insofar as its
  parameters were fit to the chemistry you are studying.
- A **quantum** evaluator (`SCF`) costs a full self-consistent-field
  solve per step — orders of magnitude more — but is *transferable*: it needs
  no per-system parameters and describes bond breaking, polarization, and
  charge transfer that no fixed force field captures.

The architecture's payoff is that you choose that trade-off with a single
constructor, at the last possible moment, without touching the workflow
around it.

## Practice plan

Build a water study in stages: fixed-geometry energies and force checks,
independent optimizations, common-reference re-evaluations, and harmonic
modes. Add dynamics only after the force consistency tests pass.

Record source revision, inputs, data checksums, commands, settings, and
stopping reasons. Label analytic expectations, inherited numbers, and new
measurements separately. Unsupported or failed cases belong in the report,
not silently outside the table. Begin with the smallest experiment that can
resolve the physical question; larger calculations are not inherently more informative.

## Setup fragments

These original fragments and build notes are retained for reference.
They may omit initialization; use the complete model example when running code.

```cpp
// Classical
sim.set_evaluator(cpu::PairLJCut{eps, sigma, cutoff});
// AM1
// sim.on(md::Phase::force).add(cpu::semiempirical::AM1{});
// AIMD
// sim.on(md::Phase::force).add(cpu::scf::RHF{cpu::scf::BasisSet::STO3G});
```

> **Build flags.** The quantum half of every comparison below needs
> `ATV_BUILD_HF=ON` (**OFF by default**); the AM1 line needs
> `ATV_BUILD_SEMIEMPIRICAL`, which is ON by default. With `HF` off the
> `cpu::scf::…` headers are not installed at all.
>
> ``bash
> cmake -B build -DCMAKE_BUILD_TYPE=Release \
>       -DATV_BUILD_HF=ON -DBLA_VENDOR=OpenBLAS
> cmake --build build -j$(nproc)
> ``

## Evaluator composition

The CPU presets have different phase enums, but they share the `force`
phase as a common socket:

```text
cpu::Evaluate            : prepare → evaluate → finalize
cpu::md::MD              : initial_integrate → pre_force → force → post_force → final_integrate → end_of_step
cpu::minimizer::Minimize : search_direction → line_search → force → convergence_check → end_of_step
cpu::vib::Hessian        : setup → displace → force → accumulate → diagonalize → thermochem → end_of_step
```

Any component with `role() == Evaluator` and `Capability::Force` (or, for
single points, `Capability::Energy`) drops into that socket on *any* of the
four drivers. The driver validates the socket is filled and sequences it; it
never inspects what the evaluator *is*. That single indirection is the whole
trick, and it is why this book could teach RHF, UHF, DFT, hybrids, plane
waves, and classical force fields as *variations on one loop* rather than as
separate subsystems.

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

cpu::single_point(frame, scf);            // frame.meta.get(kEnergy) (eV) populated
double e_ha = scf.energy();   // and in Hartree on the method
```

For a classical single point, drive `cpu::Evaluate` directly with the
categorical setters (a pair potential needs a neighbor list):

```cpp
cpu::Evaluate eval;
eval.set_evaluator(make_classical());
eval.set_neighbor(cpu::md::NeighborList<>{6.8, 0.3});
eval.build();
eval.run(frame);                          // frame.meta.get(kEnergy) (eV)
```

### Geometry optimization — `cpu::minimizer::Minimize`

The optimizer driver takes an `Optimizer` component (LBFGS/CG) plus *any*
force evaluator at the `force` phase. Swapping classical for quantum is the
one-line change:

```cpp
cpu::minimizer::Minimize opt;
opt.set_optimizer(cpu::minimizer::LBFGS{5, 0.01, 10});
opt.add_criterion(cpu::ForceConverged{0.05, 0.03, 0.1, 0.05, 1e-3});

// Classical relaxation:
opt.on(minimizer::Phase::force).add(make_classical());
//   ── OR ── ab initio geometry optimization (one line different):
opt.on(minimizer::Phase::force).add(make_quantum());

opt.build();
int iters = opt.run(frame, /*max_iter=*/100);
```

### Molecular dynamics — `cpu::md::MD`

Identically, classical MD and AIMD differ only in the force-phase component.
The integrator, thermostat, and observers are untouched:

```cpp
cpu::md::MD sim;
sim.set_integrator(cpu::md::VelocityVerlet{/*dt=*/0.5});
sim.set_thermostat(cpu::md::NoseHoover{300.0, 100.0, 0.5});   // NVT

// Classical MD:
sim.set_evaluator(make_classical());
sim.set_neighbor(cpu::md::NeighborList<>{6.8, 0.3});
//   ── OR ── AIMD (swap the force provider):
auto quantum = make_quantum();
quantum.set_predictor(3);
sim.on(md::Phase::force).add(std::move(quantum));

sim.set_thermo(100);
sim.build();
sim.run(frame, n_steps);
```

The two method knobs that appear here are the workflow-tuning levers
this chapter is really about:

- **`set_compute_force(bool)`** — on by default (writes the `kAtom_fx/fy/fz`
  columns); turn it off for energy-only single points, where it also stops the
  method touching the force columns.
- **`set_predictor(order)`** — the ASPC density predictor-corrector. For MD it
  extrapolates the density matrix from previous steps, cutting the SCF
  iteration count by 30–50% on production-scale systems (see the AIMD deep-dive
  below). It is a *dynamics* optimization — meaningful only when the geometry
  changes smoothly step to step, which is exactly the MD case.

## Born–Oppenheimer dynamics

The MD row above is the single most consequential cell in the grid — *ab initio*
molecular dynamics (AIMD), where a fully converged SCF supplies the forces at
every time step. The most common variant, running a converged SCF at each
nuclear configuration, is **Born-Oppenheimer MD (BOMD)**. The runnable companion
propagates H₂ for
50 fs of NVT at 100 K on RHF/STO-3G forces. Nothing in the loop "knows" the
forces are quantum mechanical: the method writes the force columns
and the driver treats it like any other force provider. But four practical
points separate a toy run from a production one.

**ASPC makes BOMD affordable.** A naive BOMD runs a full SCF every step from a
generic guess. For H₂ that converges in two or three iterations, but a
hundred-atom system in a polarized basis can take 15–30 iterations per step,
making a 10 ps trajectory prohibitive. The Always Stable Predictor-Corrector
(ASPC) of Kolafa exploits the smoothness of nuclear motion: because the density
matrix changes slowly between adjacent steps, a Lagrange extrapolation from the
last $K$ steps is a far better SCF guess than a generic one. In Atomiverse it is
one method call with a full signature:

```cpp
scf.set_predictor(/*order=*/3, /*corrector_steps=*/2,
                  /*corrector_tol=*/1e-4, /*fallback=*/true);
```

On production-scale AIMD (water, peptides, transition-metal complexes), ASPC
commonly cuts the SCF iteration count by 30–50%, bringing the per-step cost to
roughly $1.2\times$ a single fresh SCF. For very small systems the picture
flips — each SCF converges so fast that ASPC's bookkeeping overhead exceeds the
savings — so treat `set_predictor(order)` as a production lever, not a universal win.

**Reading the output.** A typical AIMD run prints:

```text
[aimd] step=1   PE_eV=  -30.3887  KE_eV=  0.0129  T_K=  99.61
[aimd] step=100 PE_eV=  -30.1052  KE_eV=  0.0242  T_K= 186.94
```

`PE_eV` is the SCF total electronic energy plus nuclear repulsion (the same value
`frame.meta.get(kEnergy)` carries). `KE_eV` is the classical nuclear kinetic energy
from the auto-added kinetic component at `end_of_step`. `T_K` is the
instantaneous kinetic temperature, $T = 2 E_{\mathrm{kin}} / (N_{\mathrm{dof}}
k_B)$ with $N_{\mathrm{dof}} = 3N - 3$ (centre of mass removed).

**Small-system fluctuations are huge — and correct.** H₂ has only three degrees
of freedom after centre-of-mass removal, so its instantaneous temperature can
swing between 50 K and 700 K even when the ensemble average is 100 K. This is
correct equilibrium thermodynamics for a tiny system, not a thermostat bug: trust
ensemble averages over many trajectories, never a single short one. (This is the
analysis-side lesson of [Trajectory Analysis](ch13-observables.md): an observable is a
trajectory average, not an instantaneous reading.)

**A design note that shaped the method's force-phase launch.** `VelocityVerlet` wraps
atoms through periodic boundaries, but the SCF integral builder is not
minimum-image aware. If a boundary atom wrapped across the cell, the next SCF
would see the molecule ~one box length apart and collapse onto the unphysical
RHF ionic limit. To close that trap, the method reassembles the
molecule by minimum image relative to atom 0 before each integral build, then
restores the wrapped positions before returning — so any geometry inside the cell
is acceptable and you never have to centre atoms yourself. (The anchor-on-atom-0
scheme assumes a single isolated fragment per SCF call, matching the current
scope of CPU SCF.)

**Choose the method for the temperature.** RHF cannot describe homolytic bond
cleavage: the closed-shell ansatz forces both electrons into one spatial orbital,
giving an unphysical H⁺ + H⁻ admixture at large separation, a wrong dissociation
curve, and wrong-sign forces in an intermediate range. In a hot RHF trajectory
the molecule appears to "fly apart" once thermal motion samples that region. The
example runs at 100 K, well below where the RHF curve fails; for hot AIMD, swap
the SCF configuration to UKS with a GGA functional
([Density Functional Theory](ch05-kohn-sham-dft.md)) — *the same code path, one config different*,
which is exactly this chapter's thesis applied to a physics decision.

## A reusable calculation protocol

There is no new pattern to introduce here, because this chapter *is* the
pattern the whole book has been building toward. Every earlier "how the
pattern recurs" section pointed at this one:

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

Four drivers down the left, two evaluators across the top, eight distinct
computational-chemistry workflows in the grid — and every cell is *real*,
buildable code that shares one `cpu::Frame`, one component contract, and one
set of units. Adding a ninth workflow does not mean writing a ninth program;
it means writing one new evaluator (a new functional, a new force field, a
machine-learned potential) and dropping it into the socket, or adding one new
preset (the Monte-Carlo sampler `cpu::mc::MC`, the nudged-elastic-band
`cpu::PathDriver`) that reuses every evaluator that already exists.

That factorization — *one loop, many physics* — is the whole thesis of
Atomiverse, and the reason a single manual could teach classical mechanics
and quantum chemistry as one subject. You have now seen it hold across every
method the engine supports. The next method you reach for will be one line
different from the one you already know.

The following numerical material is retained from the source snapshot.
It was not rerun for this editorial revision; match its input and provenance
before using it as a validation target.

## Comparing accuracy and cost

Run the *same* molecule through classical and quantum optimization and you
should see the two hallmarks of this architecture:

- **The workflows are structurally identical.** Both optimizations converge
  by the same five-criterion rule, return the same `int` iteration count
  contract, and leave the relaxed geometry on the same `cpu::Frame`. Both MD
  runs report the same `step / PE / KE / T` thermo lines through the same
  `cpu::Thermo` component. Nothing downstream of the force phase can tell the
  two apart.
- **The cost is worlds apart, and the accuracy tracks it.** The classical
  step is microseconds; the quantum step is a full SCF. In exchange, the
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

## Reference and composition checks

The cross-method promise is validated at two levels.

**Composition.** The concrete method is tested to coexist, without conflict,
with every ensemble and driver it is supposed to plug into — Nosé-Hoover,
Langevin, and Berendsen-barostat MD; L-BFGS and CG minimization; and the
single-pass evaluate driver. These composition tests are what certify that
"swap the evaluator" is literally true and not just aspirational: the same
evaluator instance produces correct forces regardless of the loop it is
embedded in. A specific state-leakage regression confirms that at any point
in an ASPC-warmstarted run, a stand-alone single point on the snapshot
geometry agrees with the propagation force to ~1e-5 eV/Å — catching the one
failure mode (cached geometry-dependent state) that a pluggable evaluator
could introduce.

**End-to-end golden run.** The designated cross-method validation is a full
optimize-then-propagate workflow run once as a golden reference, checking that
the pipeline — build integrals, minimize, run dynamics, read observables —
produces the committed energies and geometry within tolerance. This is the
integration test that the *whole* architecture, not any one component, does
what the manual claims.

Underneath, each half of the swap stands on its own validated foundation: the
classical forces against LAMMPS ([Molecular Dynamics](ch10-classical-md.md)), the
quantum forces against PySCF (Chapters [2](ch02-rhf.md), [6](ch06-hybrid-dft.md),
[14](ch14-vibrations.md)). Cross-method validation does not re-derive those; it
certifies that *composing* them changes nothing about either.

## Reference provenance

Evaluator composition — a Gaussian SCF method standing in for a classical
force field inside the same MD loop — is proved end-to-end by
`lj_rhf_coupled`
and by the AIMD energy-conservation case
`h2_rhf_sto3g_aimd`;
that one driver shape serves several method kinds is
`harmonic_driver_matrix`.
the optimizer hot-swap (LBFGS ↔ CG on one `Minimize` driver) in
[`python/tests/test_minimizer.py`](https://github.com/MolCrafts/Atomiverse/blob/master/python/tests/test_minimizer.py).
The end-to-end golden cross-method run is the designated integration
validation for the "swap the evaluator" workflow.

## Questions for reflection

How would you isolate a geometry effect from a Hamiltonian effect? Why does divergence between two long trajectories not by itself establish an implementation error?
