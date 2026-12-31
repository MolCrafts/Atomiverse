# Molecular dynamics and minimization

The MD and minimization drivers and the components the tutorials mount on them.

Rendered from the header comments by the C++ handler of
`molcrafts-zensical-theme`; the [API map](index.md) says which entry point to start from.

--8<-- "dynamics-symbols.txt"

For [fixed-geometry charges](../tutorial/ch20-hf-properties-environment.md#qeq-charges-at-fixed-geometry),
call `QEq::run(frame, "metal")` after registering the atom types. In MD,
attach the component at `pre_force` to refresh charges as atoms move. It then
needs a neighbor list that covers its cutoff.

For [neutral shielded charges](../tutorial/ch20-hf-properties-environment.md#neutral-shielded-qeq),
use `set_type(type, chi, eta, gamma)` for every type. Supply the full hardness
in energy per charge squared and positive shielding in inverse length.
The all-atom solve uses one process, zero lower radius and no external
field. In Python, `sim.set_observer(model)` installs the pre-force update.
Supply forces separately.

::: ATV::cpu::md::QEq

::: ATV::cuda::md::QEq

::: ATV::cpu::PairLJPME

::: ATV::cuda::PairLJPME

::: ATV::longrange::LJMix

::: ATV::longrange::LJPart

For dispersion PPPM, attach one `PairLJPME` to `Evaluate` or `MD` and
supply a neighbor list covering the cutoff. For example, with types 0 and 1
and lengths in the run's units, use

```cpp
ATV::cpu::Evaluate driver;
driver.set_neighbor(ATV::cpu::NeighborList<>{5., .3});
driver.set_evaluator(ATV::cpu::PairLJPME{
    {{0, 0, .7, 1.1}, {1, 1, 1.3, .95}}, 5., .67, {24, 20, 30}, 6,
    ATV::longrange::LJMix::arithmetic, ATV::longrange::LJPart::full,
    {0., 0., .5}});
```

Here α is 0.67 in inverse length units. The last argument scales the bare LJ
interaction for the three special-bond shells in the Frame. Build the special
list from the bonds first. Each occupied type needs a diagonal row. Cross
rows override mixing. The default `full` sums `real` (unshifted repulsion
and screened attraction with special corrections) and `reciprocal` (mesh,
zero mode and self energy). Each selection contributes to the energy, pair
energy, forces and virial. Keep the mesh, topology and atom set fixed.
The mesh requires three periodic directions. For an orthorhombic or
triclinic cell, keep each perpendicular distance between opposite faces
above twice the cutoff, including after any deformation.

The mesh follows fractional coordinates. When the cell matrix $H$ changes,
the solver updates the Cartesian wavevectors $2\pi H^{-T} h$ for integer
modes $h$ and the six virial coefficients. A shear can change both even
when the volume stays constant.

For diffuse charges, `PairCoulSlaterCut` uses the approximation of
González-Melchor et al. (J. Chem. Phys. **125**, 224107, 2006). With
$t=2r/\lambda$ and $Q=k w q_i q_j$, the energy and force for $r<r_c$ are

$$
U=\frac{Q}{r}[1-(1+t/2)e^{-t}],\qquad
\mathbf F_i=\frac{Q}{r^3}[1-(1+t+t^2/2)e^{-t}](\mathbf r_i-\mathbf r_j).
$$

At coincidence the energy tends to $Q/\lambda$ and the force vanishes.
Both vanish at and beyond the common cutoff. There is no shift, self
energy, tail or reciprocal term. Supply Frame charges, a covering neighbor
list and, for nonunit shell weights $w$, the special list built from bonds.

Configure the pair before the first run. A driver that borrows the pair
keeps it built across consecutive MD calls. Both setters throw
`std::logic_error` during that time, so the cached forces and shell weights
stay consistent. After the driver releases the pair, you can configure it
again. Read the weights with `special_bonds()` and the explicit override
with `coulomb_constant()`. The latter stays empty when units supply the value.

::: ATV::cpu::PairCoulSlaterCut

For standalone real-space electrostatics, use `PairCoulDSF` (damped shifted
force) or `PairCoulWolf` (separate energy and force shifts). Both take
nonnegative damping in inverse length units and a positive cutoff. Supply
Frame charges and a neighbor list covering the cutoff. Pairs at the cutoff
are excluded. Each charge contributes self energy even when isolated.
Special weights subtract a fraction of the bare Coulomb interaction, so
a zero weight can leave a screened contribution. Build the Frame special
list before using nonunit weights.

The [complete C++ example](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/forcefield/damped-coulomb/replay.cpp)
uses this setup with a charged Frame named `f`:

```cpp
ATV::cuda::Evaluate eval;
eval.set_units("lj");
eval.set_neighbor(ATV::cuda::NeighborList{7, 0.5});
eval.set_evaluator(ATV::cuda::PairCoulDSF{0.32, 7});
eval.build();
eval.run(f);
```

::: ATV::cpu::PairCoulDSF

::: ATV::cpu::PairCoulWolf

::: ATV::cuda::PairCoulDSF

::: ATV::cuda::PairCoulWolf

### Fixed Cartesian components

For a local fixed-cell `Minimize` run with CG, L-BFGS, FIRE or steepest
descent, insert a `fixed_axes` block with scalar int32 columns `tag`,
`fixed_x`, `fixed_y` and `fixed_z`. Each tag must occur once in `atoms.tag`
and at most once in the block. Flags are 0 or 1. The union of the 1 flags
and the whole-atom `atoms.fixed` mask defines the locked coordinates.

The maximum force is the largest projected atomic force norm. RMS force
and displacement divide the squared sum by the number of free components
(or one if all are locked). Maximum displacement uses the largest free
component. Steepest descent omits displacement metrics. The Frame retains
all physical forces, including those on locks. Match the Frame and run
units. See the [example and wrapping limits](../tutorial/ch12-geometry-optimization.md#hold-selected-cartesian-components-fixed).

### Variable-cell minimization

Use the cell optimizers with a periodic Frame, a positive volume and
an evaluator that supplies the extensive virial. Omit `atoms.fixed` and `fixed_axes`.
`IsotropicCellRelax` scales all edges together. `AnisotropicCellRelax`
requires an orthorhombic box and at least one active axis. With scalar
pressure the `StressConverged` mask is independent of the relaxed axes.
`JointIsotropicRelax` takes a force step
normalized by the largest atomic force before scaling the displaced atoms.

For a component objective, construct `ATV::cpu::StressTarget` with
`StressTarget::Components` in xx, yy, zz, xy, xz, yz order. Use
`std::nullopt` to freeze a strain. Pass it to `TriclinicCellRelax`, or
pass `StressTarget::Diagonal` directly to `AnisotropicCellRelax`.
The default stress criterion follows the selected pressures. An explicit
stress criterion must match every selected component and pressure. A uniform
diagonal criterion therefore conflicts with any active shear. To choose
a tolerance in the run's pressure units, add
`ATV::cpu::StressConverged{std::nullopt, stol}`. The triclinic
`stress_residual()` is the maximum selected absolute pressure error.
`applied_strain()` reports the largest absolute strain entry after clipping.

For a component target, `Minimize::unfix("stress_converged")` restores the
default stress check even if a mean pressure check remains. Removing another
criterion preserves the selected components and the tolerance of a retained
stress check. The next `run()` needs no explicit `build()`.

::: ATV::cpu::StressTarget

::: ATV::cpu::StressConverged

::: ATV::cpu::minimizer::AnisotropicCellRelax

::: ATV::cpu::minimizer::TriclinicCellRelax

All four optimizers require finite coordinates, energy and virial components
and a finite, positive volume. On CPU, a cell step throws if any of these
checks fail, even with `StopOnNaN`. On CUDA, invalid geometry, forces or
virial make the step fail and `run()` throws on retrieval. If only the energy
is nonfinite, CUDA also throws unless you add `cuda::StopOnNaN{}` with
`add_criterion`. With that guard, the run stops with reason `stop_on_nan`
and `converged() == false`, even if the pressure criterion passes.

This example relaxes a periodic bond in reduced units. The first step
increases the edge from 16 to 18 and reaches the spring minimum.

```cpp
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"

int main() {
    using namespace ATV;
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(16);
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_type)[i] = 0;
        frame.span(kAtom_mass)[i] = 12;
        frame.span(kAtom_x)[i] = 1 + 2 * i;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 1;
    }
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, 2);
    frame.add_bond(1, 2, 0);
    frame.build_special_list();
    ATV::cuda::minimizer::IsotropicCellRelax cell(0);
    cell.set_cell_step(1024, 0.125);
    ATV::cuda::minimizer::Minimize opt;
    opt.set_units("lj");
    opt.set_optimizer_ref(cell);
    opt.set_evaluator(ATV::cuda::BondHarmonic{{2}, {2.25}});
    opt.add_criterion(ATV::cuda::PressureConverged{0, 1e-12});
    opt.build();
    return opt.run(frame, 100) == 1 && opt.converged() ? 0 : 1;
}
```

Mount both `ForceConverged` and `PressureConverged` for joint relaxation.
The driver requires device criteria and returns the first terminal step.
Read `cell.pressure()` and `cell.pressure_residual()` after the run in
the chosen pressure units. The [Python interface](../user-guide/python.md#variable-cell-relaxation)
has its own optimizer bindings.

::: ATV::cuda::minimizer::CellRelax

::: ATV::cuda::minimizer::IsotropicCellRelax

::: ATV::cuda::minimizer::AnisotropicCellRelax

::: ATV::cuda::minimizer::JointIsotropicRelax

::: ATV::cuda::PressureConverged

::: ATV::cuda::StressConverged

::: ATV::minimizer::kAtomFixed

::: ATV::cpu::minimizer::ProjectedGradient

::: ATV::cpu::minimizer::ProjectedGradient::targets

::: ATV::cpu::minimizer::ProjectedGradient::angle_targets

::: ATV::cpu::minimizer::ProjectedGradient::scale

::: ATV::cpu::minimizer::ProjectedGradient::max_step

::: ATV::cpu::minimizer::ProjectedGradient::tolerance

::: ATV::cpu::minimizer::ProjectedGradient::projections

::: ATV::cpu::minimizer::ProjectedGradient::trials

::: ATV::cpu::minimizer::DistanceConverged

::: ATV::cpu::minimizer::DistanceConverged::force

::: ATV::cpu::minimizer::DistanceConverged::tolerance

::: ATV::cuda::minimizer::ProjectedGradient

::: ATV::cuda::minimizer::DistanceConverged

::: ATV::cpu::minimizer::kAngleReaction

::: ATV::minimizer::kDistanceReaction

::: ATV::minimizer::kProjectedGradient

For fixed-cell minimization on one rank, select distances by Frame bond
type and keep the topology unchanged. For example, constrain type 1 to
two length units with an initial scale of 0.1 length units per force unit.

```cpp
ATV::cpu::minimizer::ProjectedGradient step({{1, 2.0}}, 0.1);
ATV::cpu::minimizer::Minimize opt;
opt.set_optimizer_ref(step);
opt.set_evaluator(ATV::cpu::BondHarmonic{{0.5, 0.0}, {0.0, 0.0}});
opt.add_criterion(ATV::cpu::minimizer::DistanceConverged{1e-10});
opt.build();
opt.run(frame, 500);
```

For bends, pass the angle type map as the final argument, for example
`ATV::cpu::minimizer::ProjectedGradient step({}, 0.1, 0.2, 1e-12, 32, 32, {{1, 1.57}});`.
Targets are interior angles in radians. The middle atom is the vertex.
Use three distinct atoms, nonzero legs and a normalized cross product
with magnitude above `1e-12`. Reversing the endpoints selects the same
bend. A fully fixed bend must already satisfy the target. Each component
with a bend supports up to 24 independent active rows, counting bonds
and bends together.

For the mobile Cartesian mask $W$ and constraint Jacobian $J$, each
Newton correction solves $JWJ^T \lambda = c$ and subtracts
$WJ^T \lambda$ from the coordinates. The residuals are half the difference
of squared lengths and the angle minus its target. Projection of physical
forces uses $JWF$ on the right instead. Disconnected components solve
independently, then one backtracking decision uses the total energy.

Each selected pair must occur once. Use unambiguous minimum images.
Components with up to 24 active bonds need independent constraint rows.
Larger components must be trees with at most one fixed atom. A bond
between two fixed atoms must already have its target length within the
specified relative tolerance. Three fixed atoms may be collinear when
all three distances satisfy that check.
Even a zero-step run projects the starting geometry and evaluates forces.
The criterion checks maximum relative length error, absolute angle error
in radians and maximum projected atomic force together. If you also register `ATV::cpu::ForceConverged`,
it checks the absolute energy change and the maximum absolute and RMS
Cartesian displacement components of mobile atoms between consecutive
accepted geometries. The initial projected geometry supplies the baseline.
Periodic wrapping does not count as motion.

For CUDA distance constraints use the bond-only constructors in `ATV::cuda::minimizer` with
`DistanceConverged` as the sole criterion. Choose a distance tolerance
attainable at the coordinate precision. The device freezes the first
terminal state. The driver stops submitting bounded batches as soon as a
completed batch reports termination. The returned
count includes only iterations through that state.

Physical forces stay in `fx`, `fy`, `fz`. Read `kDistanceReaction` and,
when angles are selected, `kAngleReaction` as three-component columns
in force units. Reactions on active rows include fixed endpoints.
`kProjectedGradient` is the negative sum of physical force and both
reactions on mobile atoms and zero on fixed atoms. `kStress` includes
both reaction virials in energy units. Reactions add no penalty energy.

Use `Minimize::set_optimizer_ref` with `InternalCoordinates` to minimize in
Frame bond lengths, angles and signed proper torsions. Use `atoms.fixed`
for Cartesian anchors. Supply noncollinear angle legs and torsion planes.

::: ATV::cpu::minimizer::InternalCoordinates

::: ATV::cpu::minimizer::InternalCoordinates::inner_iterations

::: ATV::cuda::minimizer::InternalCoordinates

::: ATV::cuda::minimizer::InternalCoordinates::inner_iterations

`ATV::cpu::minimizer::CG{alpha0}` uses Polak–Ribière⁺ and a strong Wolfe
line search. Pass `ATV::minimizer::CGFormula::FletcherReeves` as the second
constructor argument to use the ratio of successive squared gradient norms.
Both formulas restart along the force if the direction fails to descend.

With `import atomiverse as atv`, choose the direction with
`atv.minimizer.CG(formula=atv.minimizer.CGFormula.fletcher_reeves)`.
The default is `CGFormula.polak_ribiere_plus`. Both `CG` and `LBFGS` take
the keyword `line_search` with an `atv.minimizer.LineSearchMode` value
(`fixed`, `armijo` or the default `strong_wolfe`). The attributes are
read-only. See the [harmonic dimer example](../user-guide/python.md#cpu-geometry-minimization)
for the units, search constants and launcher restrictions.

::: ATV::minimizer::CGFormula

::: ATV::cpu::minimizer::CG

`ATV::cuda::minimizer::CG` takes the same arguments, defaults and
`set_line_search(...)` policy as the CPU class.

## Periodic torsion biases

For a signed `atv.bias.DihedralCV`, pass the keyword `periodic=True` to
`atv.bias.HarmonicBias(cv, k, center, periodic=True)` or
`atv.bias.Metadynamics1D(cv, height, sigma, temperature, periodic=True)`.
The C++ constructors take the same option as the last argument, after
`center` or `pace`. The read-only `periodic` property reports the choice.

Both biases subtract directly by default. Periodic mode uses the shortest
signed difference in (−π, π] radians, with +π at a tie. Periodic windows
reduce the finite center modulo 2π. For example, at a torsion of π/4,
centers of −3π/4 and 5π/4 both give a displacement of +π and the same force.
Specify the center and Gaussian width in radians, the
spring constant in run energy per radian squared and the height in run
energy. The signed measurement returned by `last_cv()` is unchanged.

In single-rank MD, setup and trial calls read the old hills. Each
deposit uses their periodic energy for tempering. Continue with the same
driver and Frame to retain history. See the
[example crossing trans](../tutorial/sampling.md#restrain-a-coordinate-with-a-harmonic-window).

## Adaptive biasing force

Attach `atv.bias.ABF(cv, lower, upper, bins, temperature, full_samples)` once
with `md.set_evaluator(bias)`. In C++ borrow it with
`md.on(ATV::md::Phase::post_force).add_ref(bias, 50)` so it sees complete forces.
See the [tagged pair example](../tutorial/sampling.md#estimate-the-radial-mean-force)
for the sign convention, units and sampling window.

## Harmonic restraints

Use `atv.bias.HarmonicBias(cv, k, center)` for a point or
`atv.bias.HarmonicBias(cv, k, *, lower=None, upper=None)` for a flat
bottom. Supply at least one finite bound. Two bounds must satisfy
`lower < upper`. The center must also be finite. Use a finite positive
`k` in run energy per squared CV unit. Distance uses run length, angle
and signed dihedral use radians, and fitted RMSD uses Å. The read-only
properties `k`, `lower` and `upper` describe the restraint. Both bounds
equal the center for a point, reduced modulo 2π in periodic mode.
Read `center` only for a point. For an interval or wall, it raises
`ValueError` in Python and `std::domain_error` in C++.
Coordination requires a point. Only a dihedral point accepts `periodic=True`. Interval and single-wall bounds
always compare directly with the signed torsion. In C++, pass `std::nullopt`
for an absent bound and a `bool` for the periodic flag. A numeric fourth
argument specifies an upper bound.

Attach a window with `set_evaluator`. For a nonempty sequence of distance,
angle or dihedral windows, `atv.bias.HarmonicWindows(windows)` retains
and evaluates all entries in order. Each entry contributes once, including
repeated entries. The read-only `group.windows` tuple and the C++ const
accessor `group.windows()` expose the original objects in that order.
The group calls built-in kernels directly, so it rejects C++ subclasses
of `HarmonicBias` and of the supported CVs. Register custom windows separately.
Use the [sampling example](../tutorial/sampling.md#restrain-a-coordinate-with-a-harmonic-window)
to read individual energies and the combined Frame result.

## Fixed-width OPES

Attach `atv.bias.OPES1D(cv, sigma, temperature, barrier, bias_factor=10, pace=10)`
to top-level single-rank Verlet MD. Use positive width in CV units, positive run
temperature, positive barrier in run energy units and a bias factor above one.
Each constructor argument is a read-only Python property with the same name.
Python returns an independent copy from `bias.cv`. C++ exposes a const reference
through `bias.cv()` that remains valid while the bias owns the coordinate.
The first kernel appears on production call `pace + 1`. Subsequent deposits occur
every `pace` calls. Read `last_bias_energy()` and `last_bias_gradient()` after
a run for the updated energy and slope in energy per CV unit.
See the [distance example](../tutorial/sampling.md#estimate-a-density-with-fixed-width-opes)
for normalization, the deposition clock and continuation.
Use `md.set_evaluator(bias)` in Python or `md.set_evaluator_ref(bias)` in C++.

## Coordination windows

`atv.bias.CoordinationCV(switch_distance, cutoff)` defines a dimensionless
contact count for `atv.bias.HarmonicBias(cv, k, center)`. The read-only
distances use run length units with \(0\le a<b\). A distinct pair contributes
one through \(a\), zero from \(b\) and \(1-10t^3+15t^4-6t^5\) between them,
where \(t=(r-a)/(b-a)\) uses the nearest image distance.

Supply nonnegative integer (`numpy.uint64` through $2^{31}-1$) `atoms.group_mask` values. Bits of value 1 and
2 select two nonempty groups, 3 selects both and 0 neither. Higher bits are
ignored. Overlap counts an unordered pair once. Use one rank with a registered
neighbor list whose cutoff reaches \(b\) independently of its skin.
Give a finite dimensionless center and finite positive `k` in run energy units.
Inspect the read-only properties `window.cv.switch_distance`, `window.cv.cutoff`,
`window.k` and `window.center` even if you constructed the window with a temporary switch.
Read the count with `last_cv()` and the window energy with `last_bias_energy()`.

In C++, supply one integer per atom in `kAtomGroupMask` with the `kColMigrate`
flag so the mask follows atoms during sorting. Pass the switch by value to
the window. The const getters are `cv()`, `k()` and `center()`.

```cpp
ATV::cpu::bias::CoordinationCV contacts{2.5, 7.5};
ATV::cpu::bias::HarmonicBias window{contacts, 2.5, 1.25};
const auto* cv = std::get<const ATV::cpu::bias::CoordinationCV*>(window.cv());
ATV::cpu::Evaluate driver;
driver.set_units("real");
driver.set_neighbor(ATV::cpu::NeighborList<>{cv->cutoff(), 0.6});
driver.set_evaluator_ref(window);
```

See the [complete Python example](../tutorial/sampling.md#restrain-a-smooth-contact-count)
for Frame construction, evaluation and integration with Velocity Verlet.

## Joint metadynamics

Register `atv.bias.Metadynamics(cvs, height, sigma, temperature, bias_factor=10, pace=10)`
with `md.set_evaluator(bias)` in top-level, single-rank Verlet MD without rRESPA.
In C++ use `md.set_evaluator_ref(bias)`. The bias copies a nonempty Python
sequence of `DistanceCV`, `AngleCV`, `DihedralCV` or `RmsdCV` objects.
Give one positive finite width per coordinate in order, in run lengths for distances,
radians for angles and torsions, and Å for aligned RMSD. Use whole coordinates
and an Å run style for RMSD. Torsion differences are unwrapped.
Use finite positive height and temperature in run units, a finite bias factor
of at least one (one for constant heights), and positive integer pace.

Python exposes read-only constructor parameters, `ndim` and `device`.
Read `n_hills()`, `last_cv()` and `last_bias_energy()` after a run.
The energy includes any new hill. Python returns independent snapshots from
`centers()` (one CV vector per hill) and `heights()` (run energies), both in
deposition order. C++ stores centers consecutively with stride `ndim()`.
Deposits start at production call `pace + 1` and repeat every `pace` calls.
Use `md.run(frame, 0)` on the same Frame to probe without depositing.
A new Frame resets history. See the [joint hill example](../tutorial/sampling.md#deposit-joint-hills-on-a-distance-and-an-angle).

## Aligned RMSD biases

Pass a tagged reference Frame to `RmsdCV` and give the CV to `HarmonicBias`.
The reference tags select the atoms to fit. Supply whole molecules in Cartesian
coordinates. In metal units the center is in Å and the spring constant is in eV/Å².

In Python, `atv.bias.RmsdCV(reference)` copies the unique `atoms.tag` values and
centered coordinates of a nonempty `molpy.Frame`. Declare `units_style` on
the reference. The import converts coordinates to Å, so use a driver with
Å as its length unit. You can edit or discard the reference afterwards.
Each `atv.bias.HarmonicBias(cv, k, center)` owns its own copy of the CV. Attach
the window with `driver.set_evaluator(window)`. On one rank, each selected
tag must occur once in the current Frame. Extra atoms receive no bias force.

In C++, both harmonic evaluators take ownership of a `std::unique_ptr<ATV::cpu::bias::RmsdCV>`.
Use `ATV::cuda::bias::HarmonicBias` with the CUDA driver. Read `last_cv()` and
`last_bias_energy()` after `Evaluate::run` returns.

For [RMSD metadynamics](../tutorial/sampling.md#deposit-hills-on-aligned-rmsd),
register `atv.bias.Metadynamics1D(cv, height=0.1, sigma=0.25, temperature=300, bias_factor=10, pace=2)`
once with `md.set_evaluator` on a top-level single-rank MD driver in metal units.
Here the initial height is 0.1 eV and the width is 0.25 Å. The bias copies
the CV. Use whole tagged coordinates in a physical run style with Å lengths.
Read `n_hills()`, `last_cv()` and `last_bias_energy()` after `md.run`.
With the same Frame, zero steps evaluate the current bias, forces and virial
without depositing. A different Frame resets the history.

::: ATV::cpu::bias::RmsdCV

::: ATV::cuda::bias::HarmonicBias

## Adaptive Verlet clock

Call `sim.set_adaptive_timestep(xmax, every, tmin, tmax, emax)` before
the first run. Read the active limits through `sim.adaptive_timestep()`.
The borrowed selector exposes `xmax()`, `frequency()` (the cadence), `tmin()`,
`tmax()`, `emax()` and `group_mask()`. Omitted options remain empty.
Calling `sim.unfix("adaptive_timestep")` between chunks invalidates the
pointer and returns the driver to fixed steps at the last selected interval.
Elapsed time is preserved. With no selector, the getter returns `nullptr`.

For each integrated atom with speed \(v\), force magnitude
\(F\) and mass \(m\), the trial interval is

\[
 h=\min\left(10^{20},\frac{X}{v},\sqrt{\frac{2Xm}{CF}},
 \frac{E}{Fv\sqrt{CK}}\right).
\]

Here \(X\) is the displacement limit and \(E\) is the optional work limit.
\(C\) converts force per mass to acceleration and \(K\) converts mass
times squared velocity to energy. Omit terms with zero denominators and
the work term when disabled. Reduce \(h\) once to the smaller of itself
and \(X/|\mathbf v+hC\mathbf F/(2m)|\) for a nonzero drift.
The minimum across selected atoms, clamped first from below and then
from above, becomes the next interval. Selection takes one linear scan
of owned rows and one minimum reduction across ranks. Both kicks and the
drift use that same interval. See the
[Python example](../user-guide/python.md#adaptive-verlet-timesteps).

## Multiple timesteps

Install `FixLangevin` with `set_thermostat`. On CPU and CUDA, the integrator's
published timestep sets the random force amplitude. Langevin uses the full
`VelocityVerlet` step or the outer rRESPA step. The constructor's `dt` applies
only if no component publishes a timestep.

Setup evaluates the ramp at the current step. Production uses the end
of each Verlet or outer rRESPA step. For a span of 0 to 8, step 1 uses
one eighth of the temperature change and step 8 reaches the stop target.
Later steps hold that target. See the [Verlet continuation example](../user-guide/python.md#langevin-temperature-ramps-with-verlet).

With rRESPA, Langevin requires `post_force` on the outermost level.
Use `set_run_span` to continue a temperature ramp across runs on the same
Frame. The first run rejects standalone `NoseHoover`.
See the [argon example](../user-guide/python.md#langevin-temperature-ramps-with-rrespa).

For single-rank rRESPA, assign `RespaTerm::efield` and
`RespaTerm::addforce` independently with `Respa::set_level` before
`MD::set_respa`. Both default to the outermost level, even when pair
and reciprocal forces run faster. Only the interaction terms from
`bond` through `kspace` must be in nondecreasing level order.

The symmetric splitting of [Tuckerman, Berne and Martyna (1992)](https://doi.org/10.1063/1.463137)
uses the bias in the first half-kick and refreshes it once per pass
of its level. For loop factors `{2, 3}`, levels 1, 2 and 3 update six,
three and one times per outer step. Each contributes its final force
and unwrapped energy once at the endpoint. `FixAddForce` adds its virial
there if it was constructed with `virial`. The level applies to both `force` and `post_force` registration.
See the [charged dimer example](../user-guide/python.md#choose-a-force-level-for-a-constant-bias).

::: ATV::md::Respa

::: ATV::md::RespaTerm

::: ATV::md::RespaEvent

::: ATV::md::respa_op_levels

::: ATV::cpu::md::MD::set_respa

::: ATV::cpu::md::MD::respa

::: ATV::cuda::md::MD::set_respa

::: ATV::cuda::md::MD::respa

## Nosé–Hoover integration

::: ATV::cpu::md::NoseHooverNH

::: ATV::cuda::md::NoseHooverNH

## Cosine angles with damped Buckingham endpoints

::: ATV::cpu::AngleCosineBuck6D

## Periodic cosine angles

::: ATV::cpu::AngleCosinePeriodic

## Displaced cosine angles

::: ATV::cpu::AngleCosineShift

::: ATV::cpu::AngleCosineShiftExp

## Squared cosine angles

::: ATV::cpu::AngleCosineSquared

::: ATV::cpu::AngleCosineSquaredRestricted

## Cosine-squared impropers

::: ATV::cpu::ImproperCosineSquared

## Distance impropers

::: ATV::cpu::ImproperDistance

## Harmonic impropers

::: ATV::cpu::ImproperHarmonic

::: ATV::cpu::ImproperInversionHarmonic

::: ATV::cuda::ImproperHarmonic

## Class2 coefficients

::: ATV::BondClass2Coeff

::: ATV::AngleClass2Coeff

::: ATV::DihedralClass2Coeff

::: ATV::ImproperClass2Coeff

::: ATV::LJClass2TypeTable

## Class2 potentials

::: ATV::cpu::BondClass2

::: ATV::cpu::AngleClass2

::: ATV::cpu::DihedralCharmm

::: ATV::cuda::DihedralCharmm

::: ATV::cpu::DihedralClass2

::: ATV::cpu::ImproperClass2

::: ATV::cpu::PairLJClass2CoulLong

::: ATV::cpu::PairLJClass2Soft

::: ATV::cpu::PairLJClass2Soft::epsilon

::: ATV::cpu::PairLJClass2Soft::sigma

::: ATV::cpu::PairLJClass2Soft::lambda

::: ATV::cpu::PairLJClass2Soft::coeffs

::: ATV::cpu::PairLJClass2Soft::default_cutoff

::: ATV::cpu::PairLJClass2Soft::alpha

::: ATV::cpu::PairLJClass2Soft::n

::: ATV::cpu::PairLJClass2Soft::shift

::: ATV::cpu::PairLJClass2Soft::special

::: ATV::cuda::BondClass2

::: ATV::cuda::AngleClass2

::: ATV::cuda::DihedralClass2

::: ATV::cuda::ImproperClass2

::: ATV::cuda::PairLJClass2CoulLong

## Stillinger–Weber

::: ATV::cpu::SWPotential

::: ATV::cpu::StillingerWeber

::: ATV::cuda::StillingerWeber

## Single-type radial pairs

::: ATV::cuda::PairWCA

::: ATV::cuda::PairDpd

::: ATV::cuda::PairDpd::packed_tiles

::: ATV::cuda::PairYukawa

::: ATV::cuda::PairBuck

::: ATV::cuda::PairMorse

::: ATV::cuda::PairLJSoft

::: ATV::cuda::PairCoulCut

::: ATV::cuda::PairLJCutTip4pCut

::: ATV::cuda::CoulLong

::: ATV::cuda::PairCoulSoft

## Crystal phonons

::: ATV::cpu::vib::Phonon

::: ATV::cpu::vib::PhononResult

::: ATV::cpu::vib::PhononDispersion

::: ATV::cpu::vib::PhononDispersionResult

## Nudged elastic bands

`atv.path.NEB(final_frame, n_images, spring_k, climbing=True,
climb_after=5, ftol=0.05, max_step=0.05, memory=8)` interpolates a
straight Cartesian band with at least three images including both endpoints.
For a curved starting path, pass `interior_images` in place of `n_images`.
This nonempty sequence of Frames runs from the first interior image to
the last. The total count is `len(interior_images) + 2`. Construction
snapshots the final Frame and any supplied interiors.

Each `set_evaluator(evaluator)` adds a term to every image. Supply at least
one term before `run(initial_frame, max_iter)`.
All Frames need the same nonempty set of unique atom tags, declared units
(including any reduced reference), cell and periodicity. Atom types and
species must agree by tag wherever supplied, including column presence.
Bonds are optional unless a bond term is registered. Absent and empty
bond tables are equivalent. Match bond tag pairs, types and multiplicities.
Angles, dihedrals and impropers are unsupported.
Rows and bond orientations may differ. The initial Frame provides the
common state and output tag order.

Choose periodic images before calling the method. The band retains the
supplied Cartesian coordinates without wrapping or redistributing images.
Coordinates must be finite. Coincident adjacent configurations raise
`ValueError` with their zero-based image indices.
At an energy extremum, the tangent uses the ratio of the two energy
differences. Short image spacing alone does not invalidate the direction.
An undefined tangent raises `ValueError`, for example when three consecutive
images have equal energies or the weighted displacements cancel.

To anchor a substrate, put the same scalar int32 `atoms.fixed` on all
Frames, matched by tag (0 mobile, 1 locked). Locked Cartesian positions
must be finite and bit-identical. With a neighbor list, locked positions
must also be unchanged by wrapping into the cell.
Use one rank, a fixed cell and at least
one mobile atom. Per-axis locks are unsupported. Only mobile rows enter
the tangent, spring distances, L-BFGS history and force criterion.
Energies include every atom. Locked rows have zero projected force.

- Pass a parameter object such as `atv.potentials.pair.LJCut` once for
  the whole band. Per-image lists of parameter objects are unsupported.
  A single `atv.potentials.bond.Harmonic` or `atv.potentials.bond.Class2`
  (with `ATV_BUILD_CLASS2`) supplies coefficients to all images.
- For pair terms, call
  `set_neighbor(atv.neighbor.NeighborList(cutoff, skin))` once. Each
  image maintains its own list covering all pair cutoffs. The skin adds
  a rebuild margin. Fixed sites must be invariant under wrapping.
- Pass one callable to share it across images, or a list or tuple of
  distinct callables of one type in image order, including both endpoints.
  Mutable native methods that retain geometry require the per-image form.
- Each callback receives a fresh copy of the initial Frame with the working
  positions used for force evaluation. Write finite `meta["energy"]` and `atoms`
  columns `fx`, `fy`, `fz` in Frame units, optionally a six-component
  extensive virial `meta["stress"]` in xx, yy, zz, xy, xz, yz order.
  Preserve positions, atom identities, row order and
  units. Write forces on every site, including anchors and endpoints.

By default, when a neighbor list rebuilds, callbacks see positions wrapped into
the periodic cell. A callable can therefore see coordinates that differ
from the continuous positions in `band.images` by a lattice vector.
Any `ix`, `iy`, `iz` flags in the callback Frame retain their initial
values and cannot track this wrapping.

Use `band.set_evaluator(function, continuous=True)` for a shared Python
callable that needs the continuous coordinates in `band.images`. This
callable runs after the per-image terms. The band sums energies, forces
and virials before projection. Callback return values are ignored.

See [callable and pair examples](../user-guide/methods.md#using-a-callable-or-a-pair-potential).
The energy is the sum of physical terms without spring work. A callable
adds only to the total. Native terms retain their energy breakdown in
`energy_pair`, `energy_bond` and the other energy components.
A failed run leaves the previous successful snapshots available.

The spring constant has units of energy per squared length. Band L-BFGS
retains `memory` curvature pairs and limits each Cartesian displacement to
`max_step` in length units. After `climb_after` ordinary iterations the
highest interior image climbs. Its zero-based `climbing_image` index is
−1 while inactive. Convergence requires every interior atomic projected
force norm below `ftol` (energy per length) and an active climber when
requested. The return value is `iterations`. Read `converged` and `images`
for the outcome. The independent output Frames hold physical energies and
projected forces at the last evaluated coordinates, before the optimizer
move. The endpoints stay fixed and have zero projected forces. A new run
restarts from the snapshots and leaves the caller's Frames unchanged.
See the [quartic bond example](../user-guide/methods.md#finding-a-barrier-with-climbing-image-neb).

::: ATV::cpu::PathDriver

::: ATV::cpu::path::NebCoupling

::: ATV::cpu::path::BandLBFGS

## Dimer saddle search

`atv.path.Dimer(delta=0.01, dR=0.05, max_rotations=8, rot_tol=0.001, f_tol=0.05, seed=1)`
searches locally from one midpoint. The Frame sets the units. The half-separation
`delta` and translation cap `dR` are lengths. The two tolerances are forces.
Read these parameters as properties and change the stopping thresholds together
with `set_convergence(f_tol, rot_tol=0.001)`.

Each `set_evaluator(term)` adds a force term. Supply a pair evaluator's
neighbor list with `set_neighbor`. A callable receives a fresh Frame copy and
must fill finite `meta["energy"]` and `atoms` columns `fx`, `fy`, `fz`.
Keep atom identities, order, positions and units unchanged. See the
[ridge example](../tutorial/ch12-geometry-optimization.md#finding-a-saddle-with-a-dimer)
and the
[fixed-axis example](../tutorial/ch12-geometry-optimization.md#fixing-cartesian-coordinates-in-a-dimer-search).

Use one rank, a fixed cell and stable atom identities. Set binary scalar
int32 flags in `atoms.fixed` for whole atoms or in a `fixed_axes` block
with int32 columns `tag`, `fixed_x`, `fixed_y`, `fixed_z`. Each row must
identify a different atom by its unique `atoms.tag`. Either mask can lock
a coordinate. Leave at least one free. The selection is read once per
`run`. All trial probes and translations preserve locked coordinates.
A periodic neighbor rebuild can wrap the evaluator's private copy.
Use forces invariant under that wrapping.

`run(frame, max_iter)` requires atoms and a positive iteration budget.
Each run initializes the mode from `seed` and retains it between steps.
At each midpoint the search attempts at most `max_rotations` rotations.
Before translating, it tests for negative curvature, a perpendicular free
endpoint force difference of norm below `rot_tol` and a reflected free
midpoint force of norm below `f_tol`. A negative mode alone cannot establish
the number of negative eigenvalues of the Hessian.

The return value counts iterations, including a final successful check.
On return the input Frame holds the last evaluated midpoint, energy and
physical forces, including reactions on locked coordinates. `max_force`
is the Euclidean norm over all free force components, or all 3N components
when unconstrained. Reflection preserves this norm.
On success `converged` is true and `stop_reason` is `"dimer_saddle"`.
On exhaustion they are false and `""`, even if the last translation reached
a stationary point. A callback exception propagates without writing a partial
result. Constructor settings and results are read-only. Result properties
require a completed run and the search cannot be reentered from a callback.

## Intrinsic reaction coordinate

`atomiverse.path.Irc(step=0.01, max_steps=500, f_tol=0.001, kick=0.05)`
follows the steepest descent of all atoms in mass-weighted coordinates from a
saddle to both sides ([example](../user-guide/methods.md#following-an-intrinsic-reaction-coordinate)).
`step` and `kick` are lengths in mass-weighted coordinates, length·mass^½ of
the Frame units. `f_tol` is the largest atomic force at which a branch ends.
All are finite and positive. `max_steps` limits each branch.

Mount the forces with `set_evaluator` and the neighbor list of a pair
evaluator with `set_neighbor`. Each call to `set_evaluator` adds a term. A
Python function is an evaluator too, as described for
[strings](#fixed-image-strings).

Call `run(saddle, mode)` with 3N mass-weighted numbers, xyz of each atom in
turn, or `run(saddle, hessian)` with a `HessianResult` that has exactly one
imaginary mode. The Frame supplies positive finite masses and is left
unchanged. Atoms with a nonzero `fixed` column do not move. `run` raises
`ValueError` if the energy rises along the mode. A failed run
preserves the previous result.

Read `saddle_energy`, and for each branch `forward_energies`,
`forward_coordinates` (path length from the saddle), `forward_final_energy`,
`forward_final_max_force`, `forward_updates` and `forward_converged`. Replace
`forward_` with `backward_` for the opposite direction. Each history starts at
the kick and contains one more sample than the update count.
`forward_image(i)` and `backward_image(i)` return independent Frames with
positions, forces and energy for zero-based indices.

::: ATV::cpu::path::Irc

## Fixed-image strings

`atomiverse.path.StringMethod(n_images=12, step=0.01, max_iter=200, f_tol=0.05)`
accepts a signed 64-bit update budget and returns the completed update count from `run`. It
requires at least three images including the two endpoints, positive finite
`step` (length/force), a positive iteration budget and finite nonnegative
`f_tol` (force). Zero tolerance disables early stopping.

Mount the forces with `set_evaluator` and the neighbor list of a pair
evaluator with `set_neighbor`. Each call to `set_evaluator` adds a term.

`set_evaluator(fn)` retains a serial Python function. At each evaluation, write
finite `frame.meta["energy"]` and float64 columns `fx`, `fy`, `fz` in
`frame["atoms"]` on the supplied snapshot. Use the same energy and length
units throughout. The return value and other edits are ignored. Exceptions
propagate to the caller. `CudaStringMethod` takes `BondHarmonic` and device
evaluators that support graph capture instead.

`run(start_frame, end_frame)` returns the completed update count.
Supply nonempty Frames of the same system with matching units, row order
and tags. The cell matrices must agree. Each of `type_id` and `atomic_number`
must match row by row or be absent from both Frames. A Python function gets a
fresh copy of the start Frame with the current coordinates and with energy
and forces reset to NaN. The start Frame also supplies the template for
exported images.
Read `converged` for the force criterion. The fixed count `n_images` is
available even inside an evaluator callback.
After a successful run, `image(i)` copies a final Frame with physical forces,
`energy(i)` reads its energy and `max_energy()` returns the largest energy
including both endpoints. Indices start at zero.

For an interior index `1 <= i < n_images - 1`, `projected_force(i)` returns a
fresh flat list in atom-major xyz order. It records the force perpendicular
to the neighbor chord **before the last update**, in evaluator force units.
An optional int32 `atoms.fixed` must match row by row (0 mobile, 1 locked)
with bit-identical locked positions. Supply at least one mobile atom.
Use a fixed cell and one rank. With a neighbor list the anchors must
already be invariant under wrapping. The chord, step bound and arc length
use only mobile rows. A zero chord retains the full mobile force.
The stop test uses the Euclidean norm over all mobile components in
each interior image before limiting and redistribution. Locked entries
of `projected_force` are zero. Physical forces in `image` retain reactions.
See the [fixed substrate example](../user-guide/methods.md#locking-a-substrate) and the
[string example](../user-guide/methods.md#following-a-fixed-image-string).

::: ATV::cpu::path::StringMethod

## Growing string

`atv.path.GrowingString(spacing, step=0.01, max_iter=200, f_tol=0.05)`
uses the same endpoint, evaluator, neighbor and fixed-row conventions as
`StringMethod`. Supply a finite positive `spacing` in run length units.
Read the four constructor arguments through the read-only properties
`spacing`, `step`, `max_iter` and `f_tol`.
The [growing string example](../user-guide/methods.md#growing-a-string-from-both-ends)
shows how to choose the growth distance and read a barrier.

`run(start_frame, end_frame)` returns the number of paired growth and
joined sweeps. Read `joined` before treating the images as a continuous
path and `converged` for the final force test. `n_images` counts both
endpoints and all inserted images, even on a partial path. It is zero
before a run or after a failed run. Reading it during a run raises
`RuntimeError`. Use zero-based `image(i)`, `energy(i)`
and `max_energy()` for physical results. After joining, `projected_force(i)`
returns the **final** normal force in atom-major xyz order for each
interior index. Fixed rows have zero projection and retain their physical
reactions in `image(i)`.

::: ATV::cpu::path::GrowingString
