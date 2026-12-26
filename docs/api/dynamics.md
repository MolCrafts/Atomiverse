# Molecular dynamics and minimization

The MD and minimization drivers and the components the tutorials mount on them.

Rendered from the header comments by the C++ handler of
`molcrafts-zensical-theme`; the [API map](index.md) says which entry point to start from.

::: ATV::cpu::md::MD

::: ATV::cpu::md::VelocityVerlet

::: ATV::cpu::md::QEq

::: ATV::cuda::md::QEq

::: ATV::cpu::md::VirtualSites

::: ATV::cpu::md::VirtualSites::Place

::: ATV::cpu::md::VirtualSites::Redistribute

::: ATV::cuda::md::VirtualSites

::: ATV::cuda::md::VirtualSites::Place

::: ATV::cuda::md::VirtualSites::Redistribute

::: ATV::cpu::md::FixFreeze

::: ATV::cuda::md::FixFreeze

::: ATV::cpu::md::FixMove

::: ATV::cuda::md::FixMove

::: ATV::cpu::md::FixAddForce

::: ATV::cuda::md::FixAddForce

::: ATV::cpu::md::FixEfield

::: ATV::cuda::md::FixEfield

::: ATV::cpu::md::FixOscillatingEfield

::: ATV::cuda::md::FixOscillatingEfield

::: ATV::cpu::md::NeighborList

::: ATV::cpu::PairLJCut

::: ATV::cpu::PairLJPME

::: ATV::cuda::PairLJPME

::: ATV::longrange::LJMix

::: ATV::longrange::LJPart

For dispersion PPPM, attach one `PairLJPME` to `Evaluate` or `MD` and
supply a neighbor list covering the cutoff. For example, with types 0 and 1
and lengths in the run's units, use

```cpp
driver.set_neighbor(ATV::cpu::md::NeighborList<>{5., .3});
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
energy, forces and virial. Keep the mesh, topology and atom set fixed and
all three periodic orthorhombic lengths above twice the cutoff.

::: ATV::cuda::PairLJCut

::: ATV::cuda::PairLJCutCoulLong

::: ATV::cpu::GbObc2

::: ATV::cuda::GbObc2

::: ATV::cpu::PairGaussianCoul
::: ATV::cuda::PairGaussianCoul

::: ATV::cpu::PairDpd

::: ATV::cpu::Ewald2D

::: ATV::cuda::Ewald2D

::: ATV::cpu::md::FixWallLJ

::: ATV::cpu::md::FixWallLJ93

::: ATV::cpu::md::FixWallLJ126

::: ATV::cpu::md::FixWallLJ1043

::: ATV::cuda::md::FixWallLJ1043

::: ATV::cuda::md::FixWallLJ

::: ATV::cuda::md::FixWallLJ93

::: ATV::cuda::md::FixWallLJ126

::: ATV::cpu::minimizer::Minimize

::: ATV::minimizer::kAtomFixed

::: ATV::cpu::minimizer::ProjectedGradient

::: ATV::cpu::minimizer::DistanceConverged

::: ATV::cuda::minimizer::ProjectedGradient

::: ATV::cuda::minimizer::DistanceConverged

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

Each selected pair must occur once. Use unambiguous minimum images.
Components with up to 24 active bonds need independent constraint rows.
Larger components must be trees with at most one fixed atom. A bond
between two fixed atoms must already have its target length.
Even a zero-step run projects the starting geometry and evaluates forces.
The criterion checks maximum relative length error and maximum projected
atomic force together.

For CUDA use the same constructors in `ATV::cuda::minimizer` with
`DistanceConverged` as the sole criterion. Choose a distance tolerance
attainable at the coordinate precision. The device freezes the first
terminal state. The driver stops submitting bounded batches as soon as a
completed batch reports termination. The returned
count includes only iterations through that state.

Physical forces stay in `fx`, `fy`, `fz`. Read `kDistanceReaction` and
`kProjectedGradient` as three-component columns in force units. The
gradient is zero on fixed rows. The reaction includes only distance
constraints. `kStress` includes their virial in energy units.

::: ATV::cpu::minimizer::LBFGS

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

::: ATV::minimizer::CGFormula

::: ATV::cpu::minimizer::CG

::: ATV::cpu::minimizer::SteepestDescent

`ATV::cuda::minimizer::CG{alpha0, ATV::minimizer::CGFormula::FletcherReeves}`
uses a fixed step and restarts along the force on a non-descent direction.
Omitting the formula selects Polak–Ribière⁺. For matching CPU steps, select
`ATV::cpu::minimizer::LineSearchMode::Fixed` with `cg.line_search(...)`.

::: ATV::cuda::minimizer::Minimize

::: ATV::cuda::minimizer::LBFGS

::: ATV::cuda::minimizer::CG

::: ATV::cuda::minimizer::FIRE

## Harmonic RMSD restraint

Pass a tagged reference Frame to `RmsdCV` and give the CV to `HarmonicBias`.
The reference tags select the atoms to fit. Supply whole molecules in Cartesian
coordinates. In metal units the center is in Å and the spring constant is in eV/Å².

Both evaluators take ownership of a `std::unique_ptr<ATV::cpu::bias::RmsdCV>`.
Use `ATV::cuda::bias::HarmonicBias` with the CUDA driver. Read `last_cv()` and
`last_bias_energy()` after `Evaluate::run` returns.

::: ATV::cpu::bias::RmsdCV

::: ATV::cuda::bias::HarmonicBias

## Multiple timesteps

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

## Harmonic impropers

::: ATV::cpu::ImproperHarmonic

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
