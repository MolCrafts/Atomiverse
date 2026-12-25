# Molecular dynamics and minimization

The CPU MD and minimization drivers and the components the tutorials mount on them.

Rendered from the header comments by the C++ handler of
`molcrafts-zensical-theme`; the [API map](index.md) says which entry point to start from.

::: ATV::cpu::md::MD

::: ATV::cpu::md::VelocityVerlet

::: ATV::cpu::md::FixAddForce

::: ATV::cuda::md::FixAddForce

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

::: ATV::cpu::md::FixWallLJ1043

::: ATV::cuda::md::FixWallLJ1043

::: ATV::cpu::minimizer::Minimize

::: ATV::cpu::minimizer::LBFGS

::: ATV::cpu::minimizer::CG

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

::: ATV::cpu::DihedralClass2

::: ATV::cpu::ImproperClass2

::: ATV::cpu::PairLJClass2CoulLong

::: ATV::cuda::BondClass2

::: ATV::cuda::AngleClass2

::: ATV::cuda::DihedralClass2

::: ATV::cuda::ImproperClass2

::: ATV::cuda::PairLJClass2CoulLong

## Single-type radial pairs

::: ATV::cuda::PairWCA

::: ATV::cuda::PairYukawa

::: ATV::cuda::PairBuck

::: ATV::cuda::PairMorse

::: ATV::cuda::PairLJSoft

::: ATV::cuda::PairCoulSoft
