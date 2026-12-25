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

::: ATV::cpu::md::FixWallLJ1043

::: ATV::cuda::md::FixWallLJ1043

::: ATV::cpu::minimizer::Minimize

::: ATV::cpu::minimizer::LBFGS

`ATV::cpu::minimizer::CG{alpha0}` uses Polak–Ribière⁺ and a strong Wolfe
line search. Pass `ATV::minimizer::CGFormula::FletcherReeves` as the second
constructor argument to use the ratio of successive squared gradient norms.
Both formulas restart along the force if the direction fails to descend.

::: ATV::minimizer::CGFormula

::: ATV::cpu::minimizer::CG

`ATV::cuda::minimizer::CG{alpha0, ATV::minimizer::CGFormula::FletcherReeves}`
uses a fixed step and restarts along the force on a non-descent direction.
Omitting the formula selects Polak–Ribière⁺. For matching CPU steps, select
`ATV::cpu::minimizer::LineSearchMode::Fixed` with `cg.line_search(...)`.

::: ATV::cuda::minimizer::CG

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
