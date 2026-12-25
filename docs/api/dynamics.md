# Molecular dynamics and minimization

The CPU MD and minimization drivers and the components the tutorials mount on them.

Rendered from the header comments by the C++ handler of
`molcrafts-zensical-theme`; the [API map](index.md) says which entry point to start from.

::: ATV::cpu::md::MD

::: ATV::cpu::md::VelocityVerlet

::: ATV::cpu::md::FixDfield

::: ATV::cuda::md::FixDfield

::: ATV::cpu::md::ClassicalPolarization

::: ATV::cuda::md::ClassicalPolarization

::: ATV::cpu::md::FixAddForce

::: ATV::cuda::md::FixAddForce

::: ATV::cpu::md::NeighborList

::: ATV::cpu::PairLJCut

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
