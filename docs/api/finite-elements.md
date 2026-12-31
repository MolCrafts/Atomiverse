# Finite elements

Static problems and elastic vibration modes share the same mesh, elements and weak forms.

Rendered from the header comments by the C++ handler of
`molcrafts-zensical-theme`; the [API map](index.md) says which entry point to start from.

::: ATV::cpu::fem::StaticProblem

::: ATV::cpu::fem::StaticProblem::set_element

::: ATV::cpu::fem::StaticProblem::set_weak_form

::: ATV::cpu::fem::StaticProblem::set_linear_solver

::: ATV::cpu::fem::StaticProblem::set_contact

::: ATV::cpu::fem::StaticProblem::contact

::: ATV::cpu::fem::RigidPlane

::: ATV::cpu::fem::RigidPlane::normal

::: ATV::cpu::fem::RigidPlane::offset

::: ATV::cpu::fem::kContactCandidate

::: ATV::cpu::fem::kContactResults

::: ATV::cpu::fem::StaticProblem::unknowns

::: ATV::cpu::fem::StaticProblem::run

::: ATV::cpu::fem::J2Plasticity

::: ATV::cpu::fem::J2Plasticity::youngs_modulus

::: ATV::cpu::fem::J2Plasticity::poisson_ratio

::: ATV::cpu::fem::J2Plasticity::yield_stress

::: ATV::cpu::fem::J2Plasticity::hardening_modulus

::: ATV::cpu::fem::J2Plasticity::tol

::: ATV::cpu::fem::J2Plasticity::max_iter

::: ATV::cpu::fem::J2Plasticity::set_element

::: ATV::cpu::fem::J2Plasticity::set_linear_solver

::: ATV::cpu::fem::J2Plasticity::run

::: ATV::cpu::fem::ElasticModes

::: ATV::cpu::fem::ElasticModes::density

::: ATV::cpu::fem::ElasticModes::set_element

::: ATV::cpu::fem::ElasticModes::set_weak_form

::: ATV::cpu::fem::ElasticModes::unknowns

::: ATV::cpu::fem::ElasticModes::run

::: ATV::cpu::fem::add_brick_mesh

::: ATV::cpu::fem::Element

::: ATV::cpu::fem::Element::order

::: ATV::cpu::fem::Element::nodes

::: ATV::cpu::fem::Element::points

::: ATV::cpu::fem::Element::faces

::: ATV::cpu::fem::ElementTable

::: ATV::cpu::fem::Side

::: ATV::cpu::fem::Element::dimension

::: ATV::cpu::fem::Element::contains

::: ATV::cpu::fem::Element::values

::: ATV::cpu::fem::Element::gradients

::: ATV::cpu::fem::integrate

::: ATV::cpu::fem::locate

::: ATV::cpu::fem::LinearSegment

::: ATV::cpu::fem::LinearTriangle

::: ATV::cpu::fem::LinearTetrahedron

::: ATV::cpu::fem::QuadraticTetrahedron

::: ATV::cpu::fem::HexahedronStrain

::: ATV::cpu::fem::LinearHexahedron

::: ATV::cpu::fem::LinearHexahedron::strain

::: ATV::cpu::fem::QuadraticHexahedron

::: ATV::cpu::fem::QuadraturePoint

::: ATV::cpu::fem::FaceNode

::: ATV::cpu::fem::WeakForm

::: ATV::cpu::fem::WeakForm::unknowns

::: ATV::cpu::fem::WeakForm::add

::: ATV::cpu::fem::VolumetricStrain

::: ATV::cpu::fem::Elasticity

::: ATV::cpu::fem::Elasticity::volumetric_strain

::: ATV::cpu::fem::Elasticity::bulk_modulus

::: ATV::cpu::fem::ThinShell

::: ATV::cpu::fem::ThinShell::youngs_modulus

::: ATV::cpu::fem::ThinShell::poisson_ratio

::: ATV::cpu::fem::ThinShell::thickness

::: ATV::cpu::fem::AxialBar

::: ATV::cpu::fem::EulerBernoulliBeam

::: ATV::cpu::fem::EulerBernoulliBeam::axial_stiffness

::: ATV::cpu::fem::EulerBernoulliBeam::flexural_rigidity

::: ATV::cpu::fem::Conduction

::: ATV::cpu::fem::kHeatElement

::: ATV::cpu::fem::kHeatFace

::: ATV::cpu::fem::kHeatFlux

::: ATV::cpu::fem::Unknown

::: ATV::cpu::fem::LinearSolver

::: ATV::cpu::fem::LinearSolver::solve

::: ATV::cpu::fem::ConjugateGradient

::: ATV::cpu::fem::BandCholesky

::: ATV::cpu::fem::SparseCholesky

::: ATV::cpu::fem::SparseMatrix

::: ATV::cpu::fem::for_each_element

::: ATV::cpu::fem::stiffness

::: ATV::cpu::fem::lumped_mass

::: ATV::cpu::fem::from_molpy

::: ATV::cpu::fem::to_molpy

## Atoms coupled to a solid

::: ATV::cpu::ContinuumContact

::: ATV::cpu::ContinuumContact::stiffness

::: ATV::cpu::ContinuumContact::last_energy

::: ATV::cpu::StaticContinuumTie

::: ATV::cpu::StaticContinuumTie::problem

::: ATV::cpu::StaticContinuumTie::stiffness

::: ATV::cpu::StaticContinuumTie::calc_energy

::: ATV::cpu::StaticContinuumTie::calc_forces

::: ATV::cpu::kStoredEnergy

::: ATV::cpu::kNodeReaction

::: ATV::cpu::ContinuumTie

::: ATV::cpu::ContinuumTie::last_energy

::: ATV::cpu::add_ties

::: ATV::cpu::add_surface_ties

::: ATV::cpu::SolidCoupling

::: ATV::cpu::ElasticSolid

::: ATV::cpu::ElasticSolid::coupling

::: ATV::cpu::ElasticSolid::set_element

::: ATV::cpu::ElasticSolid::set_weak_form

::: ATV::cpu::ElasticSolid::last_energy

::: ATV::cpu::ElasticSolid::last_kinetic_energy

::: ATV::cpu::kNodeVelocity

::: ATV::cpu::kTieAtom

::: ATV::cpu::kTieNodes

::: ATV::cpu::kTieWeights

::: ATV::cpu::kNodeTieForce

::: ATV::cpu::solid_from_molpy

::: ATV::cpu::solid_to_molpy
