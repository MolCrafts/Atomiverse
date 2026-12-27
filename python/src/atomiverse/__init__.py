"""Atomiverse: molecular simulation compute backend for molpy.

Atomiverse binds drivers and components only — it does not bind a Frame
data type. Simulation state crosses the boundary as a ``molpy.Frame``;
each driver ``run()`` borrows it and writes results back in place. Global
results use the exact typed ``molpy.Frame.meta`` contract.

Namespaces
----------
The DEEP paths are canonical — they mirror the C++ backend layout. The
top level re-exports the same objects under LAMMPS-style compound names
as a convenience (identity, not copies:
``atomiverse.PairLJCut is atomiverse.potentials.pair.LJCut``).

=====================================  ==========================  =========================
Canonical deep path                   Top-level re-export         C++ symbol
=====================================  ==========================  =========================
``md.MD``                             ``MD``                      ``cpu::md::MD``
``md.set_units``                      ``set_units``               ``Driver::set_units`` default
``md.units_style``                    ``units_style``             ``Driver::units`` default
``md.integrator.VelocityVerlet``      ``VelocityVerlet``          ``cpu::md::VelocityVerlet``
``md.integrator.Brownian``            ``Brownian``                ``cpu::md::Brownian``
``md.integrator.NVELimit``            ``NVELimit``                ``cpu::md::NVELimit``
``md.integrator.NoseHooverNH``       ``NoseHooverNH``           ``cpu::md::NoseHooverNH``
``md.integrator.ParrinelloRahmanNPT`` ``ParrinelloRahmanNPT``     ``cpu::md::ParrinelloRahmanNPT``
``md.integrator.NvtSllod``            ``NvtSllod``                ``cpu::md::NvtSllod``
``md.integrator.GearPC``              ``GearPC``                  ``cpu::md::GearPC``
``md.thermostat.NoseHoover``          ``NoseHoover``              ``cpu::md::NoseHoover``
``md.thermostat.Langevin``            ``Langevin``                ``cpu::md::FixLangevin``
``md.thermostat.CSVR``                ``CSVR``                    ``cpu::md::FixCSVR``
``md.thermostat.GaussThermostat``     ``GaussThermostat``         ``cpu::md::GaussThermostat``
``md.thermostat.ConfigurationalThermostat`` ``ConfigurationalThermostat`` ``cpu::md::ConfigurationalThermostat``
``md.barostat.BerendsenBarostat``     ``BerendsenBarostat``       ``cpu::md::Barostat``
``md.InitVelocity``                   ``InitVelocity``            ``cpu::md::InitVelocity``
``md.FixEfield``                      ``FixEfield``               ``cpu::md::FixEfield``
``md.ChargingWork``                   ``ChargingWork``            ``cpu::electrodes::ChargingWork``
``md.PotentialProfile``               ``PotentialProfile``        ``cpu::PotentialProfile``
``md.ConfigurationalTemperature``     ``ConfigurationalTemperature`` ``cpu::ConfigurationalTemperature``
``minimizer.Minimize``                ``Minimize``                ``cpu::minimizer::Minimize``
``minimizer.LBFGS``                   ``LBFGS``                   ``cpu::minimizer::LBFGS``
``minimizer.CG``                      ``CG``                      ``cpu::minimizer::CG``
``minimizer.FIRE``                    ``FIRE``                    ``cpu::minimizer::FIRE``
``minimizer.IsotropicCellRelax``      ``IsotropicCellRelax``      ``cpu::minimizer::IsotropicCellRelax``
``minimizer.AnisotropicCellRelax``    ``AnisotropicCellRelax``    ``cpu::minimizer::AnisotropicCellRelax``
``minimizer.TriclinicCellRelax``      ``TriclinicCellRelax``      ``cpu::minimizer::TriclinicCellRelax``
``minimizer.JointIsotropicRelax``     ``JointIsotropicRelax``     ``cpu::minimizer::JointIsotropicRelax``
``minimizer.ForceConverged``          ``ForceConverged``          ``cpu::ForceConverged``
``minimizer.PressureConverged``       ``PressureConverged``       ``cpu::PressureConverged``
``minimizer.StressConverged``         ``StressConverged``         ``cpu::StressConverged``
``minimizer.MinimizeResult``          ``MinimizeResult``          ``cpu::task::TaskResult``
``neighbor.NeighborList``             ``NeighborList``            ``cpu::md::NeighborList<>``
``potentials.pair.LJCut``             ``PairLJCut``               ``cpu::PairLJCut``
``potentials.pair.LJCutCoulLong``     ``PairLJCutCoulLong``       ``cpu::PairLJCutCoulLong``
``potentials.pair.LJCutTip4pCut``     ``PairLJCutTip4pCut``       ``cpu::PairLJCutTip4pCut``
``potentials.pair.LJTypeCoeff``       ``LJTypeCoeff``             ``ATV::LJTypeCoeff``
``potentials.pair.R4TypeCoeff``       ``R4TypeCoeff``             ``ATV::R4TypeCoeff``
``potentials.pair.CoulDSF``           ``PairCoulDSF``             ``cpu::PairCoulDSF``
``potentials.pair.CoulWolf``          ``PairCoulWolf``            ``cpu::PairCoulWolf``
``potentials.pair.CoulCut``           ``PairCoulCut``             ``cpu::PairCoulCut``
``potentials.pair.GaussianCoul``      ``PairGaussianCoul``        ``cpu::PairGaussianCoul``
``potentials.pair.Morse``             ``PairMorse``               ``cpu::PairMorse``
``potentials.pair.Buck``              ``PairBuck``                ``cpu::PairBuck``
``potentials.pair.Born``              ``PairBorn``                ``cpu::PairBorn``
``potentials.pair.Yukawa``            ``PairYukawa``              ``cpu::PairYukawa``
``potentials.pair.WCA``               ``PairWCA``                 ``cpu::PairWCA``
``potentials.pair.Dpd``               ``PairDpd``                 ``cpu::PairDpd``
``longrange.CoulLong``                ``CoulLong``                ``cpu::CoulLong``
``longrange.Ewald2D``                 ``Ewald2D``                 ``cpu::Ewald2D``
``longrange.KSpaceEwald``             ``KSpaceEwald``             ``cpu::KSpaceEwald``
``longrange.KSpacePME``               ``KSpacePME``               ``cpu::KSpacePME``
``longrange.KSpacePPPM``              ``KSpacePPPM``              ``cpu::KSpacePPPM``
``potentials.bond.Harmonic``          ``BondHarmonic``            ``cpu::BondHarmonic``
``potentials.bond.Fene``              ``BondFene``                ``cpu::BondFene``
``potentials.bond.FeneExpand``        ``BondFeneExpand``          ``cpu::BondFeneExpand``
``potentials.angle.Harmonic``         ``AngleHarmonic``           ``cpu::AngleHarmonic``
``potentials.angle.Cosine``           ``AngleCosine``             ``cpu::AngleCosine``
``potentials.angle.CosineSquared``    ``AngleCosineSquared``      ``cpu::AngleCosineSquared``
``potentials.angle.Charmm``           ``AngleCharmm``             ``cpu::AngleCharmm``
``potentials.dihedral.MultiHarmonic`` ``DihedralMultiHarmonic``   ``cpu::DihedralMultiHarmonic``
``potentials.dihedral.Charmm``        ``DihedralCharmm``          ``cpu::DihedralCharmm``
``potentials.dihedral.Fourier``       ``DihedralFourier``         ``cpu::DihedralFourier``
``potentials.dihedral.TorsionTerm``   ``TorsionTerm``             ``ATV::TorsionTerm``
``potentials.improper.Harmonic``      ``ImproperHarmonic``        ``cpu::ImproperHarmonic``
``potentials.improper.Cvff``          ``ImproperCvff``            ``cpu::ImproperCvff``
``recorder.Thermo``                   ``Thermo``                  ``cpu::Thermo``
``recorder.XYZ``                      ``XYZ``                     ``cpu::XyzRecorder``
``recorder.MrecRecorder``             ``MrecRecorder``            ``cpu::MrecRecorder``
``montecarlo.MC``                     ``MC``                      ``cpu::mc::MC``
``montecarlo.KMC``                    ``KMC``                     ``cpu::mc::KMC``
``montecarlo.Widom``                  ``Widom``                   ``cpu::Widom``
``montecarlo.WidomPotential``         ``WidomPotential``          ``cpu::WidomPotential``
``montecarlo.NptMC``                  ``NptMC``                   ``MC::set_npt``
``montecarlo.GCMC``                   ``GCMC``                    ``MC::set_gcmc``
``montecarlo.TranslateMove``          ``TranslateMove``           ``cpu::mc::TranslateMove``
``montecarlo.VolumeMove``             ``VolumeMove``              ``cpu::mc::VolumeMove``
``montecarlo.InsertDeleteMove``       ``InsertDeleteMove``        ``cpu::mc::InsertDeleteMove``
``montecarlo.MoveSelector``           ``MoveSelector``            ``cpu::mc::MoveSelector``
``montecarlo.StateTransitions``       ``StateTransitions``        ``cpu::mc::StateTransitions``
``montecarlo.LinearKineticSolver``    ``LinearKineticSolver``     ``cpu::mc::LinearKineticSolver``
``pw.PW``                             ``PW``                      ``cpu::pw::PW``
``pw.PWResult``                       ``PWResult``                ``cpu::pw::PWResult``
``scf.RHF``                           ``RHF``                     ``cpu::scf::RHF``
``scf.UHF``                           ``UHF``                     ``cpu::scf::UHF``
``scf.ROHF``                          ``ROHF``                    ``cpu::scf::ROHF``
``scf.GHF``                           ``GHF``                     ``cpu::scf::GHF``
``scf.TDA``                           ``TDA``                     ``cpu::scf::TDA<RHF>``
``scf.ExcitationChannel``             ``ExcitationChannel``       ``cpu::scf::ExcitationChannel``
``scf.ExcitedStatesResult``           ``ExcitedStatesResult``     ``cpu::scf::ExcitedStatesResult``
``scf.Stability``                     ``Stability``               ``cpu::scf::Stability<RHF>``
``scf.StabilityResult``               ``StabilityResult``         ``cpu::scf::StabilityResult``
``scf.MP2``                           ``MP2``                     ``cpu::scf::MP2<RHF>`` or ``cuda::scf::MP2``
``scf.MP2Result``                     ``MP2Result``               ``cpu::scf::MP2Result``
``scf.MP3``                           ``MP3``                     ``cpu::scf::MP3<RHF>``
``scf.MP3Result``                     ``MP3Result``               ``cpu::scf::MP3Result``
``scf.ADC``                           ``ADC``                     ``cpu::scf::ADC<RHF>``
``scf.IPADC2Result``                  ``IPADC2Result``            ``cpu::scf::IPADC2Result``
``scf.FCI``                           ``FCI``                     ``cpu::scf::FCI<RHF>``
``scf.FCIResult``                     ``FCIResult``               ``cpu::scf::FCIResult``
``scf.G0W0``                          ``G0W0``                    ``cpu::scf::G0W0<RHF>``
``scf.G0W0Result``                    ``G0W0Result``              ``cpu::scf::G0W0Result``
``scf.SelectedCI``                    ``SelectedCI``              ``cpu::scf::SelectedCI``
``scf.SelectedCIResult``              ``SelectedCIResult``        ``cpu::scf::SelectedCIResult``
``scf.CudaMP2``                       ``CudaMP2``                 ``cuda::scf::MP2``
``scf.CudaRHF``                       ``CudaRHF``                 ``cuda::scf::RHF``
``scf.CudaRKS``                       ``CudaRKS``                 ``cuda::scf::RKS``
``scf.CudaUHF``                       ``CudaUHF``                 ``cuda::scf::UHF``
``scf.RKS``                           ``RKS``                     ``cpu::scf::RKS``
``scf.UKSTDA``                        ``UKSTDA``                  ``cpu::scf::TDA<UKS>``
``scf.UKS``                           ``UKS``                     ``cpu::scf::UKS``
``semiempirical.AM1``                 ``AM1``                     ``cpu::semiempirical::AM1``
``semiempirical.AM1BCCCharges``       ``AM1BCCCharges``           ``cpu::semiempirical::AM1BCCCharges``
``semiempirical.GasteigerCharges``    ``GasteigerCharges``        molpy GasteigerModel
``semiempirical.AM1Result``           ``AM1Result``               ``cpu::semiempirical::AM1Result``
``semiempirical.DFTB2``               ``DFTB2``                   ``cpu::semiempirical::DFTB2``
``semiempirical.GFN0``                ``GFN0``                    ``cpu::semiempirical::GFN0``
``semiempirical.DftbBoundary``        ``DftbBoundary``            ``cpu::semiempirical::DftbBoundary``
``semiempirical.DftbSkSet``           ``DftbSkSet``               ``cpu::semiempirical::DftbSkSet``
``semiempirical.DftbSpinConstant``    ``DftbSpinConstant``        ``cpu::semiempirical::basis_data::DftbSpinConstant``
``semiempirical.kDftbSpinConstantsPbeHa`` ``kDftbSpinConstantsPbeHa`` ``cpu::semiempirical::basis_data::kDftbSpinConstantsPbeHa``
``vibration.Hessian``                 ``Hessian``                 ``cpu::vib::Hessian``
``vibration.HessianResult``           ``HessianResult``           ``cpu::vib::HessianResult``
``finite_element.StaticProblem``      ``StaticProblem``           ``cpu::fem::StaticProblem``
``finite_element.LinearSegment``      ``LinearSegment``           ``cpu::fem::LinearSegment``
``finite_element.LinearTetrahedron``  ``LinearTetrahedron``       ``cpu::fem::LinearTetrahedron``
``finite_element.QuadraticTetrahedron``   ``QuadraticTetrahedron`` ``cpu::fem::QuadraticTetrahedron``
``finite_element.LinearHexahedron``   ``LinearHexahedron``        ``cpu::fem::LinearHexahedron``
``finite_element.QuadraticHexahedron``    ``QuadraticHexahedron``  ``cpu::fem::QuadraticHexahedron``
``finite_element.AxialBar``           ``AxialBar``                ``cpu::fem::AxialBar``
``finite_element.Elasticity``         ``Elasticity``              ``cpu::fem::Elasticity``
``finite_element.Conduction``         ``Conduction``              ``cpu::fem::Conduction``
``finite_element.ConjugateGradient``  ``ConjugateGradient``       ``cpu::fem::ConjugateGradient``
``finite_element.BandCholesky``       ``BandCholesky``            ``cpu::fem::BandCholesky``
``multiscale.ContinuumTie``           ``ContinuumTie``            ``cpu::ContinuumTie``
``multiscale.ElasticSolid``           ``ElasticSolid``            ``cpu::ElasticSolid``
``multiscale.add_ties``               ``add_ties``                ``cpu::add_ties``
``driver.single_point``               ``single_point``            ``cpu::single_point``
=====================================  ==========================  =========================

``RHF`` / ``UHF`` / ``RKS`` / ``UKS`` are the four Gaussian-basis SCF
(self-consistent field) methods — restricted / unrestricted Hartree-Fock and
Kohn-Sham DFT; ``help(atomiverse.scf)`` explains the naming and the units.

``MC`` is the shared Monte Carlo driver. ``NptMC`` and ``GCMC`` configure it:
canonical NVT (fixed particle number N, volume V, temperature T),
isothermal-isobaric NPT (fixed N, pressure P, T — the volume is sampled)
and grand-canonical muVT (fixed chemical potential mu, V, T — the particle
number is sampled). Monte Carlo samples configurations by proposing a
random trial move and accepting or rejecting it, instead of integrating
equations of motion, so a sampler takes a *mover* (``TranslateMove``,
``VolumeMove``, ``InsertDeleteMove``, or a weighted ``MoveSelector`` mix)
where MD takes an integrator, and never produces forces.
``help(atomiverse.montecarlo)`` gives the acceptance rules and the units.
The driver, movers and kinetic event model run on the CPU.
An extension built without ``mc`` raises ``AttributeError`` naming the flag
for them, like the compile-optional rows below.

``Hessian`` / ``HessianResult`` are the harmonic vibrational analysis: the
central finite-difference Hessian over any registered force source, plus the
normal modes and the rigid-rotor/harmonic-oscillator (RRHO) thermochemistry
it diagonalizes into. Translations and rotations are projected out, so
``frequencies`` holds exactly ``3N-6`` entries (``3N-5`` when linear, none
at all for a lone atom) in cm⁻¹, and the thermochemistry is reported in
Hartree relative to an electronic energy of zero.
For crystals, ``Phonon.run(unit)`` returns the unprojected supercell
spectrum and force constants in a ``PhononResult``. Reuse them with
``PhononDispersion.compute(result, unit)`` to obtain a
``PhononDispersionResult`` along a fractional reciprocal path.
``help(atomiverse.vibration)`` gives the frame contract (masses come from
the ``atomic_number`` column, Z = 1..18), the rotational symmetry number you
must supply yourself, and the units. Like Monte Carlo it is CPU-only and takes
no ``device=``.

``StaticProblem`` solves a static finite-element problem on a mesh held by a
``molpy.Frame``. It is assembled from an element, a weak
form and a linear solver; ``help(atomiverse.finite_element)`` gives the parts
and the mesh columns. In an ``MD`` run, ``ElasticSolid`` moves such a mesh and
``ContinuumTie`` ties atoms to it; see ``help(atomiverse.multiscale)``.

``LBFGS`` / ``CG`` / ``FIRE`` are the three fixed-cell geometry optimizers
and ``IsotropicCellRelax`` / ``AnisotropicCellRelax`` /
``TriclinicCellRelax`` / ``JointIsotropicRelax`` the four variable-cell
relaxers — they move the periodic *box* (isotropically, per axis, with shear,
or jointly with the atoms) towards a target pressure. The optimizer slot is
singular, so these seven are alternatives. Termination is a separate,
composable object: an optimizer publishes metrics and a criterion judges them,
which is ``ForceConverged`` for a fixed cell and ``PressureConverged`` /
``StressConverged`` for a variable one. A relaxer additionally needs a force
source that writes the cell virial, which the classical evaluators do and the
electronic-structure ones bound here do not; ``help(atomiverse.minimizer)``
gives that gate, the pairing rules and the units.

The real-space force-field catalogue is the ``set_evaluator`` slot's menu,
and the slot is plural: a full force field is several calls. Pair styles are
``PairLJCut`` (Lennard-Jones), ``PairMorse`` (a bonded-pair well),
``PairBuck`` / ``PairBorn`` (Born-Mayer repulsion, the latter as a per-type
Fumi-Tosi table with a +D/r⁸ core), ``PairYukawa`` (screened, chargeless),
``PairWCA`` (purely repulsive, cutoff derived from σ) and ``PairDpd``
(dissipative particle dynamics — a thermostat as well as a potential, so it
replaces rather than joins one). Bonded styles are ``BondHarmonic`` /
``BondFene``, ``AngleHarmonic`` / ``AngleCosine`` / ``AngleCosineSquared``,
``DihedralMultiHarmonic`` /
``DihedralCharmm`` / ``DihedralFourier`` and ``ImproperHarmonic`` /
``ImproperCvff``, each reading the matching
topology block of the frame and indexing its parameters by that block's
type. Supply a ``NeighborList`` covering the longest pair cutoff. Morse,
Buckingham, Yukawa and WCA can also walk all owned pairs on one CPU rank
when a covering list is absent. Bonded styles walk topology tuples.
``PairBorn``'s type keys are FORCE-FIELD TYPES — the frame's
``atoms.type_id`` column, not ``atomic_number`` (the species). And
``PairDpd`` thermostats as well as
interacts, so it *replaces* ``NoseHoover`` / ``Langevin`` / ``CSVR`` instead
of joining them. All of them are unconditional — a real-space style has no
build flag of its own — and ``help(atomiverse.potentials)`` gives the deep
spellings and the units.

Every compute name belongs to one product module (``md``, ``minimize``,
``mc``, ``vib``, ``fem``, ``am1``, ``hf``, ``pw``, ``kspace``,
``potentials``). On an extension built without that module, importing the
deep module raises ``MissingDomainError`` (an ``ImportError``) and the
top-level name raises ``AttributeError``, both naming the ``ATV_BUILD_*`` flag to turn on.

``__all__`` is the subset of the public names that the installed extension
actually carries: a native wheel holds only the modules it was configured
with, and ``from atomiverse import *`` must work on every such build.

Drivers use the same **categorical setters** as C++ (not phase-only
``add`` as the primary path)::

    sim = av.MD(units="real")  # LAMMPS units: kcal/mol, Å, fs, K, atm
    sim.set_evaluator(av.PairLJCut(0.2381, 3.4, 8.5))  # argon
    sim.set_neighbor(av.NeighborList(8.5, 0.5))
    sim.set_integrator(av.VelocityVerlet(1.0))
    sim.set_thermo(200)
    sim.build()
    sim.run(frame, 1000)

Backend selection is a ``device=`` constructor parameter (PyTorch-style),
never a namespace axis: ``MD(device="cpu")`` today; ``"cuda"`` raises
``ValueError`` until the CUDA bindings land.

A pure-Python wheel (no ``_atomiverse`` extension) still imports and
exposes ``__version__``; compute names raise an install-oriented
``ImportError`` pointing at ``python -m atomiverse config/compile/install``.
"""

from __future__ import annotations

from typing import Any

from atomiverse._binding import (
    MissingDomainError,
    _cpp,
    extension_available,
    has_domain,
    missing_domain_message,
    require_cpp,
)

__version__ = "0.1.0"

# Top-level compute re-exports. Resolved lazily via PEP 562 so the package
# imports without the extension, and so submodules are not pulled in at
# import time (avoids stale editable maps and circular loads).
_COMPUTE_EXPORTS: dict[str, tuple[str, str]] = {
    "MD": ("atomiverse.md", "MD"),
    "Remd": ("atomiverse.md", "Remd"),
    "set_units": ("atomiverse.md", "set_units"),
    "units_style": ("atomiverse.md", "units_style"),
    "InitVelocity": ("atomiverse.md", "InitVelocity"),
    "VelocityVerlet": ("atomiverse.md.integrator", "VelocityVerlet"),
    "Brownian": ("atomiverse.md.integrator", "Brownian"),
    "NVELimit": ("atomiverse.md.integrator", "NVELimit"),
    "NoseHooverNH": ("atomiverse.md.integrator", "NoseHooverNH"),
    "ParrinelloRahmanNPT": ("atomiverse.md.integrator", "ParrinelloRahmanNPT"),
    "NvtSllod": ("atomiverse.md.integrator", "NvtSllod"),
    "GearPC": ("atomiverse.md.integrator", "GearPC"),
    "NoseHoover": ("atomiverse.md.thermostat", "NoseHoover"),
    "Langevin": ("atomiverse.md.thermostat", "Langevin"),
    "CSVR": ("atomiverse.md.thermostat", "CSVR"),
    "GaussThermostat": ("atomiverse.md.thermostat", "GaussThermostat"),
    "ConfigurationalThermostat": (
        "atomiverse.md.thermostat",
        "ConfigurationalThermostat",
    ),
    "BerendsenBarostat": ("atomiverse.md.barostat", "BerendsenBarostat"),
    "BasinHopping": ("atomiverse.minimizer", "BasinHopping"),
    "Minimize": ("atomiverse.minimizer", "Minimize"),
    "NEB": ("atomiverse.path", "NEB"),
    "SteepestDescent": ("atomiverse.minimizer", "SteepestDescent"),
    "LBFGS": ("atomiverse.minimizer", "LBFGS"),
    "CG": ("atomiverse.minimizer", "CG"),
    "FIRE": ("atomiverse.minimizer", "FIRE"),
    "IsotropicCellRelax": ("atomiverse.minimizer", "IsotropicCellRelax"),
    "AnisotropicCellRelax": ("atomiverse.minimizer", "AnisotropicCellRelax"),
    "TriclinicCellRelax": ("atomiverse.minimizer", "TriclinicCellRelax"),
    "JointIsotropicRelax": ("atomiverse.minimizer", "JointIsotropicRelax"),
    "ForceConverged": ("atomiverse.minimizer", "ForceConverged"),
    "PressureConverged": ("atomiverse.minimizer", "PressureConverged"),
    "StressConverged": ("atomiverse.minimizer", "StressConverged"),
    "MinimizeResult": ("atomiverse.minimizer", "MinimizeResult"),
    "NeighborList": ("atomiverse.neighbor", "NeighborList"),
    "PairLJCut": ("atomiverse.potentials.pair", "LJCut"),
    "BondClass2": ("atomiverse.potentials.bond", "Class2"),
    "BondClass2Coeff": ("atomiverse.potentials.bond", "Class2Coeff"),
    "AngleClass2": ("atomiverse.potentials.angle", "Class2"),
    "AngleClass2Coeff": ("atomiverse.potentials.angle", "Class2Coeff"),
    "DihedralClass2": ("atomiverse.potentials.dihedral", "Class2"),
    "ImproperClass2": ("atomiverse.potentials.improper", "Class2"),
    "DihedralClass2Coeff": ("atomiverse.potentials.dihedral", "Class2Coeff"),
    "ImproperClass2Coeff": ("atomiverse.potentials.improper", "Class2Coeff"),
    "PairLJClass2CoulLong": ("atomiverse.potentials.pair", "LJClass2CoulLong"),
    "PairLJCutCoulLong": ("atomiverse.potentials.pair", "LJCutCoulLong"),
    "PairLJCutTip4pCut": ("atomiverse.potentials.pair", "LJCutTip4pCut"),
    "LJTypeCoeff": ("atomiverse.potentials.pair", "LJTypeCoeff"),
    "R4TypeCoeff": ("atomiverse.potentials.pair", "R4TypeCoeff"),
    "PairCoulDSF": ("atomiverse.potentials.pair", "CoulDSF"),
    "PairCoulWolf": ("atomiverse.potentials.pair", "CoulWolf"),
    "GbObc2": ("atomiverse.potentials", "GbObc2"),
    "PairCoulCut": ("atomiverse.potentials.pair", "CoulCut"),
    "PairGaussianCoul": ("atomiverse.potentials.pair", "GaussianCoul"),
    "PairMorse": ("atomiverse.potentials.pair", "Morse"),
    "PairBuck": ("atomiverse.potentials.pair", "Buck"),
    "PairBorn": ("atomiverse.potentials.pair", "Born"),
    "PairYukawa": ("atomiverse.potentials.pair", "Yukawa"),
    "PairWCA": ("atomiverse.potentials.pair", "WCA"),
    "PairDpd": ("atomiverse.potentials.pair", "Dpd"),
    "CoulLong": ("atomiverse.longrange", "CoulLong"),
    "Ewald2D": ("atomiverse.longrange", "Ewald2D"),
    "KSpaceEwald": ("atomiverse.longrange", "KSpaceEwald"),
    "KSpacePME": ("atomiverse.longrange", "KSpacePME"),
    "KSpacePPPM": ("atomiverse.longrange", "KSpacePPPM"),
    "BondHarmonic": ("atomiverse.potentials.bond", "Harmonic"),
    "BondFene": ("atomiverse.potentials.bond", "Fene"),
    "BondFeneExpand": ("atomiverse.potentials.bond", "FeneExpand"),
    "AngleHarmonic": ("atomiverse.potentials.angle", "Harmonic"),
    "AngleCosine": ("atomiverse.potentials.angle", "Cosine"),
    "AngleCosineSquared": ("atomiverse.potentials.angle", "CosineSquared"),
    "AngleCharmm": ("atomiverse.potentials.angle", "Charmm"),
    "FixEfield": ("atomiverse.md", "FixEfield"),
    "ChargingWork": ("atomiverse.md", "ChargingWork"),
    "PotentialProfile": ("atomiverse.md", "PotentialProfile"),
    "QEq": ("atomiverse.md", "QEq"),
    "ConfigurationalTemperature": ("atomiverse.md", "ConfigurationalTemperature"),
    "ConstPotBO": ("atomiverse.md", "ConstPotBO"),
    "ChargeChargeAutocorr": ("atomiverse.md", "ChargeChargeAutocorr"),
    "ElastanceObserver": ("atomiverse.md", "ElastanceObserver"),
    "DihedralMultiHarmonic": ("atomiverse.potentials.dihedral", "MultiHarmonic"),
    "DihedralCharmm": ("atomiverse.potentials.dihedral", "Charmm"),
    "DihedralFourier": ("atomiverse.potentials.dihedral", "Fourier"),
    "TorsionTerm": ("atomiverse.potentials.dihedral", "TorsionTerm"),
    "ImproperHarmonic": ("atomiverse.potentials.improper", "Harmonic"),
    "ImproperCvff": ("atomiverse.potentials.improper", "Cvff"),
    "Thermo": ("atomiverse.recorder", "Thermo"),
    "XYZ": ("atomiverse.recorder", "XYZ"),
    "MrecRecorder": ("atomiverse.recorder", "MrecRecorder"),
    "MC": ("atomiverse.montecarlo", "MC"),
    "KMC": ("atomiverse.montecarlo", "KMC"),
    "Widom": ("atomiverse.montecarlo", "Widom"),
    "WidomPotential": ("atomiverse.montecarlo", "WidomPotential"),
    "NptMC": ("atomiverse.montecarlo", "NptMC"),
    "GCMC": ("atomiverse.montecarlo", "GCMC"),
    "TranslateMove": ("atomiverse.montecarlo", "TranslateMove"),
    "VolumeMove": ("atomiverse.montecarlo", "VolumeMove"),
    "InsertDeleteMove": ("atomiverse.montecarlo", "InsertDeleteMove"),
    "MoveSelector": ("atomiverse.montecarlo", "MoveSelector"),
    "TorsionMove": ("atomiverse.montecarlo", "TorsionMove"),
    "EndMerRotationMove": ("atomiverse.montecarlo", "EndMerRotationMove"),
    "LibrationMove": ("atomiverse.montecarlo", "LibrationMove"),
    "DimerFlipMove": ("atomiverse.montecarlo", "DimerFlipMove"),
    "PivotMove": ("atomiverse.montecarlo", "PivotMove"),
    "ReptationMove": ("atomiverse.montecarlo", "ReptationMove"),
    "GeneralizedReptationMove": ("atomiverse.montecarlo", "GeneralizedReptationMove"),
    "CBMCMove": ("atomiverse.montecarlo", "CBMCMove"),
    "ExtendedCBMCMove": ("atomiverse.montecarlo", "ExtendedCBMCMove"),
    "ConRotMove": ("atomiverse.montecarlo", "ConRotMove"),
    "ParallelRotationMove": ("atomiverse.montecarlo", "ParallelRotationMove"),
    "AtomIdentityExchangeMove": ("atomiverse.montecarlo", "AtomIdentityExchangeMove"),
    "StateTransitions": ("atomiverse.montecarlo", "StateTransitions"),
    "LinearKineticSolver": ("atomiverse.montecarlo", "LinearKineticSolver"),
    "AM1": ("atomiverse.semiempirical", "AM1"),
    "RM1": ("atomiverse.semiempirical", "RM1"),
    "MNDO": ("atomiverse.semiempirical", "MNDO"),
    "PM3": ("atomiverse.semiempirical", "PM3"),
    "AM1BCCCharges": ("atomiverse.semiempirical", "AM1BCCCharges"),
    "GasteigerCharges": ("atomiverse.semiempirical", "GasteigerCharges"),
    "AM1Result": ("atomiverse.semiempirical", "AM1Result"),
    "RM1Result": ("atomiverse.semiempirical", "RM1Result"),
    "MNDOResult": ("atomiverse.semiempirical", "MNDOResult"),
    "PM3Result": ("atomiverse.semiempirical", "PM3Result"),
    "IPEA": ("atomiverse.semiempirical", "IPEA"),
    "DFTB0": ("atomiverse.semiempirical", "DFTB0"),
    "GFN0": ("atomiverse.semiempirical", "GFN0"),
    "DFTB2": ("atomiverse.semiempirical", "DFTB2"),
    "DftbBoundary": ("atomiverse.semiempirical", "DftbBoundary"),
    "DftbSkSet": ("atomiverse.semiempirical", "DftbSkSet"),
    "DftbSpinConstant": ("atomiverse.semiempirical", "DftbSpinConstant"),
    "kDftbSpinConstantsPbeHa": (
        "atomiverse.semiempirical",
        "kDftbSpinConstantsPbeHa",
    ),
    "kDftbSpinConstantsLdaHa": (
        "atomiverse.semiempirical",
        "kDftbSpinConstantsLdaHa",
    ),
    "Hessian": ("atomiverse.vibration", "Hessian"),
    "HessianResult": ("atomiverse.vibration", "HessianResult"),
    "Phonon": ("atomiverse.vibration", "Phonon"),
    "PhononResult": ("atomiverse.vibration", "PhononResult"),
    "PhononDispersion": ("atomiverse.vibration", "PhononDispersion"),
    "PhononDispersionResult": ("atomiverse.vibration", "PhononDispersionResult"),
    "StaticProblem": ("atomiverse.finite_element", "StaticProblem"),
    "LinearSegment": ("atomiverse.finite_element", "LinearSegment"),
    "LinearTetrahedron": ("atomiverse.finite_element", "LinearTetrahedron"),
    "QuadraticTetrahedron": ("atomiverse.finite_element", "QuadraticTetrahedron"),
    "LinearHexahedron": ("atomiverse.finite_element", "LinearHexahedron"),
    "QuadraticHexahedron": ("atomiverse.finite_element", "QuadraticHexahedron"),
    "AxialBar": ("atomiverse.finite_element", "AxialBar"),
    "Elasticity": ("atomiverse.finite_element", "Elasticity"),
    "Conduction": ("atomiverse.finite_element", "Conduction"),
    "ConjugateGradient": ("atomiverse.finite_element", "ConjugateGradient"),
    "BandCholesky": ("atomiverse.finite_element", "BandCholesky"),
    "ContinuumTie": ("atomiverse.multiscale", "ContinuumTie"),
    "ElasticSolid": ("atomiverse.multiscale", "ElasticSolid"),
    "add_ties": ("atomiverse.multiscale", "add_ties"),
    "single_point": ("atomiverse.driver", "single_point"),
    "Evaluate": ("atomiverse.driver", "Evaluate"),
    "SoftCorePerturbation": ("atomiverse.perturbation", "SoftCorePerturbation"),
    "PW": ("atomiverse.pw", "PW"),
    "PWResult": ("atomiverse.pw", "PWResult"),
    "NormConservingPotential": ("atomiverse.pw", "NormConservingPotential"),
    "GthPseudopotential": ("atomiverse.pw", "GthPseudopotential"),
    "UpfPseudopotential": ("atomiverse.pw", "UpfPseudopotential"),
    "Stability": ("atomiverse.scf", "Stability"),
    "StabilityResult": ("atomiverse.scf", "StabilityResult"),
    "RHF": ("atomiverse.scf", "RHF"),
    "TDA": ("atomiverse.scf", "TDA"),
    "ExcitationChannel": ("atomiverse.scf", "ExcitationChannel"),
    "ExcitedStatesResult": ("atomiverse.scf", "ExcitedStatesResult"),
    "UHF": ("atomiverse.scf", "UHF"),
    "ROHF": ("atomiverse.scf", "ROHF"),
    "GHF": ("atomiverse.scf", "GHF"),
    "MP2": ("atomiverse.scf", "MP2"),
    "MP2Result": ("atomiverse.scf", "MP2Result"),
    "MP3": ("atomiverse.scf", "MP3"),
    "MP3Result": ("atomiverse.scf", "MP3Result"),
    "ADC": ("atomiverse.scf", "ADC"),
    "IPADC2Result": ("atomiverse.scf", "IPADC2Result"),
    "FCI": ("atomiverse.scf", "FCI"),
    "FCIResult": ("atomiverse.scf", "FCIResult"),
    "G0W0": ("atomiverse.scf", "G0W0"),
    "G0W0Result": ("atomiverse.scf", "G0W0Result"),
    "SelectedCI": ("atomiverse.scf", "SelectedCI"),
    "SelectedCIResult": ("atomiverse.scf", "SelectedCIResult"),
    "CudaMP2": ("atomiverse.scf", "CudaMP2"),
    "CudaRHF": ("atomiverse.scf", "CudaRHF"),
    "CudaRKS": ("atomiverse.scf", "CudaRKS"),
    "CudaUHF": ("atomiverse.scf", "CudaUHF"),
    "RKS": ("atomiverse.scf", "RKS"),
    "UKSTDA": ("atomiverse.scf", "UKSTDA"),
    "TDDFT": ("atomiverse.scf", "TDDFT"),
    "UKS": ("atomiverse.scf", "UKS"),
}

# The deep modules themselves (`atomiverse.md`, `atomiverse.potentials`, ...),
# resolved lazily like the names above, so `atomiverse.md.MD` needs no explicit
# `import atomiverse.md`: every module a compute name lives in, and the
# force-field compiler, which exports no top-level name.
_DEEP_MODULES: frozenset[str] = frozenset(
    {module.split(".")[1] for module, _ in _COMPUTE_EXPORTS.values()} | {"forcefield"}
)

# Names whose product module is not the one their deep module needs: the
# reciprocal solver lives in `longrange` (a `potentials` module) but is built
# by `kspace`, which pulls `potentials` in.
_NAME_DOMAINS: dict[str, str] = {
    "Remd": "path",
    "BondClass2": "class2",
    "BondClass2Coeff": "class2",
    "AngleClass2": "class2",
    "AngleClass2Coeff": "class2",
    "DihedralClass2": "class2",
    "ImproperClass2": "class2",
    "DihedralClass2Coeff": "class2",
    "ImproperClass2Coeff": "class2",
    "PairLJClass2CoulLong": "class2",
    "KSpacePME": "kspace",
    "KSpacePPPM": "kspace",
}

# The public top-level names. `__all__` is the subset the installed extension
# carries, computed on first access in `__getattr__`.
_PUBLIC: tuple[str, ...] = (
    "MD",
    "Remd",
    "set_units",
    "units_style",
    "VelocityVerlet",
    "Brownian",
    "NVELimit",
    "NoseHooverNH",
    "ParrinelloRahmanNPT",
    "NvtSllod",
    "GearPC",
    "InitVelocity",
    "NoseHoover",
    "Langevin",
    "CSVR",
    "GaussThermostat",
    "ConfigurationalThermostat",
    "BerendsenBarostat",
    "Minimize",
    "NEB",
    "BasinHopping",
    "SteepestDescent",
    "LBFGS",
    "CG",
    "FIRE",
    "IsotropicCellRelax",
    "AnisotropicCellRelax",
    "TriclinicCellRelax",
    "JointIsotropicRelax",
    "ForceConverged",
    "PressureConverged",
    "StressConverged",
    "MinimizeResult",
    "PairLJCut",
    "BondClass2",
    "BondClass2Coeff",
    "AngleClass2",
    "AngleClass2Coeff",
    "DihedralClass2",
    "ImproperClass2",
    "DihedralClass2Coeff",
    "ImproperClass2Coeff",
    "PairLJClass2CoulLong",
    "PairLJCutCoulLong",
    "PairLJCutTip4pCut",
    "LJTypeCoeff",
    "R4TypeCoeff",
    "PairCoulDSF",
    "PairCoulWolf",
    "GbObc2",
    "PairCoulCut",
    "PairGaussianCoul",
    "PairMorse",
    "PairBuck",
    "PairBorn",
    "PairYukawa",
    "PairWCA",
    "PairDpd",
    "CoulLong",
    "Ewald2D",
    "KSpaceEwald",
    "NeighborList",
    "BondHarmonic",
    "BondFene",
    "BondFeneExpand",
    "AngleHarmonic",
    "AngleCosine",
    "AngleCosineSquared",
    "AngleCharmm",
    "FixEfield",
    "ChargingWork",
    "PotentialProfile",
    "QEq",
    "ConfigurationalTemperature",
    "ConstPotBO",
    "ChargeChargeAutocorr",
    "ElastanceObserver",
    "DihedralMultiHarmonic",
    "DihedralCharmm",
    "DihedralFourier",
    "TorsionTerm",
    "ImproperHarmonic",
    "ImproperCvff",
    "Thermo",
    "XYZ",
    "MC",
    "KMC",
    "Widom",
    "WidomPotential",
    "NptMC",
    "GCMC",
    "TranslateMove",
    "VolumeMove",
    "InsertDeleteMove",
    "MoveSelector",
    "TorsionMove",
    "EndMerRotationMove",
    "LibrationMove",
    "DimerFlipMove",
    "PivotMove",
    "ReptationMove",
    "GeneralizedReptationMove",
    "CBMCMove",
    "ExtendedCBMCMove",
    "ConRotMove",
    "ParallelRotationMove",
    "AtomIdentityExchangeMove",
    "StateTransitions",
    "LinearKineticSolver",
    "AM1",
    "RM1",
    "MNDO",
    "PM3",
    "AM1BCCCharges",
    "GasteigerCharges",
    "AM1Result",
    "RM1Result",
    "MNDOResult",
    "PM3Result",
    "IPEA",
    "DFTB0",
    "GFN0",
    "DFTB2",
    "DftbBoundary",
    "DftbSkSet",
    "DftbSpinConstant",
    "kDftbSpinConstantsPbeHa",
    "kDftbSpinConstantsLdaHa",
    "Hessian",
    "HessianResult",
    "Phonon",
    "PhononResult",
    "PhononDispersion",
    "PhononDispersionResult",
    "StaticProblem",
    "LinearSegment",
    "LinearTetrahedron",
    "QuadraticTetrahedron",
    "LinearHexahedron",
    "QuadraticHexahedron",
    "AxialBar",
    "Elasticity",
    "Conduction",
    "ConjugateGradient",
    "BandCholesky",
    "ContinuumTie",
    "ElasticSolid",
    "add_ties",
    "single_point",
    "Evaluate",
    "SoftCorePerturbation",
    "Stability",
    "StabilityResult",
    "RHF",
    "TDA",
    "ExcitationChannel",
    "ExcitedStatesResult",
    "UHF",
    "ROHF",
    "GHF",
    "MP2",
    "MP2Result",
    "MP3",
    "MP3Result",
    "ADC",
    "IPADC2Result",
    "FCI",
    "FCIResult",
    "G0W0",
    "G0W0Result",
    "SelectedCI",
    "SelectedCIResult",
    "RKS",
    "UKSTDA",
    "TDDFT",
    "UKS",
    "CudaMP2",
    "CudaRHF",
    "CudaRKS",
    "CudaUHF",
)


def _carried(name: str) -> bool:
    try:
        __getattr__(name)
    except (AttributeError, ImportError):
        return False
    return True


def __getattr__(name: str) -> Any:
    if name == "__all__":
        # Without the extension every name raises the install hint, which is
        # what a star import should surface; with it, keep what resolves.
        if not extension_available():
            return list(_PUBLIC)
        names = [n for n in _PUBLIC if _carried(n)]
        globals()["__all__"] = names
        return names
    if name in ("__git_commit__", "__git_dirty__"):
        # The source revision the extension was built from: a 40-hex commit
        # or "unknown", and whether tracked files differed from it (None
        # when unknown). See cmake/AtvSourceStamp.cmake.
        require_cpp()
        return getattr(_cpp, name)
    attr: str | None
    if name in _DEEP_MODULES:
        mod_name, attr = f"{__name__}.{name}", None
    elif name in _COMPUTE_EXPORTS:
        mod_name, attr = _COMPUTE_EXPORTS[name]
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    # Extension must be present before any compute symbol resolves.
    require_cpp()
    domain = _NAME_DOMAINS.get(name)
    if domain is not None and not has_domain(domain):
        raise AttributeError(missing_domain_message(f"{__name__}.{name}", domain))
    import importlib

    try:
        mod = importlib.import_module(mod_name)
    except MissingDomainError as exc:
        # A name this build does not carry is a missing attribute, which is
        # what `hasattr` and `__all__` rely on; the message names the flag.
        raise AttributeError(
            missing_domain_message(f"{__name__}.{name}", exc.module)
        ) from exc
    value = mod if attr is None else getattr(mod, attr)
    globals()[name] = value  # cache
    return value


def __dir__() -> list[str]:
    names = [*globals(), *_COMPUTE_EXPORTS, *_DEEP_MODULES]
    return sorted(set(names))
