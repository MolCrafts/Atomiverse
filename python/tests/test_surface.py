"""Honest Python binding surface tests (specs: arch-refactor-08-python,
python-api-namespaces-am1).

The atomiverse wheel must expose the honest MD + CPU Minimize + optional PW + AM1 surface,
with each top-level name an identity re-export of its deep canonical
namespace (pinned per row in test_namespaces.py):

* Canonical LAMMPS-style component names (``PairLJCut``, ``BondHarmonic``,
  ``AngleHarmonic``, ``DihedralMultiHarmonic``) with no legacy aliases
  (``LJ``, ``HarmonicBond``, ``HarmonicAngle``, ``MultiHarmonicDihedral``)
  and no deprecation shims.
* The AM1 semiempirical single-point pair (``AM1``,
  ``AM1Result``) plus the ``single_point`` entry point.
* The old ``optimizer`` facade is gone and FAILS LOUD:
  ``atomiverse.optimizer`` no longer imports, dead package attributes raise
  ``AttributeError``, and the ``_cpp`` extension carries none of the
  never-bound SCF-bag / legacy optimizer symbols (``SCFConfig``, ``XCType``,
  ``scf_gradient``, ...) — the SCF surface is the concrete methods, never a
  config bag.
* Gaussian SCF (spec py-scf-single-point) exposes the concrete methods
  ``RHF`` / ``UHF`` / ``ROHF`` / ``GHF`` / ``RKS`` / ``UKS`` through
  ``atomiverse.scf``. They are compile-optional (``ATV_BUILD_HF``) and are
  included in the top-level ``__all__`` when the installed extension carries them.
  CUDA HF builds additionally expose ``CudaRHF``, ``CudaRKS``, ``CudaUHF`` and ``CudaMP2``.
* Plane-wave DFT uses the concrete ``PW`` method (members → build → run).
  PW types are present only when the extension was
  built with ``ATV_BUILD_PW=ON``; the deleted functional entry is absent on
  every build.
* Trajectory output (spec py-recorder-xyz): ``XYZ`` is an unconditional
  top-level name beside ``Thermo`` — the wheel forces ``ATV_BUILD_IO=ON``
  through the CMake module DAG, so it is never capability-probed.
* Monte Carlo (spec py-mc): the three presets ``MC`` / ``NptMC`` / ``GCMC``
  and their four movers (``TranslateMove``, ``VolumeMove``,
  ``InsertDeleteMove``, ``MoveSelector``) are public top-level names
  beside the MD surface.
* Molecular and crystal vibration drivers and results
  are public top-level names beside the Monte Carlo surface.
* Static finite elements: ``StaticProblem`` and its elements, weak forms and
  linear solvers are public top-level names.
* Geometry optimization (spec py-minimize-full): beside ``LBFGS`` /
  ``ForceConverged`` the surface carries the two other optimizers (``CG``,
  ``FIRE``), the four variable-cell relaxers (``IsotropicCellRelax``,
  ``AnisotropicCellRelax``, ``TriclinicCellRelax``,
  ``JointIsotropicRelax``) and the two cell-relax criteria
  (``PressureConverged``, ``StressConverged``).
* ``__all__`` is the subset of the public names the installed extension
  carries, so ``from atomiverse import *`` works on any module selection.
* Electrostatics (spec py-coulomb-pme): ``PairCoulCut`` and ``CoulLong``
  are unconditional top-level names; ``KSpacePME`` is compile-optional
  (``ATV_BUILD_KSPACE``) and therefore reachable only through the lazy
  attribute + ``atomiverse.longrange``, never through ``__all__``.

Smoke parameters reuse the verified conftest values (Ar LJ
epsilon=0.0104 eV, sigma=3.4 A, mass 39.948 amu; PW on the in-tree
analytic ``gth_name="GTH-PBE-q4"`` at ecut 8 Ry / 1 k-point: "runs,
underconverged") — no new reference values are introduced.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import molpy

import atomiverse as av
from atomiverse._binding import _cpp, extension_available
from _domains import needs

# Capability probes are short-circuited on ``extension_available()``: the
# missing-extension sentinel raises ImportError (not AttributeError) from
# ``__getattr__``, so a bare ``hasattr(_cpp, ...)`` would blow up at import
# time on a pure-Python wheel instead of letting conftest skip the file.
# Same idiom as test_md.py.
_HAS_PW: bool = extension_available() and hasattr(_cpp, "PW")
_HAS_KSPACE: bool = extension_available() and hasattr(_cpp, "KSpacePME")
_HAS_HF: bool = extension_available() and hasattr(_cpp, "RHF")
_HAS_CUDA_HF: bool = extension_available() and hasattr(_cpp, "CudaRHF")

# The concrete Gaussian SCF methods (spec py-scf-single-point).
_SCF_METHODS: tuple[str, ...] = (
    "Stability", "StabilityResult",
    "TDA", "TDDFT", "UKSTDA", "ExcitationChannel", "ExcitedStatesResult",
    "RHF", "UHF", "ROHF", "GHF", "RKS", "UKS", "MP2", "MP2Result", "MP3", "MP3Result",
    "ADC", "IPADC2Result",
    "FCI", "FCIResult",
    "G0W0", "G0W0Result",
    "SelectedCI", "SelectedCIResult",
)
_CUDA_SCF_METHODS: tuple[str, ...] = ("CudaRHF", "CudaRKS", "CudaUHF", "CudaMP2")

# ── Shared surface definitions ──────────────────────────────────────

_CANONICAL_NEW_NAMES: tuple[str, ...] = (
    "PairLJCut",
    "BondHarmonic",
    "AngleHarmonic",
    "DihedralMultiHarmonic",
)

# The public top-level names (``atomiverse._PUBLIC``), the same on every
# build. Compile-optional object types (``PW`` / ``PWResult``, ``KSpacePME``)
# are NOT among them: they are reachable through the lazy ``__getattr__`` +
# their deep module when the extension carries them, and raise a
# build-flag-naming AttributeError when it does not. The Gaussian CPU/CUDA
# methods are among the public candidates; __all__ filters them by availability.
_CANONICAL_ALL: frozenset[str] = frozenset(
    {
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
        "BerendsenBarostat",
        "InitVelocity",
        "NoseHoover",
        "Langevin",
        "CSVR",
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
        "PairLJCutCoulLong",
        "PairLJCutTip4pCut",
        "GbObc2",
        "BondClass2",
        "BondClass2Coeff",
        "AngleClass2",
        "AngleClass2Coeff",
        "DihedralClass2",
        "ImproperClass2",
        "DihedralClass2Coeff",
        "ImproperClass2Coeff",
        "PairLJClass2CoulLong",
        "LJTypeCoeff",
        "R4TypeCoeff",
        "PairCoulDSF",
        "PairCoulWolf",
        "PairCoulCut",
        "PairGaussianCoul",
        "CoulLong",
        "NeighborList",
        "BondHarmonic",
        "AngleHarmonic",
        "AngleCharmm",
        "DihedralMultiHarmonic",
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
        "AM1Result",
        "RM1Result",
        "MNDOResult",
        "PM3Result",
        "AM1BCCCharges",
        "IPEA",
        "GasteigerCharges",
        "DFTB0",
        "GFN0",
        "DFTB2",
        "DftbBoundary",
        "DftbSkSet",
        "DftbSpinConstant",
        "kDftbSpinConstantsPbeHa",
        "kDftbSpinConstantsLdaHa",
        "single_point",
        "Evaluate",
        "SoftCorePerturbation",
        "TDA",
        "TDDFT",
        "UKSTDA",
        "ExcitationChannel",
        "ExcitedStatesResult",
        "Stability",
        "StabilityResult",
        "RHF",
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
        "UKS",
        "CudaMP2",
        "CudaRHF",
        "CudaRKS",
        "CudaUHF",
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
        # Force-field catalogue growth (spec py-pair-styles): six pair
        # styles and four bonded styles, all unconditional — they are
        # plain `cpu/potentials/` components with no build flag of their
        # own, exactly like PairLJCut / BondHarmonic beside them.
        "PairMorse",
        "PairBuck",
        "PairBorn",
        "PairYukawa",
        "PairWCA",
        "PairDpd",
        "BondFene",
        "BondFeneExpand",
        "DihedralCharmm",
        "DihedralFourier",
        "TorsionTerm",
        "ImproperHarmonic",
        # NVT SLLOD (CPU + CUDA) and the coarse-grained polymer-electrolyte
        # pair: the cosine bending angle and the uniform electric field.
        "NvtSllod",
        "AngleCosine",
        "AngleCosineSquared",
        "FixEfield",
        "ChargingWork",
        "PotentialProfile",
        "QEq",
        # The Amber/GAFF improper of molpy force fields (atomiverse.forcefield).
        "ImproperCvff",
        # Thermostatted NEMD of molten salts (spec nemd-thermostats, CPU):
        # the Gear integrator, its two thermostat kinds, the
        # configurational-temperature observer and the FFT-free Ewald
        # reciprocal half that supplies its curvature.
        "GearPC",
        "GaussThermostat",
        "ConfigurationalThermostat",
        "ConfigurationalTemperature",
        "ConstPotBO",
        "ChargeChargeAutocorr",
        "ElastanceObserver",
        "Ewald2D",
        "KSpaceEwald",
    }
)

#: The force-field catalogue growth of spec py-pair-styles. C++ class
#: names verbatim (``cpu::PairMorse``, ``cpu::PairBuck``, ``cpu::PairBorn``,
#: ``cpu::PairYukawa``, ``cpu::PairWCA``, ``cpu::PairDpd``,
#: ``cpu::BondFene``, ``cpu::DihedralCharmm``, ``cpu::ImproperHarmonic``) —
#: including the capitalization: ``PairWCA`` and ``PairDpd`` are spelled the
#: way their headers spell them, not normalized to ``PairWca`` / ``PairDPD``.
_PAIR_STYLE_NAMES: tuple[str, ...] = (
    "PairMorse",
    "PairBuck",
    "PairBorn",
    "PairYukawa",
    "PairWCA",
    "PairDpd",
    "BondFene",
    "BondFeneExpand",
    "DihedralCharmm",
    "ImproperHarmonic",
)

#: Public Monte Carlo driver, convenience constructors, movers and event model.
_MC_NAMES: tuple[str, ...] = (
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
)

#: Molecular and periodic vibration exports.
_VIB_NAMES: tuple[str, ...] = (
    "Hessian",
    "HessianResult",
    "Phonon",
    "PhononResult",
    "PhononDispersion",
    "PhononDispersionResult",
)

#: The geometry-optimization growth of spec py-minimize-full: the two new
#: optimizers, the four variable-cell relaxers and the two cell-relax
#: criteria. C++ class names verbatim (``cpu::minimizer::*`` /
#: ``cpu::PressureConverged``), all unconditional.
_MINIMIZE_NEW_NAMES: tuple[str, ...] = (
    "CG",
    "FIRE",
    "IsotropicCellRelax",
    "AnisotropicCellRelax",
    "TriclinicCellRelax",
    "JointIsotropicRelax",
    "PressureConverged",
    "StressConverged",
)

_DEAD_PACKAGE_ATTRS: tuple[str, ...] = (
    "GeometryOptimizer",
    "Frame",
    "Block",
    "LJ",
    "HarmonicBond",
    "HarmonicAngle",
    "MultiHarmonicDihedral",
    "pw_scf",
)

_DEAD_CPP_ATTRS: tuple[str, ...] = (
    "LBFGSStep",
    "MinimizerPhase",
    "SCFConfig",
    "SpinType",
    "MeanFieldType",
    "XCType",
    "scf_gradient",
    "build_integrals_sto3g",
    "pw_scf",
)


# ── Fixtures ────────────────────────────────────────────────────────


@pytest.fixture
def canonical_lj_md() -> "av.MD":
    """Canonical-name LJ MD via categorical setters (C++-aligned)."""
    cutoff = 8.5
    sim = av.MD()
    sim.set_integrator(av.VelocityVerlet(0.001))
    sim.set_observer(av.InitVelocity(10.0, 42))
    sim.set_neighbor(av.NeighborList(cutoff))
    sim.set_evaluator(av.PairLJCut(0.0104, 3.4, cutoff))
    return sim


@pytest.fixture
def silicon_frame() -> "molpy.Frame":
    """Tiny 2-atom Si molpy.Frame in a cubic cell (type = Z = 14)."""
    a = 5.43  # Si lattice constant [A]
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("x", np.array([0.0, a / 4.0], dtype=np.float64))
    atoms.insert("y", np.array([0.0, a / 4.0], dtype=np.float64))
    atoms.insert("z", np.array([0.0, a / 4.0], dtype=np.float64))
    atoms.insert("mass", np.full(2, 28.0855, dtype=np.float64))
    atoms.insert("atomic_number", np.full(2, 14, dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(a)
    return frame


# ── Canonical-name surface ──────────────────────────────────────────


class TestCanonicalSurface:
    @needs("ATV_BUILD_POTENTIALS")
    @pytest.mark.parametrize("name", _CANONICAL_NEW_NAMES)
    def test_canonical_component_present(self, name: str) -> None:
        """Each canonical LAMMPS-style component name is exported."""
        assert hasattr(av, name), f"canonical component atomiverse.{name} is missing"

    def test_public_names_are_the_honest_surface(self) -> None:
        """The public candidate list is fixed; availability filters __all__."""
        assert len(_CANONICAL_ALL) == 180
        assert set(av._PUBLIC) == set(_CANONICAL_ALL)

    def test_all_is_the_carried_subset(self) -> None:
        """``__all__`` keeps exactly the public names this extension carries."""
        carried = {n for n in _CANONICAL_ALL if hasattr(av, n)}
        assert set(av.__all__) == carried

    def test_star_import_works_on_this_build(self) -> None:
        """``from atomiverse import *`` binds every name in ``__all__``."""
        namespace: dict = {}
        exec("from atomiverse import *", namespace)
        assert set(av.__all__) <= set(namespace)


# ── MD LJ smoke on canonical names ──────────────────────────────────


@needs("ATV_BUILD_MD")
class TestCanonicalMDSmoke:
    def test_positions_change(
        self, argon_frame: "molpy.Frame", canonical_lj_md: "av.MD"
    ) -> None:
        """10 canonical-name LJ steps move the Ar atoms."""
        x_before = np.asarray(argon_frame["atoms"]["x"]).copy()
        canonical_lj_md.run(argon_frame, 10)
        x_after = np.asarray(argon_frame["atoms"]["x"])
        assert not np.allclose(x_before, x_after), (
            "positions should evolve over 10 MD steps"
        )

    def test_energy_finite(
        self, argon_frame: "molpy.Frame", canonical_lj_md: "av.MD"
    ) -> None:
        """Total energy is exact typed meta, with no result block."""
        canonical_lj_md.run(argon_frame, 10)
        assert "scalars" not in argon_frame.keys()
        assert "stress" not in argon_frame.keys()
        energy = argon_frame.meta["energy"]
        assert isinstance(energy, float)
        assert np.isfinite(energy)

    def test_kinetic_positive(
        self, argon_frame: "molpy.Frame", canonical_lj_md: "av.MD"
    ) -> None:
        """InitVelocity(10 K, seed 42) yields kinetic energy > 0."""
        canonical_lj_md.run(argon_frame, 10)
        kinetic = float(argon_frame.meta["kinetic"])
        assert np.isfinite(kinetic)
        assert kinetic > 0.0


# ── Dead surface fails loud ─────────────────────────────────────────


class TestDeadSurfaceFailsLoud:
    def test_optimizer_module_gone(self) -> None:
        """atomiverse.optimizer must not exist at all."""
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("atomiverse.optimizer")

    @pytest.mark.parametrize("name", _DEAD_PACKAGE_ATTRS)
    def test_dead_package_attribute_raises(self, name: str) -> None:
        """Legacy / never-working package attributes raise AttributeError."""
        with pytest.raises(AttributeError):
            getattr(av, name)

    @pytest.mark.parametrize("name", _DEAD_CPP_ATTRS)
    def test_dead_extension_symbol_absent(self, name: str) -> None:
        """The compiled extension binds none of the dead SCF/legacy optimizer
        symbols the old facade pretended to call."""
        assert not hasattr(_cpp, name)


# ── PW gate ─────────────────────────────────────────────────────────


class TestPWSurface:
    @pytest.mark.skipif(not _HAS_PW, reason="extension built without ATV_BUILD_PW")
    def test_explicit_solver_gth_smoke(self, silicon_frame: "molpy.Frame") -> None:
        """The analytic in-tree GTH path runs from Python and returns a
        finite energy [Ry] — 'runs, underconverged' contract at ecut 8 Ry
        and one k-point, no new reference values."""
        from atomiverse.pw import GthPseudopotential

        # Si, in-tree analytic GTH; no file
        pw = av.PW(
            potentials=[GthPseudopotential(14, "GTH-PBE-q4")], ecut_ry=8.0, k_mesh=1
        )
        pw.max_iter = 5
        pw.build(silicon_frame)
        result = pw.run(silicon_frame)
        assert result.iterations >= 1
        assert isinstance(result.energy, float)
        assert np.isfinite(result.energy)

    @pytest.mark.skipif(not _HAS_PW, reason="extension built without ATV_BUILD_PW")
    def test_no_pseudopotential_raises(self) -> None:
        """A plane-wave run has no default pseudopotential: `potentials` is a
        required keyword, so omitting it fails loud at construction instead
        of running a bare valence-charge potential that no cutoff
        converges."""
        with pytest.raises(TypeError):
            av.PW(ecut_ry=8.0, k_mesh=1)

    @pytest.mark.skipif(_HAS_PW, reason="extension built with ATV_BUILD_PW")
    @pytest.mark.parametrize("name", ("PW", "PWResult"))
    def test_pw_types_absent_without_backend(self, name: str) -> None:
        """A PW-disabled wheel exports no pretend plane-wave object types."""
        assert not hasattr(av, name)
        assert not hasattr(_cpp, name)

    def test_functional_entry_deleted(self) -> None:
        """The old transient solve function is absent from Python and C++."""
        assert not hasattr(av, "pw_scf")
        assert not hasattr(_cpp, "pw_scf")

    @pytest.mark.skipif(not _HAS_PW, reason="extension built without ATV_BUILD_PW")
    def test_functional_entry_not_in_pw_module(self) -> None:
        """``atomiverse.pw`` carries the method types and no solve function."""
        assert not hasattr(importlib.import_module("atomiverse.pw"), "pw_scf")


# ── Gaussian SCF gate (spec py-scf-single-point) ────────────────────


class TestScfSurface:
    """The concrete methods are the surface — never a bag.

    Same capability contract as every product module: reachable by both
    spellings on an ``ATV_BUILD_HF=ON`` extension, a flag-naming
    ``AttributeError`` otherwise.
    """

    @pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
    @pytest.mark.parametrize("name", _SCF_METHODS)
    def test_scf_method_is_identity_reexport(self, name: str) -> None:
        """``av.RHF`` IS ``atomiverse.scf.RHF`` (one object, two spellings)."""
        scf = importlib.import_module("atomiverse.scf")
        assert getattr(av, name) is getattr(scf, name)

    @pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
    def test_scf_module_exports_methods_and_backend_queries(self) -> None:
        """SCF exports the carried methods and their documented backend queries."""
        scf = importlib.import_module("atomiverse.scf")
        expected = {*_SCF_METHODS, "backend_info", "RESPCharges"}
        if _HAS_CUDA_HF:
            expected.update(
                (*_CUDA_SCF_METHODS, "cuda_backend_info", "cuda_synchronize")
            )
        assert set(scf.__all__) == expected

    @pytest.mark.skipif(_HAS_HF, reason="extension built with ATV_BUILD_HF")
    @pytest.mark.parametrize("name", _SCF_METHODS)
    def test_scf_method_absent_names_the_build_flag(self, name: str) -> None:
        """Without the backend the name fails loud and says which flag to
        turn on — no pretend mean-field method."""
        with pytest.raises(AttributeError, match="ATV_BUILD_HF"):
            getattr(av, name)
        assert not hasattr(_cpp, name)

    @pytest.mark.parametrize("name", _SCF_METHODS)
    def test_scf_method_in_all_follows_capability(self, name: str) -> None:
        """The public candidate resolves and joins __all__ when HF is carried."""
        assert (name in av.__all__) is _HAS_HF

    @pytest.mark.parametrize("name", _CUDA_SCF_METHODS)
    def test_cuda_scf_method_in_all_follows_capability(self, name: str) -> None:
        """CUDA methods are public only on builds carrying CUDA HF."""
        assert (name in av.__all__) is _HAS_CUDA_HF
        if _HAS_CUDA_HF:
            scf = importlib.import_module("atomiverse.scf")
            assert getattr(av, name) is getattr(scf, name) is getattr(_cpp, name)

    def test_no_scf_facade_name(self) -> None:
        """There is no ``SCF`` facade / solver bag on either surface — the
        public API is the concrete method (docs/developer/project-contract.md: no `SCFSolver`)."""
        assert not hasattr(av, "SCF")
        assert not hasattr(_cpp, "SCF")


# ── Electrostatics surface (spec py-coulomb-pme) ────────────────────


@needs("ATV_BUILD_POTENTIALS")
class TestCoulombSurface:
    """``CoulCut`` / ``CoulLong`` are unconditional; only the reciprocal
    solver is compile-optional."""

    def test_pair_coul_cut_is_identity_reexport(self) -> None:
        """``av.PairCoulCut`` IS ``potentials.pair.CoulCut``."""
        from atomiverse.potentials.pair import CoulCut

        assert av.PairCoulCut is CoulCut
        assert av.PairGaussianCoul is av.potentials.pair.GaussianCoul
        assert av.PairCoulDSF is av.potentials.pair.CoulDSF
        assert av.PairCoulWolf is av.potentials.pair.CoulWolf

    def test_coul_long_is_identity_reexport(self) -> None:
        """``av.CoulLong`` IS ``longrange.CoulLong``."""
        from atomiverse.longrange import CoulLong

        assert av.CoulLong is CoulLong

    def test_longrange_module_exports_track_the_build(self) -> None:
        """``atomiverse.longrange`` always exports ``CoulLong``;
        ``KSpacePME`` appears iff it was compiled."""
        longrange = importlib.import_module("atomiverse.longrange")
        assert "CoulLong" in longrange.__all__
        assert ("KSpacePME" in longrange.__all__) is _HAS_KSPACE


# ── Recorder surface (spec py-recorder-xyz) ─────────────────────────


@needs("ATV_BUILD_MD")
class TestRecorderSurface:
    """``Thermo`` and ``XYZ`` are bound with the MD driver, so they are
    present on every extension that carries ``md``.
    """

    def test_xyz_is_identity_reexport(self) -> None:
        """``av.XYZ`` IS ``recorder.XYZ``."""
        from atomiverse.recorder import XYZ

        assert av.XYZ is XYZ

    def test_recorder_module_exports_xyz(self) -> None:
        """``atomiverse.recorder`` publishes both recorders."""
        recorder = importlib.import_module("atomiverse.recorder")
        assert "Thermo" in recorder.__all__
        assert "XYZ" in recorder.__all__


# ── Monte Carlo surface (spec py-mc) ────────────────────────────────


@needs("ATV_BUILD_MC")
class TestMonteCarloSurface:
    """The three MC presets and their movers are unconditional names.

    Same contract as the recorder surface, not the PW one: ``ATV_BUILD_MC``
    defaults ON and the wheel never turns it off, so there is no capability
    probe and no build-flag ``AttributeError`` path to test.

    Caveat, deliberately not asserted here: a staged CLI install selects its
    modules explicitly (``python -m atomiverse config md`` sets
    ``ATV_BUILD_MC=OFF``), and on such an extension these names surface a
    bare ``AttributeError`` rather than the flag-naming message ``PW`` /
    ``RHF`` / ``KSpacePME`` get.
    """

    @pytest.mark.parametrize("name", _MC_NAMES)
    def test_mc_name_is_identity_reexport(self, name: str) -> None:
        """``av.<Name>`` IS ``atomiverse.montecarlo.<Name>``."""
        montecarlo = importlib.import_module("atomiverse.montecarlo")
        assert getattr(av, name) is getattr(montecarlo, name)

    def test_montecarlo_module_exports_the_public_names(self) -> None:
        """``atomiverse.montecarlo.__all__`` is exactly the presets +
        movers — no policy classes, no transaction bag."""
        montecarlo = importlib.import_module("atomiverse.montecarlo")
        assert set(montecarlo.__all__) == set(_MC_NAMES)

    @pytest.mark.parametrize("name", _MC_NAMES)
    def test_mc_name_is_in_all(self, name: str) -> None:
        """Unconditional names belong in the static ``__all__``."""
        assert name in av.__all__


# ── Vibration surface (spec py-vib) ─────────────────────────────────


@needs("ATV_BUILD_VIB")
class TestVibrationSurface:
    """Molecular and crystal vibration names are unconditional.

    Same contract as the Monte Carlo surface, not the PW one:
    ``ATV_BUILD_VIB`` defaults ON (``cmake/AtvProductModules.cmake:27``)
    and the wheel never turns it off, so there is no capability probe here.
    A staged CLI install that leaves ``vib`` out is the same caveat the MC
    block documents.
    """

    @pytest.mark.parametrize("name", _VIB_NAMES)
    def test_vib_name_is_identity_reexport(self, name: str) -> None:
        """``av.<Name>`` IS ``atomiverse.vibration.<Name>``."""
        vibration = importlib.import_module("atomiverse.vibration")
        assert getattr(av, name) is getattr(vibration, name)

    def test_vibration_module_exports_the_public_names(self) -> None:
        """``atomiverse.vibration.__all__`` is exactly the drivers and their
        result types — no workspace, no component chain, no config bag."""
        vibration = importlib.import_module("atomiverse.vibration")
        assert set(vibration.__all__) == set(_VIB_NAMES)

    @pytest.mark.parametrize("name", _VIB_NAMES)
    def test_vib_name_is_in_all(self, name: str) -> None:
        """Unconditional names belong in the static ``__all__``."""
        assert name in av.__all__


# ── Minimize surface growth (spec py-minimize-full) ─────────────────


@needs("ATV_BUILD_MINIMIZER")
class TestMinimizerSurface:
    """The two extra optimizers, four cell relaxers and two criteria.

    Same contract as the Monte Carlo / vibration surfaces, not the PW one:
    ``ATV_BUILD_MINIMIZER`` defaults ON
    (``cmake/AtvProductModules.cmake:26``) and the wheel never turns it
    off, so there is no capability probe here. Class names are the C++
    ones verbatim — ``CG`` and ``FIRE`` are ``cpu::minimizer::CG`` /
    ``FIRE``, and the criteria are ``cpu::PressureConverged`` /
    ``cpu::StressConverged``.
    """

    @pytest.mark.parametrize("name", _MINIMIZE_NEW_NAMES)
    def test_minimize_name_is_identity_reexport(self, name: str) -> None:
        """``av.<Name>`` IS ``atomiverse.minimizer.<Name>``."""
        minimizer = importlib.import_module("atomiverse.minimizer")
        assert getattr(av, name) is getattr(minimizer, name)

    @pytest.mark.parametrize("name", _MINIMIZE_NEW_NAMES)
    def test_minimize_name_is_in_all(self, name: str) -> None:
        """Unconditional names belong in the static ``__all__``."""
        assert name in av.__all__


# ── Force-field catalogue growth (spec py-pair-styles) ──────────────


@needs("ATV_BUILD_POTENTIALS")
class TestPairStyleSurface:
    """The six pair styles and four bonded styles are static names.

    No capability probe and no build-flag ``AttributeError`` path: a
    real-space style is part of ``ATV_BUILD_POTENTIALS``
    (``cmake/AtvProductModules.cmake:30``, ON by default) together with
    ``PairLJCut`` / ``BondHarmonic``, which are already unconditional
    here. Their deep spellings are pinned row by row in
    test_namespaces.py; this class only guards the top-level surface
    list.
    """

    @pytest.mark.parametrize("name", _PAIR_STYLE_NAMES)
    def test_pair_style_name_is_in_all(self, name: str) -> None:
        """Unconditional names belong in the static ``__all__``."""
        assert name in av.__all__

    @pytest.mark.parametrize("name", _PAIR_STYLE_NAMES)
    def test_pair_style_is_bound_by_the_extension(self, name: str) -> None:
        """The compiled extension carries the C++-spelled class itself —
        a Python-level alias of an already-bound style would satisfy
        ``__all__`` while binding no new physics."""
        assert hasattr(_cpp, name)


# ── KSpace gate (mirrors the PW capability contract) ────────────────


class TestKSpaceSurface:
    @pytest.mark.skipif(
        not _HAS_KSPACE, reason="extension built without ATV_BUILD_KSPACE"
    )
    def test_kspace_pme_reachable(self) -> None:
        """A KSPACE-enabled wheel resolves the reciprocal solver by both
        spellings, as one object."""
        from atomiverse.longrange import KSpacePME

        assert av.KSpacePME is KSpacePME

    @pytest.mark.skipif(_HAS_KSPACE, reason="extension built with ATV_BUILD_KSPACE")
    def test_kspace_pme_absent_names_the_build_flag(self) -> None:
        """Without the backend the name fails loud and says which flag to
        turn on — no pretend reciprocal solver."""
        with pytest.raises(AttributeError, match="ATV_BUILD_KSPACE"):
            getattr(av, "KSpacePME")
        assert not hasattr(_cpp, "KSpacePME")

    def test_kspace_pme_is_never_in_all(self) -> None:
        """Compile-optional types stay out of the static ``__all__``."""
        assert "KSpacePME" not in av.__all__
