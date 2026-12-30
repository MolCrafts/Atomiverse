"""Gaussian SCF single-point Python surface tests (spec: py-scf-single-point).

Binds the concrete mean-field methods ``RHF`` / ``UHF`` / ``RKS`` / ``UKS``
as single-point evaluators over a ``molpy.Frame``: ``calc_energy(frame)`` writes the
total energy [eV] into ``frame.meta["energy"]``, ``calc_forces(frame)`` returns an
(N, 3) array [eV/Å] and writes ``fx``/``fy``/``fz`` back to the frame, and
``energy()`` / ``converged()`` / ``iterations()`` report the last run
(Hartree / flag / count). Parameters are **constructor arguments** — basis and
functional are strings, there is no Config bag and no factory.

Reference values are constants or tables in tests/data/reference.
No test runs PySCF or touches the network.

===================================  =========================================
Pinned quantity                      Source (hard-coded golden)
===================================  =========================================
E_RHF/STO-3G(H₂O) = −74.961754 Ha    LibreTexts §28.2; window 1e-3 Ha
E_UHF/6-31G*(N₂⁺) =                  PySCF 2.14.0, conv_tol 1e-12
  −108.365971102534 Ha
E_B3LYP/def2-SVP(H₂O) =              PySCF 2.14.0; window 1e-6 Ha
  −76.35814183099154 Ha
∂E/∂z(O) = −6.142775911808e-02       PySCF 2.14.0 analytic
  Ha/Bohr
===================================  =========================================

Sign convention (verified, not assumed): Atomiverse publishes **forces**
F = −∂E/∂R in eV/Å. The pinned oxygen
gradient of −6.142775911808e-02 Ha/Bohr is therefore a **positive** z force of
+3.158742374 eV/Å.

Unit factors are the ``core/units.h`` constants verbatim
(``kEvInHartree = 1/27.211386245988``, ``kAngstromInBohr =
1.8897261245650618``) so the conversions here are bit-comparable with the C++
regressions; the rounded 0.529177210544 Bohr radius is deliberately not used
(it differs from the pair above in the 8th significant digit).

Each SCF solve costs seconds, so a class shares **one** run through a
``scope="class"`` fixture. Those fixtures are ``@staticmethod`` on purpose: a
class-scoped fixture written as an instance method is deprecated in pytest
(``PytestRemovedIn10Warning``) because the instance it binds to is thrown away
before the tests run. Nothing here needs ``self`` — the run is handed to the
tests as a return value, never as an instance attribute.

Capability gate: the SCF methods exist only on an extension built with
``ATV_BUILD_HF=ON``, so the compute classes are guarded by ``_HAS_HF``; on
an extension without it ``atomiverse.scf`` does not import.
"""

from __future__ import annotations

import gc
import importlib
import math
from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from atomiverse._binding import _cpp, extension_available

_HAS_HF: bool = extension_available() and hasattr(_cpp, "RHF")

if _HAS_HF:
    from atomiverse.scf import RHF, RKS, ROKS, TDDFT, UHF, UKS, UKSTDA, UKSTDDFT, ExcitationChannel, ExcitedStatesResult
else:  # capability-gated wheel: names resolve to nothing, classes skip
    RHF = RKS = ROKS = UHF = UKS = UKSTDA = TDDFT = UKSTDDFT = None  # type: ignore[misc, assignment]


# ── Unit factors (core/units.h) ─────────────────────────────────────

_HARTREE_IN_EV: float = 27.211386245988  # units::kHartreeInEv
_ANGSTROM_IN_BOHR: float = 1.8897261245650618  # units::kAngstromInBohr
# units::kHartreePerBohrInEvPerAngstrom = 51.422067474673923
_HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM: float = _HARTREE_IN_EV * _ANGSTROM_IN_BOHR


# ── Hard-coded goldens + their stated windows ───────────────────────

# LibreTexts §28.2, PySCF-checked.
_E_RHF_H2O_STO3G_HA: float = -74.961754
_TOL_RHF_H2O_HA: float = 1.0e-3  # milli-Hartree window

# PySCF 2.14.0, conv_tol 1e-12.
_E_UHF_N2_CATION_HA: float = -108.365971102534
_TOL_UHF_N2_HA: float = 1.0e-4

# PySCF 2.14.0.
_E_RKS_B3LYP_H2O_DEF2SVP_HA: float = -76.35814183099154
_TOL_RKS_B3LYP_HA: float = 1.0e-6

# PySCF analytic dE/dz on
# oxygen [Ha/Bohr]; F = −∂E/∂R, so the force is positive along +z.
_GRAD_O_Z_HA_PER_BOHR: float = -6.142775911808e-02
_FORCE_O_Z_EV_PER_ANGSTROM: float = -_GRAD_O_Z_HA_PER_BOHR * _HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM
_TOL_FORCE_EV_PER_ANGSTROM: float = 1.0e-4  # numerical-force tolerance


# ── Geometries ──────────────────────────────────────────────────────

# R = 0.95 Å, ∠HOH = 104.5°.
_R_OH_ANGSTROM: float = 0.95
_HALF_HOH_RAD: float = 0.5 * 104.5 * math.pi / 180.0
_H_X: float = _R_OH_ANGSTROM * math.sin(_HALF_HOH_RAD)  # 0.7511550950566511
_H_Z: float = _R_OH_ANGSTROM * math.cos(_HALF_HOH_RAD)  # 0.5816064160327268

_BOX_ANGSTROM: float = 20.0  # gas-phase cell; does not enter the isolated SCF


def _make_frame(
    atomic_numbers: list[int],
    masses: list[float],
    xyz: list[tuple[float, float, float]],
) -> molpy.Frame:
    """Build a gas-phase molecular ``molpy.Frame`` in a 20 Å cubic cell.

    @param atomic_numbers: Nuclear charge Z per atom (the SCF species column).
    @param masses: Atomic masses [amu] per atom.
    @param xyz: Cartesian positions [Å] per atom.
    @return A ``molpy.Frame`` carrying the x/y/z/mass/atomic_number columns.
    """
    assert len(atomic_numbers) == len(masses) == len(xyz)
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("x", np.array([p[0] for p in xyz], dtype=np.float64))
    atoms.insert("y", np.array([p[1] for p in xyz], dtype=np.float64))
    atoms.insert("z", np.array([p[2] for p in xyz], dtype=np.float64))
    atoms.insert("mass", np.array(masses, dtype=np.float64))
    atoms.insert("atomic_number", np.array(atomic_numbers, dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(_BOX_ANGSTROM)
    return frame


def _h2o_libretexts_frame() -> molpy.Frame:
    """Water at R(O–H) = 0.95 Å / ∠HOH = 104.5° (LibreTexts pin geometry)."""
    return _make_frame(
        [8, 1, 1],
        [15.999, 1.008, 1.008],
        [(0.0, 0.0, 0.0), (_H_X, 0.0, _H_Z), (-_H_X, 0.0, _H_Z)],
    )


def _h2o_pyscf_frame(waters: int = 1) -> molpy.Frame:
    """Repeat the reference water geometry every 4 Å along x."""
    return _make_frame(
        [8, 1, 1] * waters,
        [15.999, 1.008, 1.008] * waters,
        [(4.0 * w, y, z) for w in range(waters) for y, z in [(0.0, 0.1173), (0.7572, -0.4692), (-0.7572, -0.4692)]],
    )


def _n2_frame() -> molpy.Frame:
    """N₂ at the experimental bond length 1.0977 Å (n2_ionization geometry)."""
    return _make_frame([7, 7], [14.007, 14.007], [(0.0, 0.0, 0.0), (0.0, 0.0, 1.0977)])


def _hi_frame() -> molpy.Frame:
    return _make_frame([53, 1], [126.90, 1.008], [(0, 0, 0), (0, 0, 1.61)])


def _th4_frame() -> molpy.Frame:
    return _make_frame([90], [232.04], [(0, 0, 0)])


def _o2_frame() -> molpy.Frame:
    """O₂ at 1.2075 Å — the triplet ground state, an open-shell UKS smoke."""
    return _make_frame([8, 8], [15.999, 15.999], [(0.0, 0.0, 0.0), (0.0, 0.0, 1.2075)])


@pytest.fixture
def n2_frame() -> molpy.Frame:
    return _n2_frame()


# PySCF 2.15.1, LibXC 7.2.2, neutral singlets at the geometries below
# (Å × 1.8897261245650618). Psi4 v1.9.1 def2-msvp.gbs, spherical,
# def2-ECP for iodine. eigvalsh(int1e_ovlp_sph) concatenated in case order.
# RKS PBE,PBE with exact J, 1e guess, level 3 grid, small_rho_cutoff=0,
# conv_tol=1e-11, conv_tol_grad=1e-8. Energies are kernel() in Hartree.
@pytest.mark.parametrize(
    "geometry, electrons, start, nao, energy",
    [
        pytest.param(_h2o_pyscf_frame, 10, 0, 19, -76.3137755729656, id="water"),
        pytest.param(_n2_frame, 14, 19, 30, -109.39426552338834, id="N2"),
        pytest.param(
            lambda: _make_frame([30, 1, 1], [65.38, 1, 1], [(0, 0, 0), (0, 0, -1.53), (0, 0, 1.53)]),
            32,
            49,
            35,
            -1780.0072554379317,
            id="ZnH2",
        ),
        pytest.param(
            lambda: _make_frame([53, 1], [126.90, 1.008], [(0, 0, 0), (0, 0, 1.609)]),
            26,
            84,
            28,
            -298.27509408015345,
            id="HI",
        ),
    ],
)
@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestDef2Msvp:
    def test_initial_density_overlap(self, geometry, electrons, start, nao, energy):
        method = atv.scf.UHF("def2-mSVP", electrons // 2, electrons // 2)
        method.set_init_guess("hcore")
        _, _, overlap = method.initial_density(geometry(), with_overlap=True)
        assert overlap.shape == (nao, nao)
        reference = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/def2_msvp_overlap.npy")
        np.testing.assert_allclose(np.linalg.eigvalsh(overlap), reference[start : start + nao], atol=1e-10, rtol=0)

    def test_calc_energy(self, geometry, electrons, start, nao, energy):
        method = atv.scf.RKS("def2-mSVP", "PBE", tol=1e-11, max_iter=200)
        method.set_init_guess("hcore")
        method.set_grid("Fine")
        method.set_convergence(1e-11, residual=1e-8)
        result = method.calc_energy(geometry())
        assert method.converged()
        assert method.electron_count == electrons
        assert result.energy_ha == pytest.approx(energy, abs=1e-8, rel=0)


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
def test_def2_msvp_rejects_cerium():
    frame = _make_frame([58], [140.116], [(0, 0, 0)])
    with pytest.raises(RuntimeError, match=r"def2-mSVP.*Z=58"):
        atv.scf.RKS("def2-mSVP", "PBE").calc_energy(frame)


# ── RHF: the flagship STO-3G water pin ──────────────────────────────


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestRHF:
    @pytest.mark.parametrize(
        "basis,guess,trace,first",
        [
            ("def2-SVP", "minao", 9.986265399988271, -75.78183002201314),
            ("def2-SVP", "hcore", 10.0, -68.93128306796918),
            ("6-31G*", "minao", 9.985117246363721, -75.83775714880967),
            ("6-31G*", "hcore", 10.0, -68.91137186556793),
        ],
    )
    def test_initial_density_and_first_energy(self, basis, guess, trace, first):
        """PySCF 2.15.1 RHF get_init_guess and energy_tot(dm0), neutral water in Å."""
        frame = _make_frame([8, 1, 1], [16, 1, 1], [(0, 0, 0.117), (0, 0.757, -0.468), (0, -0.757, -0.468)])
        method = atv.scf.RHF(basis, max_iter=1)
        assert method.init_guess == "minao"
        method.set_init_guess(guess)
        method.set_damping(0.0)
        density, metric = method.initial_density(frame, with_overlap=True)
        assert np.trace(density @ metric) == pytest.approx(trace, abs=1e-9, rel=0)
        np.testing.assert_allclose(density.T, density, atol=1e-14, rtol=0)
        assert not np.shares_memory(density, metric)
        method.calc_energy(frame)
        assert method.energy() == pytest.approx(first, abs=1e-9, rel=0)
        assert method.iterations() == 1

    def test_initial_density_isolated_from_history_and_frame_units(self):
        method = atv.scf.RHF("def2-SVP")
        frame = _make_frame([1, 1], [1, 1], [(0, 0, 0), (0, 0, 0.74)])
        seed = method.initial_density(frame)
        method.calc_energy(frame)
        assert method.converged()
        energy, cycles = method.energy(), method.iterations()
        nano = _make_frame([1, 1], [1, 1], [(0, 0, 0), (0, 0, 0.074)])
        nano.meta["units_style"] = "nano"
        copy = method.initial_density(nano)
        np.testing.assert_allclose(copy, seed, atol=1e-12, rtol=0)
        copy.fill(0)
        np.testing.assert_array_equal(method.initial_density(frame), seed)
        np.testing.assert_array_equal(np.asarray(nano["atoms"]["z"]), [0, 0.074])
        assert nano.meta["units_style"] == "nano"
        assert (method.energy(), method.iterations()) == (energy, cycles)

    # PySCF 2.15.1, point nuclei, Cartesian STO-3G, spin 0, no symmetry.
    # X at the origin, H coordinates in Å. RHF.kernel() [Ha] and
    # -nuc_grad_method().kernel() [Ha/bohr]. 1e guess, DIIS(8) from cycle 1,
    # no damping, conv_tol=1e-11, conv_tol_grad=1e-8, conv_check=False,
    # max_cycle=200, max_memory=4000 MB, one thread.
    @pytest.mark.parametrize(
        "z,mass,charge,hydrogens,energy,forces",
        [
            pytest.param(
                9,
                18.998,
                0,
                [(0.21, -0.13, 0.91)],
                -98.57263857685983,
                [
                    (-0.0039720998016, 0.0024589189248, -0.0172124324736),
                    (0.0039720998016, -0.0024589189248, 0.0172124324736),
                ],
                id="F",
            ),
            pytest.param(
                10,
                20.18,
                1,
                [(0.19, 0.12, 0.98)],
                -126.79440193875455,
                [
                    (0.0032901409636, 0.0020779837665, 0.0169702007597),
                    (-0.0032901409636, -0.0020779837665, -0.0169702007597),
                ],
                id="Ne",
            ),
            pytest.param(
                11,
                22.99,
                0,
                [(0.31, -0.22, 1.85)],
                -160.3020468756247,
                [
                    (0.0090042070319, -0.0063900824097, 0.0537347838998),
                    (-0.0090042070319, 0.0063900824097, -0.0537347838998),
                ],
                id="Na",
            ),
            pytest.param(
                12,
                24.305,
                0,
                [(0.16, 0.1, 1.73), (-0.16, -0.1, -1.73)],
                -198.19218975442791,
                [
                    (-0.0, -0.0, -0.0),
                    (-0.0060377344933, -0.0037735840583, -0.0652830042088),
                    (0.0060377344933, 0.0037735840583, 0.0652830042088),
                ],
                id="Mg",
            ),
            pytest.param(
                13,
                26.982,
                0,
                [(1.58, 0.0, 0.0), (-0.79, 1.37, 0.0), (-0.79, -1.37, 0.0)],
                -240.7142175479924,
                [
                    (-0.0003836096221, 0.0, 0.0),
                    (-0.0448278628333, 0.0, 0.0),
                    (0.0226057362277, -0.0393220789239, 0.0),
                    (0.0226057362277, 0.0393220789239, -0.0),
                ],
                id="Al",
            ),
            pytest.param(
                14,
                28.085,
                0,
                [(0.86, 0.86, 0.86), (0.86, -0.86, -0.86), (-0.86, 0.86, -0.86), (-0.86, -0.86, 0.86)],
                -287.9077840111649,
                [
                    (0.0, -0.0, 0.0),
                    (-0.0204159267297, -0.0204159267297, -0.0204159267297),
                    (-0.0204159267297, 0.0204159267297, 0.0204159267297),
                    (0.0204159267297, -0.0204159267297, 0.0204159267297),
                    (0.0204159267297, 0.0204159267297, -0.0204159267297),
                ],
                id="Si",
            ),
            pytest.param(
                15,
                30.974,
                0,
                [(1.4, 0.0, -0.33), (-0.15, 1.39, -0.33), (-0.22, -0.27, 1.37)],
                -338.60339893226967,
                [
                    (-0.0001993276964, -0.0036628868001, -0.0618644421113),
                    (-0.0293591663265, -0.0016685357979, 0.036166879866),
                    (0.0015198562265, -0.0278424544373, 0.0374248086049),
                    (0.0280386377964, 0.0331738770353, -0.0117272463596),
                ],
                id="P",
            ),
            pytest.param(
                16,
                32.06,
                0,
                [(1.33, 0.0, 0.13), (-0.17, 1.32, -0.08)],
                -394.3103934896644,
                [
                    (-0.004691497425, -0.0079138101655, -7.85638877e-05),
                    (-0.0059978106571, 0.0103034922777, -0.0010810029094),
                    (0.0106893080821, -0.0023896821122, 0.0011595667971),
                ],
                id="S",
            ),
            pytest.param(
                17,
                35.453,
                0,
                [(0.27, -0.19, 1.26)],
                -455.1359223008671,
                [
                    (-0.00183045748, 0.0012880997081, -0.0085421349065),
                    (0.00183045748, -0.0012880997081, 0.0085421349065),
                ],
                id="Cl",
            ),
            pytest.param(
                18,
                39.948,
                1,
                [(0.2, 0.14, 1.3)],
                -521.3831750883899,
                [
                    (-0.0024138981785, -0.0016897287249, -0.0156903381601),
                    (0.0024138981785, 0.0016897287249, 0.0156903381601),
                ],
                id="Ar",
            ),
        ],
    )
    @pytest.mark.parametrize("action", ["calc_energy", "calc_forces"])
    def test_sto3g_hydrides(self, z, mass, charge, hydrogens, energy, forces, action):
        n = len(hydrogens)
        frame = _make_frame([z] + [1] * n, [mass] + [1.008] * n, [(0.0, 0.0, 0.0), *hydrogens])
        method = atv.scf.RHF("STO-3G", charge=charge, tol=1e-11, max_iter=200)
        method.set_convergence(1e-11, residual=1e-8)
        method.set_init_guess("hcore")
        method.set_diis(8, start=1)
        method.set_damping(0)
        if action == "calc_energy":
            result = method.calc_energy(frame)
            assert result.energy_ha == pytest.approx(energy, abs=1e-8, rel=0)
        else:
            actual = method.calc_forces(frame)
            np.testing.assert_allclose(actual / _HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM, forces, atol=1e-6, rtol=0)
            written = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
            np.testing.assert_array_equal(written, actual)
        assert method.converged()
        assert frame.meta["energy"] / _HARTREE_IN_EV == pytest.approx(energy, abs=1e-8, rel=0)

    @pytest.mark.parametrize("basis", ["def2-TZVPPD", "def2-TZVPPD-Cartesian"])
    def test_basis_round_trip(self, basis: str) -> None:
        from atomiverse import scf

        assert RHF(basis=basis).basis == basis
        if hasattr(scf, "CudaRHF"):
            assert scf.CudaRHF(basis=basis).basis == basis

    @pytest.fixture(scope="class")
    @staticmethod
    def rhf_h2o() -> tuple[molpy.Frame, RHF]:
        """One RHF/STO-3G water single point, shared read-only below.

        Constructor arguments only (iron law 3): ``RHF(basis="STO-3G")``
        carries the documented defaults — charge 0, tol 1e-9 Ha, 100
        iterations.
        """
        frame = _h2o_libretexts_frame()
        method = RHF(basis="STO-3G")
        method.calc_energy(frame)
        return frame, method

    def test_converged(self, rhf_h2o: tuple[molpy.Frame, RHF]) -> None:
        """The SCF loop reports convergence (no silent non-stationary read)."""
        _, method = rhf_h2o
        assert method.converged() is True

    def test_calc_energy_returns_the_result(self) -> None:
        frame, method = _h2o_pyscf_frame(), RHF("STO-3G")
        result = method.calc_energy(frame)
        assert isinstance(result, atv.scf.EnergyResult)
        assert result.energy_ha == method.energy()
        assert (result.converged, result.iterations) == (True, method.iterations())

    def test_iterations_positive(self, rhf_h2o: tuple[molpy.Frame, RHF]) -> None:
        """``iterations()`` reports the loop count of the last run."""
        _, method = rhf_h2o
        assert method.iterations() > 0

    def test_frame_meta_energy_matches_libretexts_pin(self, rhf_h2o: tuple[molpy.Frame, RHF]) -> None:
        """``calc_energy()`` writes the total energy [eV] to ``frame.meta["energy"]``;
        converted to Hartree it reproduces the −74.961754 Ha pin
        within its 1e-3 Ha window."""
        frame, _ = rhf_h2o
        energy_ev = frame.meta["energy"]
        assert isinstance(energy_ev, float)
        assert np.isfinite(energy_ev)
        energy_ha = energy_ev / _HARTREE_IN_EV
        assert energy_ha == pytest.approx(_E_RHF_H2O_STO3G_HA, abs=_TOL_RHF_H2O_HA)

    def test_energy_accessor_is_hartree(self, rhf_h2o: tuple[molpy.Frame, RHF]) -> None:
        """``energy()`` is the same total energy in **Hartree** (the C++
        ``MeanFieldMethod::energy()`` currency), not eV."""
        _, method = rhf_h2o
        assert method.energy() == pytest.approx(_E_RHF_H2O_STO3G_HA, abs=_TOL_RHF_H2O_HA)

    def test_no_result_blocks_on_frame(self, rhf_h2o: tuple[molpy.Frame, RHF]) -> None:
        """Global results ride typed meta — no invented result block."""
        frame, _ = rhf_h2o
        assert "scalars" not in frame
        assert "stress" not in frame


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestMulliken:
    def test_ground_state_arrays(self):
        oh = _make_frame([8, 1], [15.999, 1.008], [(0, 0, 0), (0, 0, 0.96966)])
        for mf, frame, spin in (
            (RHF("STO-3G"), _h2o_pyscf_frame(), 0),
            (UHF("STO-3G", 5, 4), oh, 1),
        ):
            mf.calc_energy(frame)
            q, m = mf.mulliken()
            assert not np.shares_memory(q, m)
            for values, again, total in zip((q, m), mf.mulliken(), (0, spin), strict=True):
                assert values.shape == (3 if spin == 0 else 2,)
                assert values.dtype == np.float64
                assert abs(values.sum() - total) < 1e-8
                np.testing.assert_array_equal(values, again)
                assert not np.shares_memory(values, again)
            if not spin:
                assert (m == 0).all()

    def test_latest_solve_required(self):
        mf = RHF("STO-3G")
        with pytest.raises(RuntimeError, match="converged"):
            mf.mulliken()
        mf.calc_forces(_h2o_pyscf_frame())
        assert mf.mulliken()[0].shape == (3,)
        mf.calc_energy(_n2_frame())
        assert mf.mulliken()[0].shape == (2,)
        with pytest.raises(RuntimeError, match=r"molpy\.Frame"):
            mf.calc_energy(object())
        with pytest.raises(RuntimeError, match="converged"):
            mf.mulliken()

    def test_nonconvergence(self):
        mf = UHF("STO-3G", 9, 7, max_iter=1)
        mf.calc_energy(_o2_frame())
        assert not mf.converged()
        with pytest.raises(RuntimeError, match="converged"):
            mf.mulliken()


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestLowdin:
    # PySCF 2.15.1 ordinary Löwdin pins.
    @pytest.mark.parametrize(
        "basis, charge, spin",
        [
            ("STO-3G", [-0.253021726353, 0.126510863177, 0.126510863177], [0, 0, 0]),
            ("6-31G", [-0.581565406663, 0.290782703331, 0.290782703331], [0, 0, 0]),
            ("6-31G*", [-0.728401533746, 0.364200766873, 0.364200766873], [0, 0, 0]),
            ("6-31+G*", [-0.840765782204, 0.420382891102, 0.420382891102], [0, 0, 0]),
            ("STO-3G", [-0.109597147227, 0.109597147227], [1.055914870210, -0.055914870210]),
        ],
        ids=["water-minimal", "water-split", "water-polarized", "water-diffuse", "OH"],
    )
    def test_populations(self, basis, charge, spin):
        if sum(spin):
            frame = _make_frame([8, 1], [15.999, 1.008], [(0, 0, 0), (0, 0, 0.96966)])
            solver = UHF(basis, 5, 4, tol=1e-12, max_iter=200)
        else:
            frame = _h2o_pyscf_frame()
            solver = RHF(basis, tol=1e-12, max_iter=200)
        solver.set_convergence(solver.tol, residual=1e-12)
        solver.calc_energy(frame)
        assert solver.converged()
        energy = frame.meta["energy"]
        atoms = frame["atoms"]
        before = {key: np.array(atoms[key], copy=True) for key in atoms}
        for observe, expected, total in (
            (solver.lowdin_charge, charge, 0),
            (solver.lowdin_spin, spin, sum(spin)),
        ):
            values = observe(frame)
            assert values.shape == (len(expected),)
            assert values.dtype == np.float64
            assert np.isfinite(values).all()
            np.testing.assert_allclose(values, expected, atol=1e-6, rtol=0)
            assert abs(values.sum() - total) <= 1e-10
            if not any(expected):
                assert (values == 0).all()
            again = observe(frame)
            np.testing.assert_array_equal(values, again)
            assert not np.shares_memory(values, again)
        assert frame.meta["energy"] == energy
        assert set(frame["atoms"].keys()) == set(before)
        for key, column in before.items():
            np.testing.assert_array_equal(frame["atoms"][key], column)

    def test_metric_follows_latest_geometry(self):
        solver = RHF("STO-3G", tol=1e-12)
        solver.set_convergence(solver.tol, residual=1e-12)
        solver.calc_energy(_h2o_pyscf_frame())
        solver.lowdin_spin(_h2o_pyscf_frame())
        frame = _h2o_libretexts_frame()
        solver.calc_energy(frame)
        fresh = RHF("STO-3G", tol=1e-12)
        fresh.set_convergence(fresh.tol, residual=1e-12)
        fresh.calc_energy(frame)
        np.testing.assert_allclose(solver.lowdin_charge(frame), fresh.lowdin_charge(frame), atol=1e-10, rtol=0)

    def test_ecp_charge_uses_retained_solve(self):
        frame = _make_frame([79, 1], [196.97, 1.008], [(0, 0, 0), (0, 0, 1.524)])
        solver = RHF("def2-SVP", tol=1e-12, max_iter=200)
        solver.set_ecp("def2-ECP")
        solver.calc_energy(frame)
        assert solver.converged() and solver.electron_count == 20
        solver.set_ecp("")  # Only the next solve should change.
        charge = solver.lowdin_charge(frame)
        np.testing.assert_allclose(charge, [0.135546962260, -0.135546962260], atol=1e-6, rtol=0)
        assert abs(charge.sum()) <= 1e-10
        assert (solver.lowdin_spin(frame) == 0).all()
        np.testing.assert_array_equal(frame["atoms"]["atomic_number"], [79, 1])

    def test_result_lifetime(self):
        frame = _h2o_pyscf_frame()
        solver = RHF("STO-3G")

        def check_unavailable():
            for observe in (solver.lowdin_charge, solver.lowdin_spin):
                with pytest.raises(RuntimeError, match="converged"):
                    observe(frame)

        check_unavailable()
        for solve in (solver.calc_energy, solver.calc_forces):
            solve(frame)
            for observe in (solver.lowdin_charge, solver.lowdin_spin):
                assert observe(frame).shape == (3,)
                with pytest.raises(RuntimeError, match="center matches no atom"):
                    observe(_h2o_libretexts_frame())
            with pytest.raises(RuntimeError, match=r"molpy\.Frame"):
                solve(object())
            check_unavailable()

    def test_nonconvergence(self):
        solver = UHF("STO-3G", 9, 7, max_iter=1)
        frame = _o2_frame()
        solver.calc_energy(frame)
        assert not solver.converged()
        for observe in (solver.lowdin_charge, solver.lowdin_spin):
            with pytest.raises(RuntimeError, match="converged"):
                observe(frame)


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestSpinSquare:
    @staticmethod
    def _assert_spin_unavailable(solver):
        for diagnostic in (solver.spin_square, solver.spin_contamination):
            with pytest.raises(RuntimeError, match="converged"):
                diagnostic()

    def test_uks_hessian_result_lifetime(self):
        from atomiverse.scf import Hessian

        frame = _make_frame([1, 1], [1.008, 1.008], [(0, 0, 0), (0, 0, 0.74)])
        solver = UKS("STO-3G", 1, 1, "LSDA")
        solver.set_level_shift(0.2)
        solver.calc_energy(frame)
        reference = solver.energy()
        driver = Hessian(solver)
        driver.run(frame)
        assert solver.energy() == pytest.approx(reference, abs=1e-10)
        # The two electrons share the same spatial orbital in singlet H2.
        assert solver.spin_square() == pytest.approx(0.0, abs=1e-12)
        assert solver.spin_contamination() == pytest.approx(0.0, abs=1e-12)
        with pytest.raises(RuntimeError, match=r"molpy\.Frame"):
            driver.run(object())
        self._assert_spin_unavailable(solver)

    def test_delta_scf_spin_lifetime(self):
        frame = _h2o_pyscf_frame()
        solver = UHF("STO-3G", 5, 5, tol=1e-12, max_iter=200)
        solver.set_convergence(solver.tol, residual=1e-9)
        solver.delta_scf(frame, 4, 5, lowdin=True)
        # PySCF 2.15.1 water IMOM, delta-scf/lowdin.jsonl. S = 0.
        assert solver.spin_square() == pytest.approx(1.026228586227, abs=1e-6)
        assert solver.spin_contamination() == solver.spin_square()

        # A reused solver can warm-start from the excited density.
        solver = UHF("STO-3G", 5, 5, tol=1e-12, max_iter=200)
        solver.calc_energy(frame)
        assert solver.spin_square() == pytest.approx(0.0, abs=1e-6)
        with pytest.raises(ValueError, match="with_occupation: requires"):
            solver.delta_scf(frame, 4, 3)
        self._assert_spin_unavailable(solver)

    @pytest.mark.parametrize("method", [UHF, UKS])
    @pytest.mark.parametrize("counts", [(1, 0), (0, 1)])
    def test_empty_channel_and_result_lifetime(self, method, counts):
        frame = _make_frame([1, 1], [1.008, 1.008], [(0, 0, 0), (0, 0, 0.74)])
        solver = method("STO-3G", *counts, charge=1)
        self._assert_spin_unavailable(solver)
        solver.calc_energy(frame)
        assert solver.spin_square() == solver.spin_square() == 0.75
        assert solver.spin_contamination() == 0.0
        with pytest.raises(RuntimeError):
            solver.calc_forces(molpy.Frame())
        self._assert_spin_unavailable(solver)
        solver.calc_forces(frame)
        assert solver.spin_square() == 0.75
        assert solver.spin_contamination() == 0.0
        with pytest.raises(RuntimeError, match=r"molpy\.Frame"):
            solver.calc_energy(object())
        self._assert_spin_unavailable(solver)

    @pytest.mark.parametrize("method", [UHF, UKS])
    def test_nonconvergence(self, method):
        solver = method("STO-3G", 9, 7, max_iter=1)
        solver.calc_energy(_o2_frame())
        assert not solver.converged()
        self._assert_spin_unavailable(solver)

    def test_spin_exchange_preserves_contaminated_doublet(self):
        frame = _make_frame([8, 1], [15.999, 1.008], [(0, 0, 0), (0, 0, 0.96966)])
        values = []
        for counts in [(5, 4), (4, 5)]:
            solver = UHF("STO-3G", *counts, tol=1e-12)
            solver.set_init_guess("minao")
            solver.calc_energy(frame)
            values.append(solver.spin_square())
            assert solver.spin_contamination() == pytest.approx(0.7532550319517499 - 0.75, rel=0, abs=1e-9)
        assert values[0] > 0.75
        assert values[1] == pytest.approx(values[0], rel=0, abs=1e-9)

    def test_only_unrestricted(self):
        from atomiverse.scf import GHF, ROHF

        for cls in (RHF, ROHF, RKS, GHF):
            assert not hasattr(cls, "spin_square")
            assert not hasattr(cls, "spin_contamination")


# ── UHF: open-shell doublet cation ──────────────────────────────────


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestUHF:
    # PySCF 2.15.1 spherical def2-mTZVP int1e_ovlp, sorted eigenvalues.
    # Coordinates in Å times _ANGSTROM_IN_BOHR. I uses def2-tzvp ECP28,
    # Th uses Stuttgart RSC 1997 ECP60. ThF3+ probes off-center g coupling.
    @pytest.mark.parametrize(
        "frame_factory,charge,occupied,start,nao",
        [
            (_h2o_pyscf_frame, 0, 5, 0, 30),
            (_n2_frame, 0, 7, 30, 38),
            (_hi_frame, 0, 13, 68, 39),
            (_th4_frame, 4, 13, 107, 99),
            (lambda: _make_frame([90, 9], [232.04, 18.998], [(0, 0, 0), (0.2, 0.3, 2.1)]), 3, 18, 206, 118),
        ],
        ids=["water", "N2", "HI", "Th4+", "ThF3+"],
    )
    def test_def2_mtzvp_overlap(self, frame_factory, charge, occupied, start, nao):
        method = atv.scf.UHF("def2-mTZVP", occupied, occupied, charge=charge)
        overlap = method.initial_density(frame_factory(), with_overlap=True)[2]
        expected = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/def2_mtzvp.npy")
        assert overlap.shape == (nao, nao)
        np.testing.assert_allclose(np.linalg.eigvalsh(overlap), expected[start : start + nao], atol=1e-10, rtol=0)

    def test_x2c_constructor(self):
        assert atv.scf.UHF("6-31G*", 5, 4, 1, 1e-11, 200).x2c is False
        method = atv.scf.UHF("6-31G*", 5, 4, charge=1, x2c=True)
        assert method.x2c is True
        with pytest.raises(AttributeError):
            method.x2c = False

    def test_x2c_rejects_inconsistent_occupations(self):
        method = atv.scf.UHF("6-31G*", 5, 4, x2c=True)
        with pytest.raises(ValueError, match="n_alpha"):
            method.calc_energy(_h2o_pyscf_frame())

    # PySCF 2.15.1 UHF.sfx2c1e(), spin 1, Cartesian 6-31G*, point nuclei,
    # xuncontract=False, approx="1e", no alternate basis, c=137.03599967994.
    # Coordinates below in Å × 1.8897261245650618 for input in bohr.
    # MINAO without symmetry breaking, damping 0, DIIS(8,1), conv_check=False,
    # conv_tol=1e-11, conv_tol_grad=1e-8. E_Ha = kernel(), F_Ha_bohr = -nuc_grad_method().kernel().
    @pytest.fixture(params=["Cl.HCl", "H2O+"])
    def x2c_doublet(self, request):
        if request.param == "Cl.HCl":
            frame = _make_frame(
                [17, 1, 17], [35.45, 1.008, 35.45], [(0, 0, 0), (2.27, 0.41, -0.19), (3.42, 0.91, 0.16)]
            )
            charge, counts = 0, (18, 17)
            energy = -922.4044162239913
            forces = [
                [-0.008973661723621795, -0.001972306925877909, 0.00021442563966506123],
                [0.02716470328960674, 0.010575314522368151, 0.006381329110281109],
                [-0.018191041565982502, -0.008603007596490464, -0.006595754749940896],
            ]
        else:
            frame = _make_frame(
                [8, 1, 1], [16, 1.008, 1.008], [(0.05, 0.02, 0.11), (0.03, 0.80, -0.47), (-0.06, -0.72, -0.51)]
            )
            charge, counts = 1, (5, 4)
            energy = -75.66731297512148
            forces = [
                [-3.740502260596301e-05, 0.0004610919361384691, -0.0005749844132676429],
                [0.0013482572273429486, 0.021899457199462624, 0.0010443051423030258],
                [-0.00131085220473659, -0.02236054913560448, -0.0004693207290329404],
            ]
        method = atv.scf.UHF("6-31G*", *counts, charge=charge, max_iter=200, x2c=True)
        method.set_init_guess("minao")
        method.set_damping(0.0)
        method.set_diis(8, 1)
        method.set_convergence(1e-11, residual=1e-8)
        return method, frame, counts, energy, forces

    def test_calc_energy_x2c(self, x2c_doublet):
        method, frame, counts, energy, _ = x2c_doublet
        result = method.calc_energy(frame)
        assert result.converged and method.converged()
        assert (method.n_alpha, method.n_beta) == counts
        assert result.energy_ha == pytest.approx(energy, abs=1e-8, rel=0)
        assert frame.meta["energy"] / _HARTREE_IN_EV == pytest.approx(energy, abs=1e-8, rel=0)
        assert frame.meta["energy_electronic"] == frame.meta["energy"]

    def test_calc_forces_x2c(self, x2c_doublet):
        method, frame, counts, energy, forces = x2c_doublet
        actual = np.asarray(method.calc_forces(frame))
        assert method.converged()
        assert (method.n_alpha, method.n_beta) == counts
        assert method.energy() == pytest.approx(energy, abs=1e-8, rel=0)
        assert frame.meta["energy"] / _HARTREE_IN_EV == pytest.approx(energy, abs=1e-8, rel=0)
        assert frame.meta["energy_electronic"] == frame.meta["energy"]
        np.testing.assert_allclose(actual / _HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM, forces, atol=1e-6, rtol=0)
        for axis, key in enumerate(("fx", "fy", "fz")):
            np.testing.assert_array_equal(frame["atoms"][key], actual[:, axis])

    @pytest.mark.parametrize(
        "guess,first",
        [("minao", -147.59685043907135), ("hcore", -145.28734159813226)],
    )
    def test_triplet_oxygen_first_energy(self, guess, first):
        """PySCF 2.15.1 UHF/STO-3G, O2 at 1.2075 Å, spin 2, breaksym=0, energy_tot(dm0)."""
        frame = _make_frame([8, 8], [16, 16], [(0, 0, 0), (0, 0, 1.2075)])
        method = atv.scf.UHF("STO-3G", 9, 7, max_iter=1)
        method.set_init_guess(guess)
        method.set_damping(0.0)
        method.calc_energy(frame)
        assert method.energy() == pytest.approx(first, abs=1e-9, rel=0)

    @pytest.mark.parametrize(
        "z, mass, energy",
        [(11, 22.990, -161.78346344062143), (17, 35.45, -459.22724404625984)],
    )
    def test_run_minao_initial_energy(self, z, mass, energy, capfd):
        """PySCF 2.15.1 minao-second-row pins, first UHF input density."""
        frame = _make_frame([z], [mass], [(0.0, 0.0, 0.0)])
        method = UHF("6-31G", (z + 1) // 2, z // 2, max_iter=1)
        assert method.init_guess == "hcore"
        method.set_init_guess("minao")
        method.set_damping(0.0)
        method.calc_energy(frame)
        assert "MINAO unavailable" not in capfd.readouterr().out
        assert method.iterations() == 1
        assert method.energy() == pytest.approx(energy, abs=1e-9, rel=0)

    @pytest.mark.parametrize("guess", ["minao", "hcore"])
    def test_initial_density_respects_frame_units(self, guess):
        method = UHF("STO-3G", 1, 1)
        method.set_init_guess(guess)
        seeds = []
        for style, distance in [("electronic", 0.74), ("nano", 0.074)]:
            frame = _make_frame([1, 1], [1.008, 1.008], [(0, 0, 0), (distance, 0, 0)])
            frame.meta["units_style"] = style
            frame.box = molpy.Box.cube(40 * distance)
            seeds.append(method.initial_density(frame, with_overlap=True))
            assert frame.meta["units_style"] == style
            np.testing.assert_array_equal(np.asarray(frame["atoms"]["x"]), [0, distance])
        np.testing.assert_allclose(seeds[0], seeds[1], atol=1e-12, rtol=0)

    def test_initial_density_spherical_minao(self):
        """PySCF 2.15.1 neutral OH projection with init_guess_breaksym=0."""
        frame = _make_frame([8, 1], [16, 1], [(0, 0, 0), (0, 0, 0.96966)])
        method = UHF("def2-SVP", 5, 4)
        method.set_init_guess("minao")
        a, b, overlap = method.initial_density(frame, with_overlap=True)
        np.testing.assert_array_equal(a, b)
        assert np.trace(a @ overlap) == pytest.approx(4.492092100354493, abs=1e-9, rel=0)

    def test_initial_density_owned_cold_start(self):
        frame = _make_frame([11], [22.99], [(0.0, 0.0, 0.0)])
        method = UHF("6-31G", 6, 5, max_iter=1)
        alpha, beta = method.initial_density(frame)
        assert alpha.shape == beta.shape == (13, 13)
        assert not np.allclose(alpha, beta)
        method.calc_energy(frame)
        energy = method.energy()
        method.set_init_guess("minao")
        a, b, overlap = method.initial_density(frame, with_overlap=True)
        np.testing.assert_array_equal(a, b)
        assert not np.shares_memory(a, b)
        assert np.trace((a + b) @ overlap) == pytest.approx(10.99943909491162, abs=1e-9, rel=0)
        assert method.energy() == energy
        assert method.iterations() == 1

    @pytest.fixture(scope="class")
    @staticmethod
    def uhf_n2_cation() -> UHF:
        """N₂⁺ doublet: N_e = ΣZ − charge = 13 and M = 2 give α/β = 7/6."""
        frame = _n2_frame()
        method = UHF(basis="6-31G*", n_alpha=7, n_beta=6, charge=1, tol=1e-12, max_iter=400)
        method.calc_energy(frame)
        return method

    def test_converged(self, uhf_n2_cation: UHF) -> None:
        assert uhf_n2_cation.converged() is True

    def test_energy_matches_pyscf_pin(self, uhf_n2_cation: UHF) -> None:
        """E_UHF(N₂⁺) reproduces the −108.365971102534 Ha PySCF 2.14.0 pin
        within 1e-4 Ha."""
        assert uhf_n2_cation.energy() == pytest.approx(_E_UHF_N2_CATION_HA, abs=_TOL_UHF_N2_HA)


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
@pytest.mark.parametrize(
    "cls, frame_factory, spin, energy, forces",
    [
        (
            RKS,
            _h2o_pyscf_frame,
            {},
            -75.24570061440456,
            [
                [0, 0, 0.09995115547451805],
                [0, 0.042330916810204844, -0.04997557773726102],
                [0, -0.04233091681020529, -0.049975577737260135],
            ],
        ),
        (
            UKS,
            _o2_frame,
            {"n_alpha": 9, "n_beta": 7},
            -148.15250376379566,
            [[0, 0, -0.13352876190430507], [0, 0, 0.1335287619043033]],
        ),
    ],
)
def test_pbe0_forces_match_pyscf(cls, frame_factory, spin, energy, forces):
    """PySCF 2.15.1 STO-3G pins, with symmetry zeros."""
    method = cls(basis="STO-3G", xc="PBE0", tol=1e-12, max_iter=200, **spin)
    method.set_grid("Fine")
    method.set_convergence(method.tol, residual=1e-8)
    assert method.xc == "PBE0"
    actual = np.asarray(method.calc_forces(frame_factory())) / _HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM
    assert method.converged()
    assert method.energy() == pytest.approx(energy, abs=1e-8, rel=0)
    np.testing.assert_allclose(actual, forces, atol=1e-6, rtol=0)


# PySCF 2.15.1, spherical STO-3G, level 3, no density pruning, tol 1e-11,
# residual 1e-8. Water uses the core guess. Tilt the 0.97 Å OH bond into
# the xz plane to select a pi orbital (Cs A'(4,3), A"(1,1), MINAO, shift 0.5 Ha).
@pytest.fixture(params=["water", "oh"])
def exchange_case(request):
    if request.param == "oh":
        frame = _make_frame([8, 1], [15.999, 1.008], [(0, 0, 0), (0.582, 0, 0.776)])
        method = atv.scf.UKS("STO-3G", 5, 4, "PBE0", max_iter=200)
        method.set_init_guess("minao")
        method.set_level_shift(0.5)
    else:
        frame = _h2o_pyscf_frame()
        method = atv.scf.RKS("STO-3G", "PBE0", max_iter=200)
        method.set_init_guess("hcore")
    method.set_grid("Fine")
    method.set_convergence(1e-11, residual=1e-8)
    return method, frame


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
def test_exact_exchange_energy_and_reset(exchange_case):
    # kernel() for a*HF+0.75*GGA_X_PBE,GGA_C_PBE at a=0 and 0.40, then stock PBE0.
    method, frame = exchange_case
    energies = (
        (-72.41708384928694, -75.90429965293195, -74.59463158471414)
        if isinstance(method, atv.scf.UKS)
        else (-72.97488323812537, -76.61355653329247, -75.24570061440457)
    )
    assert method.exact_exchange is None
    for fraction, expected in zip((0.0, 0.40, None), energies, strict=True):
        method.set_exact_exchange(fraction=fraction)
        assert method.exact_exchange == fraction
        result = method.calc_energy(frame)
        assert result.converged
        assert result.energy_ha == pytest.approx(expected, abs=1e-8, rel=0)


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
@pytest.mark.parametrize("unrestricted", [False, True], ids=["rks", "uks"])
def test_exact_exchange_change_requires_fresh_reference(unrestricted):
    if unrestricted:
        method = atv.scf.UKS("STO-3G", 9, 7, "LSDA")
        method.set_exact_exchange(0.40)
        frame, response, fraction = _o2_frame(), atv.scf.UKSTDA(method), None
    else:
        method = atv.scf.RKS("STO-3G", "PBE0")
        frame, response, fraction = _h2o_pyscf_frame(), atv.scf.RKSTDA(method), 0.40

    assert method.calc_energy(frame).converged
    method.set_exact_exchange(fraction)
    with pytest.raises(RuntimeError, match="no SCF result"):
        response.solve(1)

    assert method.calc_energy(frame).converged
    method.set_exact_exchange(fraction)
    with pytest.raises(ValueError, match="fraction"):
        method.set_exact_exchange(math.nan)
    assert response.solve(1).energy_ev.size == 1


# Same PySCF inputs, -nuc_grad_method().kernel() with grid_response=True, Ha/Bohr.
@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
@pytest.mark.parametrize(
    "fraction, oxygen_z, hydrogen_y, oh_x, oh_z",
    [
        (0.0, 0.1813321250945612, 0.08889082230024048, 0.08518032451201885, 0.11357385612165016),
        (0.40, 0.04995878156507372, 0.014596128252776897, 0.02821921653225523, 0.03762578327547983),
    ],
)
def test_exact_exchange_forces(exchange_case, fraction, oxygen_z, hydrogen_y, oh_x, oh_z):
    method, frame = exchange_case
    if isinstance(method, atv.scf.UKS):
        expected = [[-oh_x, 0, -oh_z], [oh_x, 0, oh_z]]
    else:
        expected = [[0, 0, oxygen_z], [0, hydrogen_y, -oxygen_z / 2], [0, -hydrogen_y, -oxygen_z / 2]]
    method.set_exact_exchange(fraction)
    actual = np.asarray(method.calc_forces(frame)) / _HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM
    assert method.converged()
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
@pytest.mark.parametrize("spin", [(), (5, 5)])
def test_exact_exchange_validation(spin):
    cls = atv.scf.UKS if spin else atv.scf.RKS
    method = cls("STO-3G", *spin, "WB97M")
    method.set_exact_exchange(0.4)
    with pytest.raises(AttributeError):
        method.exact_exchange = 0.1
    for invalid in (-0.1, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="fraction"):
            method.set_exact_exchange(invalid)
        assert method.exact_exchange == 0.4
    method.set_vv10(True)
    for fraction in (0.0, 0.4):
        method.set_exact_exchange(fraction)
        with pytest.raises(ValueError, match="set_exact_exchange"):
            method.calc_energy(_h2o_pyscf_frame())

    custom = cls("STO-3G", *spin, atv.scf.XcFunctional(lambda a, b: (a + b, a, b)))
    custom.set_exact_exchange(0.4)
    with pytest.raises(ValueError, match="Custom XC"):
        custom.calc_energy(_h2o_pyscf_frame())


# ── RKS: hybrid functional on a polarized basis ─────────────────────


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestRKS:
    # PySCF 2.15.1 RKS/PBE def2-mTZVP, spherical, geometry in Å times
    # _ANGSTROM_IN_BOHR, Hcore, level 3 Treutler grid, small_rho_cutoff=0,
    # conv_tol=1e-11 and conv_tol_grad=1e-8. I uses def2-tzvp ECP28,
    # Th uses Stuttgart RSC 1997 ECP60.
    @pytest.mark.parametrize(
        "frame_factory,charge,nelec,energy",
        [
            (_h2o_pyscf_frame, 0, 10, -76.36965851773238),
            (_n2_frame, 0, 14, -109.44458172083459),
            (_hi_frame, 0, 26, -298.1921598553011),
            (_th4_frame, 4, 26, -405.04971555851756),
        ],
    )
    def test_def2_mtzvp_pbe(self, frame_factory, charge, nelec, energy):
        method = atv.scf.RKS("def2-mTZVP", "PBE", charge=charge, tol=1e-11, max_iter=200)
        method.set_init_guess("hcore")
        method.set_grid("Fine")
        method.set_convergence(1e-11, residual=1e-8)
        result = method.calc_energy(frame_factory())
        assert method.converged()
        assert method.electron_count == nelec
        assert result.energy_ha == pytest.approx(energy, abs=1e-8, rel=0)

    def test_b2plyp_water(self) -> None:
        frame = _h2o_pyscf_frame()
        method = RKS("STO-3G", "B2PLYP", tol=1e-12)
        result = method.b2plyp(frame)
        assert method.converged()
        assert result.frozen == 0 and not result.ri
        # PySCF 2.15.1
        full = result.e_corr_os + result.e_corr_ss
        assert method.energy() == pytest.approx(-75.198832360592, abs=1e-6, rel=0)
        assert result.e_corr_os == pytest.approx(-0.042201144205, abs=1e-6, rel=0)
        assert result.e_corr_ss == pytest.approx(-0.002525235581, abs=1e-6, rel=0)
        assert full == pytest.approx(-0.044726379786, abs=1e-6, rel=0)
        assert result.e_corr == pytest.approx(-0.012076122542, abs=1e-6, rel=0)
        assert result.e_tot == pytest.approx(-75.210908483134, abs=1e-6, rel=0)
        assert abs(result.e_corr - 0.27 * full) < 1e-12
        assert abs(result.e_tot - method.energy() - result.e_corr) < 1e-12
        assert abs(frame.meta["energy"] / _HARTREE_IN_EV - result.e_tot) < 1e-12

    def test_b2plyp_rejects_other_functionals(self) -> None:
        with pytest.raises(ValueError, match="B2PLYP"):
            RKS("STO-3G", "B3LYP").b2plyp(_h2o_pyscf_frame())

    def test_b2plyp_requires_convergence(self) -> None:
        frame = _h2o_pyscf_frame()
        frame.meta["energy"] = 1.0
        method = RKS("STO-3G", "B2PLYP", max_iter=1)
        with pytest.raises(ValueError, match="did not converge"):
            method.b2plyp(frame)
        assert not method.converged()
        assert frame.meta["energy"] == 1.0

    def test_optb88_molecular_selector(self) -> None:
        method = RKS(basis="STO-3G", xc="OptB88VdW")
        assert method.xc == "OptB88VdW"
        assert method.grid == "Fine"

    def test_pw86pbe_molecular_dispatch(self) -> None:
        assert RKS(basis="STO-3G", xc="PW86PBE").xc == "PW86PBE"

    def test_grid_results_require_convergence(self) -> None:
        method = RKS(basis="STO-3G", xc="LSDA")
        assert method.grid == "Fine"
        for read in (method.grid_electrons, method.grid_xc_energy):
            with pytest.raises(RuntimeError, match="converged result"):
                read()

    @pytest.fixture(scope="class")
    @staticmethod
    def rks_b3lyp_h2o() -> RKS:
        """B3LYP/def2-SVP water — the spherical-d hybrid path."""
        frame = _h2o_pyscf_frame()
        method = RKS(basis="def2-SVP", xc="B3LYP", tol=1e-10, max_iter=200)
        method.calc_energy(frame)
        return method

    def test_converged(self, rks_b3lyp_h2o: RKS) -> None:
        assert rks_b3lyp_h2o.converged() is True

    def test_energy_matches_pyscf_pin(self, rks_b3lyp_h2o: RKS) -> None:
        """E_B3LYP/def2-SVP(H₂O) reproduces the −76.35814183099154 Ha PySCF
        2.14.0 pin within 1e-6 Ha."""
        assert rks_b3lyp_h2o.energy() == pytest.approx(_E_RKS_B3LYP_H2O_DEF2SVP_HA, abs=_TOL_RKS_B3LYP_HA)


# ── UKS: open-shell DFT smoke ──────────────


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestUKS:
    def test_grid_reference_validity(self) -> None:
        method = atv.scf.UKS("STO-3G", 5, 4, "LSDA", charge=1)
        method.set_grid(50, 110)
        method.calc_energy(_h2o_pyscf_frame())
        response = atv.scf.UKSTDA(method)
        with pytest.raises(ValueError, match="Lebedev"):
            method.set_grid(99, 700)
        method.set_grid(50, 110)
        assert response.solve(1).energy_ev.size == 1
        method.set_grid(99, 770)
        with pytest.raises(RuntimeError, match="no SCF result"):
            response.solve(1)

    def test_optb88_molecular_selector(self) -> None:
        method = UKS(basis="STO-3G", xc="OptB88VdW", n_alpha=9, n_beta=7)
        assert method.xc == "OptB88VdW"
        assert method.grid == "Fine"

    def test_pw86pbe_molecular_dispatch(self) -> None:
        solver = UKS(basis="STO-3G", n_alpha=9, n_beta=7, xc="PW86PBE")
        assert solver.xc == "PW86PBE"
        with pytest.raises(ValueError, match="PW86PBE"):
            UKS(basis="STO-3G", n_alpha=9, n_beta=7, xc="RPW86")

    @pytest.fixture(scope="class")
    @staticmethod
    def uks_o2_triplet() -> tuple[molpy.Frame, UKS]:
        """Triplet O₂ / LSDA / STO-3G."""
        frame = _o2_frame()
        # N_e = 16, M = 3 ⇒ α/β = 9/7.
        method = UKS(basis="STO-3G", n_alpha=9, n_beta=7, xc="LSDA", charge=0)
        method.calc_energy(frame)
        return frame, method

    def test_converged(self, uks_o2_triplet: tuple[molpy.Frame, UKS]) -> None:
        _, method = uks_o2_triplet
        assert method.converged() is True

    def test_energy_finite_and_negative(self, uks_o2_triplet: tuple[molpy.Frame, UKS]) -> None:
        _, method = uks_o2_triplet
        energy = method.energy()
        assert np.isfinite(energy)
        assert energy < 0.0

    def test_frame_meta_energy_written(self, uks_o2_triplet: tuple[molpy.Frame, UKS]) -> None:
        """Open-shell KS writes the same typed meta channel [eV] as RHF."""
        frame, method = uks_o2_triplet
        energy_ev = frame.meta["energy"]
        assert isinstance(energy_ev, float)
        assert energy_ev / _HARTREE_IN_EV == pytest.approx(method.energy(), abs=1e-6)

    @pytest.mark.parametrize("count", [0, -1, 31])
    def test_tda_invalid_count(self, uks_o2_triplet, count):
        _, mf = uks_o2_triplet
        with pytest.raises(ValueError, match="n_states"):
            UKSTDA(mf).solve(count)

    def test_tda_requires_convergence(self):
        mf = UKS("STO-3G", 9, 7, max_iter=1)
        td = UKSTDA(mf)
        with pytest.raises(RuntimeError, match="no SCF result"):
            td.solve(1)
        mf.calc_energy(_o2_frame())
        assert not mf.converged()
        with pytest.raises(RuntimeError, match="no SCF result"):
            td.solve(1)

    @pytest.mark.parametrize("xc", ["PBE", "PBE0"])
    def test_tda_requires_lsda(self, xc):
        mf = UKS("STO-3G", 9, 7, xc=xc)
        mf.calc_energy(_o2_frame())
        assert mf.converged()
        with pytest.raises(RuntimeError, match="only LSDA"):
            UKSTDA(mf).solve(1)

    def test_tda_owned_spectrum(self):
        mf = UKS("STO-3G", 9, 7)
        mf.calc_energy(_o2_frame())
        td = atv.scf.UKSTDA(mf)
        del mf
        with pytest.raises(TypeError):
            td.solve(1, channel=ExcitationChannel.triplet)
        first = td.solve(n_states=1)
        result = td.solve(30)
        del td
        assert isinstance(result, atv.scf.ExcitedStatesResult)
        assert result.tda and result.alda
        assert result.channel == ExcitationChannel.singlet
        assert isinstance(result.energy_ev, np.ndarray)
        assert isinstance(result.oscillator_strength, np.ndarray)
        assert first.energy_ev == pytest.approx(result.energy_ev[:1])
        energies = np.asarray(result.energy_ev)
        assert energies.shape == (30,) and np.all(np.diff(energies) >= 0)
        mu = result.transition_dipole_au
        assert mu.shape == (30, 3)
        np.testing.assert_allclose(
            result.oscillator_strength,
            (2 / 3) * energies / _HARTREE_IN_EV * (mu**2).sum(axis=1),
            atol=1e-14,
        )
        with pytest.raises(AttributeError):
            result.energy_ev = []
        mu[:] = np.nan
        assert np.isfinite(result.transition_dipole_au).all()


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestROKS:
    def test_constructor(self) -> None:
        import atomiverse

        assert atomiverse.scf.ROKS is ROKS
        method = ROKS("STO-3G", 9, 7)
        assert (method.n_alpha, method.n_beta, method.xc) == (9, 7, "LSDA")
        with pytest.raises(RuntimeError, match="converged result"):
            method.spin_contamination()

    @pytest.mark.parametrize(
        "alpha,beta,message",
        [(7, 9, "n_alpha >= n_beta"), (9, 6, "inconsistent occupation")],
    )
    def test_run_rejects_invalid_counts(self, alpha: int, beta: int, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            ROKS("STO-3G", alpha, beta).calc_energy(_o2_frame())

    @pytest.mark.parametrize("action", ["calc_energy", "calc_forces"])
    def test_spin_contamination_after_failed_solve(self, action: str) -> None:
        method = ROKS("STO-3G", 9, 7)
        frame = _o2_frame()
        method.calc_energy(frame)
        assert abs(method.spin_contamination()) <= 1e-10
        frame["atoms"]["atomic_number"][:] = [7, 7]
        with pytest.raises(ValueError, match="inconsistent occupation"):
            getattr(method, action)(frame)
        with pytest.raises(RuntimeError, match="converged result"):
            method.spin_contamination()

    def test_forces(self) -> None:
        frame = _o2_frame()
        method = ROKS("STO-3G", 9, 7)
        forces = method.calc_forces(frame)
        assert method.converged()
        assert abs(method.spin_contamination()) <= 1e-10
        assert frame.meta["energy"] / _HARTREE_IN_EV == pytest.approx(method.energy(), abs=1e-10)
        assert forces.shape == (2, 3)
        assert forces[0, 2] < 0 < forces[1, 2]
        for axis, key in enumerate(("fx", "fy", "fz")):
            np.testing.assert_allclose(frame["atoms"][key], forces[:, axis], rtol=0, atol=1e-8)


# ── forces(): array out AND fx/fy/fz written back ───────────────────


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestScfForces:
    # PySCF 2.15.1, neutral singlet Cartesian RHF/STO-3G, MINAO, no damping
    # or shift. Center _h2o_pyscf_frame along x for C2v. Each atom row
    # holds water count, RHF.kernel() [Ha], and -grad_elec-grad_nuc [Ha/Bohr].
    # Require |ΔE| < 1e-12, ||ΔD|| < 1e-12 and ||[F,D]|| < 1e-6 through
    # canonicalization (200 cycles total). Direct and cached starts used
    # 1e-16 screening. Refine the occupied projector for 32 physical steps
    # with the occupied-virtual residual divided by the orbital gap. Sum
    # int2e and int2e_ip1 slices in extended precision, with D F D / 2 for
    # the energy-weighted density. The main table uses the single-thread direct
    # start. The independent eight-thread cached run reversed the J/K summation
    # order and records water count and the three force components per atom.
    _reference_dir = Path(__file__).resolve().parents[2] / "tests/data/reference"
    _water_chain = np.load(_reference_dir / "rhf_water_chain.npy")
    _cached_chain = np.load(_reference_dir / "rhf_water_chain_cached.npy")
    _chain_lengths = (2, 3, *range(22, 31))

    @pytest.mark.parametrize("waters", _chain_lengths)
    def test_rhf_water_chain_energy(self, waters):
        reference = self._water_chain[self._water_chain[:, 0] == waters]
        assert reference.shape == (3 * waters, 5)
        energy = reference[0, 1]
        method = RHF("STO-3G", tol=1e-12, max_iter=200)
        method.set_init_guess("minao")
        method.set_damping(0.0)
        method.set_level_shift(0.0)
        method.set_convergence(method.tol, residual=1e-6, density=1e-12)
        result = method.calc_energy(_h2o_pyscf_frame(waters))
        assert method.converged() and 0 < method.iterations() <= 200
        assert 0 <= method.diis_error < 1e-6
        assert abs(result.energy_ha - energy) <= min(1e-8, 1e-10 * abs(energy))

    @pytest.mark.parametrize("waters", _chain_lengths)
    def test_rhf_water_chain_force_references(self, waters):
        """Certify both reference calculations independently of CPU gradient accuracy."""
        direct = self._water_chain[self._water_chain[:, 0] == waters, 2:]
        cached = self._cached_chain[self._cached_chain[:, 0] == waters, 1:]
        self._assert_chain_forces(waters, cached, direct)
        self._assert_chain_forces(waters, direct, cached)

    @pytest.mark.parametrize("waters", [2, 3])
    def test_rhf_water_chain_forces(self, waters):
        reference = self._water_chain[self._water_chain[:, 0] == waters]
        energy = reference[0, 1]
        expected = reference[:, 2:]
        method = RHF("STO-3G", tol=1e-13, max_iter=200)
        method.set_init_guess("minao")
        method.set_damping(0.0)
        method.set_level_shift(0.0)
        method.set_diis(0)  # Diagonalize the physical Fock throughout.
        method.set_convergence(method.tol, residual=1e-11, density=1e-13)
        actual = method.calc_forces(_h2o_pyscf_frame(waters)) / _HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM
        assert method.converged() and 0 < method.iterations() <= 200
        assert abs(method.energy() - energy) <= min(1e-8, 1e-10 * abs(energy))
        self._assert_chain_forces(waters, actual, expected)

    @staticmethod
    def _assert_chain_forces(waters, actual, expected):
        assert actual.shape == expected.shape == (3 * waters, 3)
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        # Reflection fixes oxygen y and, in an odd chain, the central water's x.
        # Keep the absolute bound on every component, including these zeros.
        nonzero = np.ones_like(expected, dtype=bool)
        nonzero[::3, 1] = False
        if waters % 2:
            center = 3 * (waters // 2)
            nonzero[center : center + 3, 0] = False
        assert np.all(expected[nonzero] != 0)
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
        np.testing.assert_allclose(actual[nonzero], expected[nonzero], atol=0, rtol=1e-9)

    def test_oxygen_z_force_matches_pinned_gradient(self) -> None:
        """F_z(O) = −∂E/∂z(O) at the PySCF pin: −(−6.142775911808e-02 Ha/Bohr)
        = +3.158742374 eV/Å. ``calc_forces()`` publishes the array it returns on
        the frame. tol and max_iter are the settings the pin was taken at."""
        frame = _h2o_pyscf_frame()
        forces = RHF(basis="STO-3G", tol=1e-12, max_iter=200).calc_forces(frame)
        assert forces.shape == (3, 3)
        assert forces[0, 2] == pytest.approx(_FORCE_O_Z_EV_PER_ANGSTROM, abs=_TOL_FORCE_EV_PER_ANGSTROM)
        written = np.column_stack([frame["atoms"][k] for k in ("fx", "fy", "fz")])
        np.testing.assert_allclose(written, forces, rtol=0, atol=_TOL_FORCE_EV_PER_ANGSTROM)


# ── Fail-loud boundaries (no fallback basis / functional / occupation) ──


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestScfFailsLoud:
    def test_unknown_basis_raises(self) -> None:
        """An unsupported basis name fails at construction and lists the
        supported names (no silent fallback to STO-3G)."""
        with pytest.raises(ValueError, match="STO-3G"):
            RHF(basis="6-311++G(3df,3pd)")

    @pytest.mark.parametrize("method,args", [(RKS, ()), (UKS, (5, 4))])
    @pytest.mark.parametrize("name", ["WB97M", "CAMB3LYP", "PBE", "PW92", "M06-2X"])
    def test_xc_roundtrip(self, method, args, name):
        solver = method("def2-TZVPPD", *args, xc=name, charge=int(method is UKS))
        assert solver.xc == name
        with pytest.raises(AttributeError):
            solver.xc = "LSDA"

    @pytest.mark.parametrize("method,args", [(RKS, ()), (UKS, (5, 4))])
    @pytest.mark.parametrize("name", ["WB97M-V", "WB97M_D3BJ", "WB79M", "M062-X"])
    def test_unknown_functional_raises(self, method, args, name):
        with pytest.raises(ValueError, match=r"supported: .*B3LYP.*WB97M"):
            method("STO-3G", *args, xc=name, charge=int(method is UKS))

    def test_bad_occupation_raises_at_run(self, n2_frame: molpy.Frame) -> None:
        """An α/β split that does not sum to the electron count is only
        detectable once N_e = ΣZ − charge is known, so it fails at ``run``:
        neutral N₂ has 14 electrons, not 7 + 6."""
        method = UHF(basis="STO-3G", n_alpha=7, n_beta=6)
        with pytest.raises(ValueError, match="n_alpha"):
            method.calc_energy(n2_frame)

    def test_identity_is_read_only(self) -> None:
        """Identity fields are fixed by the constructor: readable, never
        assignable (knobs are the only post-construction settings)."""
        method = UKS(basis="6-31G*", n_alpha=5, n_beta=4, xc="PBE", charge=1)
        assert method.basis == "6-31G*"
        assert method.charge == 1
        assert (method.n_alpha, method.n_beta) == (5, 4)
        assert method.xc == "PBE"
        with pytest.raises(AttributeError):
            method.basis = "STO-3G"
        with pytest.raises(AttributeError):
            method.n_alpha = 6


@pytest.mark.skipif(not _HAS_HF, reason="requires HF")
@pytest.mark.parametrize(
    "z,mass,basis,ecp,alpha",
    [(3, 6.94, "STO-3G", "", 2), (37, 85.47, "def2-SVP", "def2-ECP", 5)],
)
def test_delta_scf_repeated_neutral_doublet(z, mass, basis, ecp, alpha):
    frame = _make_frame([z], [mass], [(0, 0, 0)])
    method = UHF(basis, alpha, alpha - 1, max_iter=200)
    method.set_lowdin()
    method.set_ecp(ecp)
    first = method.delta_scf(frame, alpha - 1, alpha)
    assert first.delta_e_ev > 0
    np.testing.assert_allclose(method.lowdin_charge(frame), first.lowdin_charge, rtol=0, atol=1e-12)
    np.testing.assert_allclose(method.lowdin_spin(frame), first.lowdin_spin, rtol=0, atol=1e-12)
    np.testing.assert_allclose(first.lowdin_charge, [0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(first.lowdin_spin, [1], rtol=0, atol=1e-12)
    repeat = method.delta_scf(frame, alpha - 1, alpha)
    assert repeat.e_ground == pytest.approx(first.e_ground, rel=0, abs=1e-12)
    assert repeat.delta_e_ev == pytest.approx(first.delta_e_ev, rel=0, abs=1e-10)
    np.testing.assert_allclose(repeat.lowdin_charge, first.lowdin_charge, rtol=0, atol=1e-12)
    np.testing.assert_allclose(repeat.lowdin_spin, first.lowdin_spin, rtol=0, atol=1e-12)


def test_delta_scf_optional_lowdin_and_result_lifetime():
    if not _HAS_HF:
        hint = "ATV_BUILD_HF" if extension_available() else "is not installed"
        with pytest.raises(ImportError, match=hint):
            importlib.import_module("atomiverse.scf")
        return

    from atomiverse.scf import DeltaScfResult, MomStyle

    frame = _h2o_pyscf_frame()
    method = UHF("STO-3G", 5, 5, tol=1e-12, max_iter=200)
    method.set_convergence(method.tol, residual=1e-9)
    plain = method.delta_scf(frame, 4, 5)
    assert isinstance(plain, DeltaScfResult)
    assert plain.lowdin_charge is None and plain.lowdin_spin is None
    first = method.delta_scf(frame, 4, 5, MomStyle.IMOM, lowdin=True)
    assert first.e_excited == pytest.approx(plain.e_excited, abs=1e-10)
    method.set_lowdin()
    disabled = method.delta_scf(frame, 4, 5, lowdin=False)
    assert disabled.lowdin_charge is None and disabled.lowdin_spin is None
    second = method.delta_scf(frame, 3, 5, "mom")
    assert second.converged and second.iterations == method.iterations()
    assert second.e_excited == method.energy()
    assert second.delta_e_ev == pytest.approx((second.e_excited - second.e_ground) * _HARTREE_IN_EV)
    energy = frame.meta["energy"]
    assert energy == pytest.approx(second.e_excited * _HARTREE_IN_EV)
    with pytest.raises(ValueError, match="with_occupation: requires"):
        method.delta_scf(frame, 4, 3, lowdin=True)
    with pytest.raises(ValueError, match="style must be"):
        method.delta_scf(frame, 4, 5, "aufbau")
    with pytest.raises(RuntimeError):
        UHF("STO-3G", 5, 5, max_iter=1).delta_scf(frame, 4, 5, lowdin=True)
    assert frame.meta["energy"] == energy
    method.set_lowdin(False)
    plain = method.delta_scf(frame, 4, 5)
    assert plain.lowdin_charge is None and plain.lowdin_spin is None
    # PySCF 2.15.1
    for result, q, spin in [(first, 0.09148848491, -0.81747774062), (second, 0.01226983667, -0.57438544207)]:
        assert result.lowdin_charge.shape == result.lowdin_spin.shape == (3,)
        assert result.lowdin_charge[0] == pytest.approx(q, abs=1e-7)
        assert result.lowdin_spin[0] == pytest.approx(spin, abs=1e-7)


@pytest.mark.skipif(not _HAS_HF, reason="requires ATV_BUILD_HF")
class TestEcp:
    def test_selector_validates_before_changing_family(self):
        method = RHF("def2-TZVPPD")
        assert method.ecp == ""
        assert method.electron_count == 0
        with pytest.raises(AttributeError):
            method.electron_count = 1
        method.set_ecp("def2-ECP")
        with pytest.raises(RuntimeError, match="Supported: def2-ECP"):
            method.set_ecp("unknown")
        assert method.ecp == "def2-ECP"
        method.set_ecp("")
        assert method.ecp == ""

    @pytest.mark.parametrize(
        "numbers,masses,distance,count,total",
        [
            ([53, 53], [126.90, 126.90], 2.666, 50, -593.3161818794337),
            ([79, 1], [196.97, 1.008], 1.524, 20, -135.34256700791678),
        ],
    )
    def test_run_valence_energy(self, numbers, masses, distance, count, total):
        """PySCF 2.15.1 pins."""
        frame = _make_frame(numbers, masses, [(0, 0, 0), (0, 0, distance)])
        method = RHF("def2-SVP", tol=1e-12, max_iter=200)
        method.set_ecp("def2-ECP")
        method.calc_energy(frame)
        assert method.converged()
        assert method.electron_count == count
        assert method.energy() == pytest.approx(total, abs=1e-8)
        assert frame.meta["energy"] == pytest.approx(method.energy() * _HARTREE_IN_EV, abs=1e-10)

    @pytest.mark.parametrize("unrestricted", [False, True])
    def test_ks_hessian_keeps_valence_count_at_each_displacement(self, unrestricted, capfd):
        from atomiverse.scf import Hessian

        frame = _make_frame([37], [85.47], [(0, 0, 0)])
        method = (
            UKS("def2-SVP", 4, 4, "LSDA", charge=1, max_iter=200)
            if unrestricted
            else RKS("def2-SVP", "LSDA", charge=1, max_iter=200)
        )
        method.set_ecp("def2-ECP")
        Hessian(method).run(frame)
        assert method.electron_count == 8
        # RKS can silently refill the core and still restore the right count.
        log = capfd.readouterr()
        solves = [line for line in (log.out + log.err).splitlines() if "[integrals] start" in line]
        assert len(solves) == 8  # Reference, six displacements, restored reference.
        assert all("electrons=8 charge=1 ecp=def2-ECP " in line for line in solves)

    def test_run_rejects_missing_orbital_data(self):
        method = RHF("STO-3G")
        method.set_ecp("def2-ECP")
        with pytest.raises(RuntimeError, match="no data for Z=79"):
            method.calc_energy(_make_frame([79], [196.97], [(0, 0, 0)]))

    def test_run_rejects_all_electron_occupation_after_core_removal(self):
        method = UHF("def2-SVP", n_alpha=27, n_beta=26)
        method.set_ecp("def2-ECP")
        with pytest.raises(ValueError, match="n_electrons=25"):
            method.calc_energy(_make_frame([53], [126.90], [(0, 0, 0)]))


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestUKSTDDFT:
    def test_constructor_rejects_restricted_reference(self):
        with pytest.raises(TypeError):
            UKSTDDFT(RKS("STO-3G", "LSDA"))


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestUCCSD:
    def test_run_publishes_triplet_total_and_keeps_reference(self):
        from atomiverse.scf import UCCSD

        mf = UHF("STO-3G", 9, 7, tol=1e-12)
        mf.set_init_guess("minao")
        mf.set_convergence(mf.tol, residual=1e-8)
        method = UCCSD(mf)
        frame = _o2_frame()
        first = method.calc_energy(frame)
        assert mf.energy() == pytest.approx(-147.6339467854502, abs=1e-8)
        assert first.e_corr == pytest.approx(-0.10798953758869409, abs=1e-6)
        assert first.e_tot == pytest.approx(-147.7419363230389, abs=1e-6)
        assert first.converged and 1 < first.iterations <= 100
        assert 0 <= method.residual_max <= method.residual_l2 < 1e-10
        charges, spins = mf.mulliken()
        assert charges.sum() == pytest.approx(0, abs=1e-8)
        assert spins.sum() == pytest.approx(2, abs=1e-8)
        with pytest.raises(RuntimeError, match=r"molpy\.Frame"):
            method.calc_energy(object())
        with pytest.raises(RuntimeError, match="converged"):
            mf.mulliken()
        del mf
        second = method.calc_energy(frame)
        assert second.e_tot == pytest.approx(first.e_tot, abs=1e-10)
        assert frame.meta["energy"] == pytest.approx(second.e_tot * _HARTREE_IN_EV, abs=1e-9)

    @pytest.mark.parametrize("scf_cap, cc_cap", [(1, 100), (100, 1)])
    def test_run_does_not_publish_failed_energy(self, scf_cap, cc_cap):
        from atomiverse.scf import UCCSD

        mf = UHF("STO-3G", 9, 7, tol=1e-12, max_iter=scf_cap)
        mf.set_init_guess("minao")
        frame = _o2_frame()
        frame.meta["energy"] = 42.0
        method = UCCSD(mf)
        method.set_max_iter(cc_cap)
        with pytest.raises(ValueError, match="did not converge"):
            method.calc_energy(frame)
        assert frame.meta["energy"] == 42.0


@pytest.mark.skipif(not (_HAS_HF and hasattr(_cpp, "CudaUCCSD")), reason="extension built without CUDA HF")
class TestCudaUCCSD:
    @pytest.mark.parametrize("na, nb", [(9, 7), (5, 4), (5, 5), (1, 1)])
    def test_run_matches_cpu(self, na, nb):
        from atomiverse.scf import UCCSD, CudaUCCSD, CudaUHF

        if na == 9:
            frame = _o2_frame()
        elif nb == 4:
            frame = _make_frame([8, 1], [15.999, 1.008], [(0.0, 0.0, 0.0), (0.0, 0.0, 0.969660)])
        elif na == 5:
            frame = _h2o_pyscf_frame()
        else:
            frame = _make_frame([1, 1], [1.008, 1.008], [(0.0, 0.0, 0.0), (0.0, 0.0, 0.74)])
        cpu = UHF("STO-3G", na, nb, tol=1e-12)
        cpu.set_init_guess("minao")
        cpu.set_convergence(cpu.tol, residual=1e-8)
        expected = UCCSD(cpu).calc_energy(frame)
        gpu = CudaUHF("STO-3G", na, nb, tol=1e-12)
        method = CudaUCCSD(gpu)
        result = method.calc_energy(frame)
        assert gpu.last_scf_on_device() and gpu.converged() and result.converged
        assert gpu.energy() == pytest.approx(cpu.energy(), rel=1e-9)
        assert result.e_corr == pytest.approx(expected.e_corr, rel=1e-9)
        assert result.e_tot == pytest.approx(expected.e_tot, rel=1e-9)
        assert 0 <= method.residual_max <= method.residual_l2 < 1e-10
        assert frame.meta["energy"] == pytest.approx(result.e_tot * _HARTREE_IN_EV, abs=1e-9)

    @pytest.mark.parametrize("scf_cap, cc_cap", [(1, 100), (100, 1)])
    def test_run_preserves_frame_on_failure(self, scf_cap, cc_cap):
        from atomiverse.scf import CudaUCCSD, CudaUHF

        frame = _o2_frame()
        frame.meta["energy"] = 42.0
        method = CudaUCCSD(CudaUHF("STO-3G", 9, 7, max_iter=scf_cap))
        method.set_max_iter(cc_cap)
        with pytest.raises((RuntimeError, ValueError), match="did not converge"):
            method.calc_energy(frame)
        assert frame.meta["energy"] == 42.0


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestTDDFT:
    @pytest.mark.parametrize("open_shell", [False, True])
    def test_selected_requires_current_solution(self, open_shell):
        mf = UKS("STO-3G", 5, 4, "LSDA", charge=1) if open_shell else RKS("STO-3G", "PBE")
        td = TDDFT(mf)
        error = "converged UKS solve" if open_shell else "completed RKS solve"
        for rerun in (False, True):
            if rerun:
                mf.calc_energy(_h2o_pyscf_frame())
                assert mf.converged()
                with pytest.raises(RuntimeError, match=r"molpy\.Frame"):
                    mf.calc_energy(object())
            with pytest.raises(RuntimeError, match=error):
                td.cvs(1, 1)
            with pytest.raises(RuntimeError, match=error):
                td.rew(1, 0, 20)

    def test_selected_core_matches_window_and_checks_dimension(self):
        mf = RKS("STO-3G", "B3LYP", tol=1e-12)
        mf.calc_energy(_h2o_pyscf_frame())
        td = TDDFT(mf)
        del mf
        gc.collect()
        for count in (0, 3):
            with pytest.raises(ValueError, match="n_states"):
                td.cvs(count, 1)
        with pytest.raises(ValueError, match="no transitions"):
            td.rew(1, 0, 0)
        with pytest.raises(ValueError, match="n_core"):
            td.cvs(1, 6)
        core = td.cvs(n_states=2, n_core=1)
        window = td.rew(n_states=2, min_ev=200, max_ev=800)
        np.testing.assert_allclose(core.energy_ev, window.energy_ev, atol=1e-10, rtol=0)
        np.testing.assert_allclose(core.oscillator_strength, window.oscillator_strength, atol=1e-10, rtol=0)

    def test_constructor_requires_ks(self):
        with pytest.raises(TypeError):
            TDDFT(RHF("STO-3G"))
        with pytest.raises(TypeError):
            TDDFT(UHF("STO-3G", 9, 7))

    def test_run_requires_converged_uks(self):
        mf = UKS("STO-3G", 9, 7, max_iter=1)
        td = TDDFT(mf)
        with pytest.raises(RuntimeError, match="converged UKS"):
            td.solve(1)
        mf.calc_energy(_o2_frame())
        assert not mf.converged()
        with pytest.raises(RuntimeError, match="converged UKS"):
            td.solve(1)

    def test_run_rejects_stale_uks_after_frame_error(self):
        mf = UKS("STO-3G", 9, 7)
        mf.calc_energy(_o2_frame())
        assert mf.converged()
        td = TDDFT(mf)
        with pytest.raises(RuntimeError, match=r"molpy\.Frame"):
            mf.calc_energy(object())
        with pytest.raises(RuntimeError, match="converged UKS"):
            td.solve(1)

    def test_run_rejects_uks_gga(self):
        mf = UKS("STO-3G", 9, 7, "PBE")
        mf.set_init_guess("minao")
        mf.calc_energy(_o2_frame())
        assert mf.converged()
        with pytest.raises(RuntimeError, match="only LSDA"):
            TDDFT(mf).solve(1)

    @pytest.mark.parametrize("response_type", [TDDFT, UKSTDDFT])
    def test_run_uks_retains_reference_and_combines_spin_blocks(self, response_type):
        mf = UKS("STO-3G", 9, 7, "LSDA", tol=1e-12, max_iter=200)
        td = response_type(mf=mf)
        mf.set_init_guess("minao")
        mf.set_grid("Fine")
        mf.calc_energy(_o2_frame())
        assert mf.converged()
        del mf
        gc.collect()
        for count in (0, 31):
            with pytest.raises(ValueError, match="n_states"):
                td.solve(count)
        result = td.solve(30, channel=ExcitationChannel.triplet)
        assert isinstance(result, ExcitedStatesResult)
        assert result.channel == ExcitationChannel.singlet
        assert not result.tda and result.alda
        e, f, mu = result.energy_ev, result.oscillator_strength, result.transition_dipole_au
        del result
        assert e.shape == f.shape == (30,) and mu.shape == (30, 3)
        again = td.solve(30)
        np.testing.assert_allclose(e, again.energy_ev, atol=1e-12, rtol=0)
        # Degenerate roots can rotate between solves.
        for old, new in (
            (e, again.energy_ev),
            (f, again.oscillator_strength),
            (mu, again.transition_dipole_au),
        ):
            assert np.isfinite(old).all() and not np.shares_memory(old, new)

    def test_run_requires_convergence(self):
        mf = RKS("STO-3G", "PBE", max_iter=1)
        td = TDDFT(mf)
        with pytest.raises(RuntimeError, match="no SCF result"):
            td.solve(1)
        mf.calc_energy(_h2o_pyscf_frame())
        assert not mf.converged()
        with pytest.raises(RuntimeError, match="no SCF result"):
            td.solve(1)

    def test_run_rejects_range_separation(self):
        with pytest.raises(ValueError, match="range-separated"):
            TDDFT(RKS("STO-3G", "CAMB3LYP")).solve(1)

    @pytest.fixture(scope="class")
    @staticmethod
    def response():
        from atomiverse.scf import TDDFT

        mf = RKS("STO-3G", "PBE", tol=1e-12)
        mf.set_grid("Fine")
        mf.calc_energy(_make_frame([1, 1], [1.008, 1.008], [(0, 0, 0), (0, 0, 0.74)]))
        return TDDFT(mf)

    def test_run_rejects_invalid_count(self, response):
        for count in (0, 2):
            with pytest.raises(ValueError, match="n_states"):
                response.solve(count)

    def test_run_retains_reference_and_returns_owned_arrays(self, response):
        result = response.solve(1)
        assert isinstance(result, ExcitedStatesResult)
        assert result.channel == ExcitationChannel.singlet
        assert not result.tda and not result.alda
        e, f, mu = result.energy_ev, result.oscillator_strength, result.transition_dipole_au
        del result
        dark = response.solve(1, channel=ExcitationChannel.triplet)
        assert dark.channel == ExcitationChannel.triplet
        assert not dark.oscillator_strength.any() and not dark.transition_dipole_au.any()
        assert e.shape == f.shape == (1,) and mu.shape == (1, 3)
        assert e[0] > 0 and f[0] > 0
        assert f[0] == pytest.approx(2 * e[0] * (mu[0] @ mu[0]) / (3 * _HARTREE_IN_EV))


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestCPCM:
    # PySCF 2.15.1, Cartesian RHF/STO-3G at _h2o_pyscf_frame(), eps=78.4,
    # SWIG 302, H/O radii 1.2*(1.10,1.52) Å. Gaussian surface charges.
    # Both SCF thresholds 1e-11. PySCF PCM at optical eps with the slow
    # charges in hcore and nuclear energy. e_tot and the optical solvent
    # term plus q_slow @ (V - V0/2), both in Hartree.
    @pytest.mark.parametrize(
        "charge,optical,total,solvent",
        [
            (2, 1.78, -73.87286997073805, -0.2590234201205207),
            (0, 1.78, -74.9691489955665, -0.006425527923863949),
            (2, 78.4, -74.1818791089666, -0.5680846213839983),
            (2, 1.0, -73.62624803373268, -0.012365522867735035),
        ],
    )
    def test_vertical_free_energy(self, charge, optical, total, solvent):
        reference = atv.scf.CPCM("STO-3G", max_iter=150)
        target = atv.scf.CPCM("STO-3G", charge=charge, max_iter=150)
        for method in (reference, target):
            method.set_convergence(1e-11, residual=1e-11)
        assert reference.calc_energy(_h2o_pyscf_frame()).converged
        assert reference.eps_optical is None
        target.set_nonequilibrium(reference, eps_optical=optical)
        assert target.eps_optical == optical
        with pytest.raises(AttributeError):
            target.eps_optical = optical
        assert reference.energy() == pytest.approx(-74.96914899556654, abs=1e-9, rel=0)
        assert reference.e_solvent() == pytest.approx(-0.006425527923838733, abs=1e-9, rel=0)
        del reference
        for _ in range(2):
            frame = _h2o_pyscf_frame()
            result = target.calc_energy(frame)
            assert result.converged and target.converged()
            assert result.energy_ha == target.energy()
            assert target.energy() == pytest.approx(total, abs=1e-9, rel=0)
            assert target.e_solvent() == pytest.approx(solvent, abs=1e-9, rel=0)
            assert frame.meta["energy"] == pytest.approx(target.energy() * _HARTREE_IN_EV, abs=1e-9, rel=0)

    def test_frozen_cavity(self):
        reference = atv.scf.CPCM("STO-3G")
        target = atv.scf.CPCM("6-31G")
        assert reference.calc_energy(_h2o_pyscf_frame()).converged
        assert target.calc_energy(_h2o_pyscf_frame()).converged
        target.set_nonequilibrium(reference, 1.78)
        assert not target.converged() and target.iterations() == 0
        for read in (target.energy, target.e_solvent):
            with pytest.raises(RuntimeError, match="converged"):
                read()
        with pytest.raises(ValueError, match="radii_scale"):
            target.set_radii_scale(1.3)
        with pytest.raises(ValueError, match="forces"):
            target.calc_forces(_h2o_pyscf_frame())
        for key, values in (
            ("x", [0.1, 0.1, 0.1]),
            ("y", [0, -0.7572, 0.7572]),
            ("atomic_number", [6, 1, 1]),
        ):
            frame = _h2o_pyscf_frame()
            frame["atoms"][key] = np.array(values, dtype=np.uint32 if key == "atomic_number" else float)
            with pytest.raises(ValueError, match="ordered nuclei"):
                target.calc_energy(frame)
            assert not target.converged()
        assert target.calc_energy(_h2o_pyscf_frame()).converged
        with pytest.raises(ValueError, match="equilibrium"):
            reference.set_nonequilibrium(target, 1.78)
        for change, value in ((reference.set_convergence, 1e-10), (reference.set_radii_scale, 1.3)):
            change(value)
            assert not reference.converged() and reference.iterations() == 0
            for read in (reference.energy, reference.e_solvent):
                with pytest.raises(RuntimeError, match="converged"):
                    read()
            with pytest.raises(RuntimeError, match="converged"):
                target.set_nonequilibrium(reference, 1.78)
            assert reference.calc_energy(_h2o_pyscf_frame()).converged
        with pytest.raises(ValueError, match="radii_scale"):
            target.set_nonequilibrium(reference, 1.78)
        assert target.calc_energy(_h2o_pyscf_frame()).converged

    def test_invalid_reference_and_dielectric(self):
        reference = atv.scf.CPCM("STO-3G")
        target = atv.scf.CPCM("STO-3G")
        short = atv.scf.CPCM("STO-3G", max_iter=1)
        assert not short.calc_energy(_h2o_pyscf_frame()).converged
        with pytest.raises(RuntimeError, match="converged"):
            target.set_nonequilibrium(short, 1.78)
        reference.calc_energy(_h2o_pyscf_frame())
        for optical in [0.99, 78.5, math.inf, math.nan]:
            with pytest.raises(ValueError, match="eps_optical"):
                target.set_nonequilibrium(reference, optical)
        with pytest.raises(ValueError, match="static eps"):
            atv.scf.CPCM("STO-3G", eps=4).set_nonequilibrium(reference, 1.78)
        with pytest.raises(RuntimeError):
            reference.calc_energy(molpy.Frame())
        with pytest.raises(RuntimeError, match="converged"):
            target.set_nonequilibrium(reference, 1.78)

    @pytest.mark.parametrize(
        "name,spins,xc",
        [("CPCM", (), ()), ("UHFCPCM", (5, 4), ()), ("RKSCPCM", (), ("PBE",)), ("UKSCPCM", (5, 4), ("PBE",))],
    )
    def test_read_only_settings(self, name, spins, xc):
        method = getattr(atv.scf, name)("STO-3G", *spins, *xc, charge=1, tol=1e-8, max_iter=42)
        assert (method.basis, method.charge, method.max_iter) == ("STO-3G", 1, 42)
        assert (method.tol, method.residual_tol) == (1e-8, math.sqrt(1e-8))
        method.set_convergence(1e-10, residual=1e-7)
        assert (method.tol, method.residual_tol) == (1e-10, 1e-7)
        method.set_convergence(1e-12)
        assert (method.tol, method.residual_tol) == (1e-12, math.sqrt(1e-12))
        method.set_damping(0.25)
        method.set_diis(6, start=3)
        assert (method.damping, method.diis_history, method.diis_start) == (0.25, 6, 3)
        settings = ["basis", "charge", "max_iter", "tol", "residual_tol", "damping", "diis_history", "diis_start"]
        if spins:
            assert (method.n_alpha, method.n_beta) == spins
            settings.extend(("n_alpha", "n_beta"))
        for attr in settings:
            with pytest.raises(AttributeError):
                setattr(method, attr, getattr(method, attr))

    # PySCF 2.15.1 PCM, e_tot and scf_summary["e_solvent"] in Ha. Neutral
    # RKS water (MINAO) and doublet UKS OH (C2v, core guess, no spin breaking).
    # PBE and PBE0, Cartesian 6-31G*, level 3 Treutler/Bragg, original Becke, NWChem
    # pruning, small_rho_cutoff=0. SWIG order 29, scale 1.2, zero probe,
    # DIIS(8,1), tol 1e-11, gradient 1e-9/sqrt(2). Coordinates in Å below.
    @pytest.mark.parametrize(
        "ks,spins,xc,eps,pins",
        [
            (
                "RKS",
                (),
                "PBE",
                78.4,
                ((-76.33188901317384, -0.011108175396364592), (-76.3320919472615, -0.011137901046742537)),
            ),
            (
                "RKS",
                (),
                "PBE0",
                78.4,
                ((-76.33622622619511, -0.011740809330249461), (-76.33554482897289, -0.01181778702702773)),
            ),
            ("RKS", (), "PBE", 1, ((-76.32184520370646, 0), (-76.3220345602545, 0))),
            (
                "UKS",
                (5, 4),
                "PBE",
                78.4,
                ((-75.64304174052087, -0.007391048157942892), (-75.64340581342613, -0.007470143862985933)),
            ),
            (
                "UKS",
                (5, 4),
                "PBE0",
                78.4,
                ((-75.64994977596932, -0.007837577314760091), (-75.64968273183693, -0.007965034132561104)),
            ),
            ("UKS", (5, 4), "PBE", 1, ((-75.63644317935756, 0), (-75.63677964913026, 0))),
        ],
    )
    def test_ks_calc_energy(self, ks, spins, xc, eps, pins):
        if spins:
            frames = [_make_frame([8, 1], [15.999, 1.008], [(0, 0, 0), (0, 0, z)]) for z in (0.970, 1.000)]
        else:
            frames = [
                _h2o_pyscf_frame(),
                _make_frame(
                    [8, 1, 1], [15.999, 1.008, 1.008], [(0, 0, 0.1173), (0, 0.7872, -0.4692), (0, -0.7872, -0.4692)]
                ),
            ]
        method = getattr(atv.scf, ks + "CPCM")("6-31G*", *spins, xc, eps=eps)
        assert (method.xc, method.grid, method.eps, method.radii_scale) == (xc, "Fine", eps, 1.2)
        assert (method.tol, method.max_iter) == (1e-11, 200)

        def configure_scf(solver):
            solver.set_convergence(1e-11, residual=1e-9)
            solver.set_damping(0.0)
            solver.set_diis(8, 1)

        configure_scf(method)
        for index in (0, 1, 0) if eps != 1 else (0, 1):
            frame = frames[index]
            total, reaction = pins[index]
            result = method.calc_energy(frame)
            assert result.converged and method.converged()
            assert (result.energy_ha, method.energy(), method.e_solvent()) == pytest.approx(
                (total, total, reaction), abs=1e-8, rel=0
            )
            assert frame.meta["energy"] / _HARTREE_IN_EV == pytest.approx(total, abs=1e-8, rel=0)
            if eps == 1:
                assert method.e_solvent() == 0
                gas = getattr(atv.scf, ks)("6-31G*", *spins, xc, tol=1e-11, max_iter=200)
                configure_scf(gas)
                assert gas.calc_energy(frame).converged
                assert method.energy() == pytest.approx(gas.energy(), abs=1e-8, rel=0)

    @pytest.mark.parametrize("name,spins", [("RKSCPCM", ()), ("UKSCPCM", (5, 4))])
    def test_ks_grid_and_results(self, name, spins):
        owner = getattr(atv.scf, name)
        with pytest.raises(ValueError, match="functional"):
            owner("STO-3G", *spins, "unknown")
        method = owner("STO-3G", *spins, xc="PBE", charge=int(bool(spins)))
        assert not hasattr(method, "calc_forces")
        for attr in ("xc", "grid", "n_radial", "n_angular"):
            with pytest.raises(AttributeError):
                setattr(method, attr, getattr(method, attr))
        frame = _h2o_pyscf_frame()
        assert method.calc_energy(frame).converged
        energy = method.energy()
        for args, message in [(("bad",), "SG0"), ((0, 302), "at least 1"), ((50, 301), "Lebedev.*301")]:
            with pytest.raises(ValueError, match=message):
                method.set_grid(*args)
            assert method.grid == "Fine" and method.energy() == energy
        method.set_grid("SG1")
        assert method.grid == "SG1" and not method.converged() and method.iterations() == 0
        with pytest.raises(RuntimeError, match="converged"):
            method.e_solvent()
        assert method.calc_energy(frame).converged
        method.set_grid(n_radial=50, n_angular=302)
        assert (method.grid, method.n_radial, method.n_angular) == ("SG0", 50, 302)
        assert not method.converged() and method.iterations() == 0
        assert method.calc_energy(frame).converged
        method.set_radii_scale(1.1)
        assert method.radii_scale == 1.1 and not method.converged()
        assert method.calc_energy(frame).converged
        with pytest.raises(RuntimeError, match=r"expected a molpy\.Frame"):
            method.calc_energy(object())
        assert not method.converged() and method.iterations() == 0
        for read in (method.energy, method.e_solvent):
            with pytest.raises(RuntimeError, match="converged"):
                read()

    def test_ks_rejects_incompatible_counts(self):
        with pytest.raises(ValueError, match="n_alpha"):
            atv.scf.UKSCPCM("STO-3G", -1, 4, "PBE")
        with pytest.raises(ValueError, match="occupation"):
            atv.scf.UKSCPCM("STO-3G", 5, 4, "PBE").calc_energy(_h2o_pyscf_frame())
        with pytest.raises(ValueError, match="occupation"):
            atv.scf.RKSCPCM("STO-3G", "PBE", charge=1).calc_energy(_h2o_pyscf_frame())

    # PySCF 2.15.1 PCM, e_tot and scf_summary["e_solvent"], Cartesian 6-31G*,
    # SWIG order 29, eps 78.4, scale 1.2, zero probe. Core guess, no spin breaking,
    # DIIS(8,1), tol 1e-11, gradient 1e-9/sqrt(2). C2v selects one OH π orbital.
    @pytest.mark.parametrize(
        "case,charge,beta,total,solvent",
        [
            ("OH", 0, 4, -75.38989721590909, -0.008636164238728096),
            ("H2O+", 1, 4, -75.76034405731859, -0.14890590429048436),
            ("H2O", 0, 5, -76.02209801044455, -0.012745100757366255),
        ],
    )
    def test_uhf_calc_energy(self, case, charge, beta, total, solvent):
        frame = _make_frame([8, 1], [15.999, 1.008], [(0, 0, 0), (0, 0, 0.970)]) if case == "OH" else _h2o_pyscf_frame()
        method = atv.scf.UHFCPCM("6-31G*", 5, beta, charge=charge)
        method.set_convergence(1e-11, residual=1e-9)
        method.set_damping(0.0)
        method.set_diis(8, 1)
        result = method.calc_energy(frame)
        assert method.converged() and 0 < method.iterations() <= 200
        assert result.energy_ha == method.energy()
        assert frame.meta["energy"] == pytest.approx(total * _HARTREE_IN_EV, abs=1e-8 * _HARTREE_IN_EV, rel=0)
        energies = method.energy(), method.e_solvent()
        assert energies == pytest.approx((total, solvent), abs=1e-8, rel=0)
        if case == "H2O":
            rhf = atv.scf.CPCM("6-31G*", tol=1e-11, max_iter=200)
            rhf.set_convergence(1e-11, residual=1e-9)
            rhf.calc_energy(frame)
            restricted = rhf.energy(), rhf.e_solvent()
            assert restricted == pytest.approx((-76.02209801044448, -0.012745100756763316), abs=1e-8, rel=0)
            assert restricted == pytest.approx(energies, abs=1e-8, rel=0)

    def test_uhf_invalidates_on_new_settings_and_failed_runs(self):
        with pytest.raises(ValueError, match="n_alpha"):
            atv.scf.UHFCPCM("STO-3G", -1, 4)
        method = atv.scf.UHFCPCM("STO-3G", 5, 4, charge=1)
        assert (method.eps, method.radii_scale) == (78.4, 1.2)
        for attr in ("eps", "radii_scale"):
            with pytest.raises(AttributeError):
                setattr(method, attr, 2.0)
        frame = _h2o_pyscf_frame()
        for change, args in [
            (method.set_radii_scale, (1.1,)),
            (method.set_convergence, (1e-10,)),
            (method.set_damping, (0.0,)),
            (method.set_diis, (8, 1)),
        ]:
            assert method.calc_energy(frame).converged
            change(*args)
            assert not method.converged() and method.iterations() == 0
            with pytest.raises(RuntimeError, match="converged"):
                method.e_solvent()
        assert method.calc_energy(frame).converged
        with pytest.raises(ValueError, match="occupation"):
            method.calc_energy(_o2_frame())
        assert not method.converged() and method.iterations() == 0
        for read in (method.energy, method.e_solvent):
            with pytest.raises(RuntimeError, match="converged"):
                read()
        assert method.calc_energy(frame).converged
        with pytest.raises(RuntimeError, match=r"expected a molpy\.Frame"):
            method.calc_energy(object())
        assert not method.converged()

    @pytest.mark.parametrize(
        "name,args,charge", [("UHFCPCM", (5, 4), 1), ("RKSCPCM", ("PBE",), 0), ("UKSCPCM", (5, 4, "PBE"), 1)]
    )
    def test_unconverged_run_has_no_energy(self, name, args, charge):
        method = getattr(atv.scf, name)("6-31G*", *args, charge=charge, max_iter=1)
        result = method.calc_energy(_h2o_pyscf_frame())
        assert not result.converged and not method.converged()
        assert result.iterations == method.iterations() == 1
        for read in (method.energy, method.e_solvent):
            with pytest.raises(RuntimeError, match="converged"):
                read()

    def test_uhf_unit_dielectric(self):
        frame = _h2o_pyscf_frame()
        gas = atv.scf.UHF("STO-3G", 5, 4, charge=1, tol=1e-11, max_iter=200)
        vacuum = atv.scf.UHFCPCM("STO-3G", 5, 4, charge=1, eps=1)
        assert gas.calc_energy(frame).converged and vacuum.calc_energy(frame).converged
        assert vacuum.e_solvent() == 0
        assert vacuum.energy() == pytest.approx(gas.energy(), abs=1e-9, rel=0)

    @pytest.mark.parametrize("value", [0, -1, math.inf, math.nan])
    def test_invalid_solvent(self, value):
        from atomiverse.scf import CPCM

        with pytest.raises(ValueError, match="eps"):
            CPCM("STO-3G", eps=value)
        method = CPCM("STO-3G", eps=4.0)
        with pytest.raises(ValueError, match="radii_scale"):
            method.set_radii_scale(value)
        method.set_radii_scale(1.1)
        assert (method.eps, method.radii_scale) == (4.0, 1.1)

    def test_run_updates_frame_and_solvent(self):
        from atomiverse import scf
        from atomiverse.scf import CPCM

        assert scf.CPCM is CPCM
        method = CPCM("6-31G*", tol=1e-10)
        for _ in range(2):
            frame = _h2o_pyscf_frame()
            method.calc_energy(frame)
            assert method.converged() and 0 < method.iterations() <= 100
            assert math.isfinite(method.e_solvent()) and method.e_solvent() < 0
            assert math.isfinite(method.energy())
            assert frame.meta["energy"] == pytest.approx(method.energy() * _HARTREE_IN_EV, abs=1e-9)

    def test_calc_forces_is_the_energy_slope(self):
        from atomiverse.scf import CPCM

        def hydroxide(x):
            return _make_frame([8, 1], [15.999, 1.008], [(0, 0, 0), (x, 0, 0)])

        method = CPCM("STO-3G", charge=-1, tol=1e-12)
        h = 1e-3
        energies = []
        for x in (0.95 - h, 0.95 + h):
            frame = hydroxide(x)
            method.calc_energy(frame)
            energies.append(frame.meta["energy"])
        frame = hydroxide(0.95)
        forces = method.calc_forces(frame)
        assert method.converged() and method.e_solvent() < 0
        assert forces.shape == (2, 3)
        assert forces[1, 0] == pytest.approx((energies[0] - energies[1]) / (2 * h), abs=1e-4)
        np.testing.assert_allclose(forces.sum(axis=0), 0, atol=1e-5)
        np.testing.assert_array_equal(frame["atoms"]["fx"], forces[:, 0])

    def test_failed_run_invalidates_previous_result(self):
        from atomiverse.scf import CPCM

        method = CPCM("STO-3G")
        method.calc_energy(_h2o_pyscf_frame())
        assert method.converged()
        radical = _make_frame([7, 1, 1], [14.007, 1.008, 1.008], [(0, 0, 0), (0, 0, 1), (1, 0, 0)])
        with pytest.raises(ValueError, match="occupation"):
            method.calc_energy(radical)
        assert not method.converged()
        assert method.iterations() == 0
        for read in (method.energy, method.e_solvent):
            with pytest.raises(RuntimeError, match="converged"):
                read()
        method.calc_energy(_h2o_pyscf_frame())
        assert method.converged() and method.e_solvent() < 0

    def test_unit_dielectric_recovers_gas_phase(self):
        from atomiverse.scf import CPCM

        frame = _h2o_pyscf_frame()
        gas = RHF("STO-3G")
        vacuum = CPCM("STO-3G", eps=1)
        gas.calc_energy(frame)
        vacuum.calc_energy(frame)
        assert gas.converged() and vacuum.converged()
        assert vacuum.e_solvent() == 0
        assert vacuum.energy() == pytest.approx(gas.energy(), abs=1e-9)
        target = CPCM("STO-3G", eps=1)
        target.set_nonequilibrium(vacuum, 1)
        assert target.calc_energy(frame).converged
        assert target.e_solvent() == 0
        assert target.energy() == pytest.approx(gas.energy(), abs=1e-9)


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
@pytest.mark.parametrize("name,count", [("MKCharges", 364), ("ChelpgCharges", 8485)])
def test_esp_grid_and_fit(name, count):
    from atomiverse import scf

    model = getattr(scf, name)()
    water = _h2o_pyscf_frame()
    assert np.shape(model.grid(water)) == (count, 3)
    rhf = RHF("6-31G*", tol=1e-12, max_iter=200)
    rhf.set_convergence(rhf.tol, residual=1e-11)
    with pytest.raises(RuntimeError, match="converged"):
        model.fit(rhf, water)
    rhf.calc_energy(water)
    state = rhf.energy(), rhf.iterations(), water.meta["energy"]
    oxygen, h1, h2 = model.fit(rhf, water)
    assert oxygen < 0 < min(h1, h2)
    assert abs(oxygen + h1 + h2) <= 1e-10
    assert abs(h1 - h2) <= 2e-3
    assert state == (rhf.energy(), rhf.iterations(), water.meta["energy"])
    with pytest.raises(RuntimeError):
        rhf.calc_energy(molpy.Frame())
    with pytest.raises(RuntimeError, match="converged"):
        model.fit(rhf, water)
    short = RHF("STO-3G", max_iter=1)
    short.calc_energy(water)
    assert not short.converged()
    with pytest.raises(RuntimeError, match="converged"):
        model.fit(short, water)


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
@pytest.mark.parametrize("name", ["MKCharges", "ChelpgCharges"])
def test_esp_grid_rejects_invalid_sites(name):
    from atomiverse import scf

    model = getattr(scf, name)()
    with pytest.raises(ValueError, match="Bondi"):
        model.grid(_make_frame([3], [6.94], [(0, 0, 0)]))
    with pytest.raises(RuntimeError):
        model.grid(molpy.Frame())
    with pytest.raises(RuntimeError, match=r"atoms\.x.*missing or empty"):
        model.grid(_make_frame([], [], []))
    for xyz in [(np.nan, 0, 0), (0, np.inf, 0), (0, 0, -np.inf)]:
        with pytest.raises(ValueError, match="coordinates must be finite"):
            model.grid(_make_frame([1], [1.008], [xyz]))


# PySCF 2.15.1 kernel and negative grad.kernel, PBE Cartesian STO-3G,
# level 3, small_rho_cutoff=0, grid_response=True, thresholds below.
# dftd4 4.3.1 get_dispersion, EEQ PBE BJ defaults, s9=0 and 1.
# Coordinates in Å converted with _ANGSTROM_IN_BOHR. Each row of the
# table holds Z, xyz, bare forces and the two D4 gradients (Ha/Bohr).
@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestKSDispersion:
    @pytest.mark.parametrize(
        "start,stop,charge,spin,bare,pair,atm",
        [
            pytest.param(0, 3, 0, 0, -75.22556669754539, -0.00019530375269400597, -0.00019530371933102527, id="water"),
            pytest.param(
                3, 8, 1, 0, -56.12409686382772, -0.00039341842784026065, -0.00039341396594962493, id="ammonium"
            ),
            pytest.param(8, 11, 0, 1, -55.04680799087113, -0.00023109824501893039, -0.0002310981919259431, id="NH2"),
            pytest.param(
                11, 14, 1, 1, -74.86989631564103, -0.00009843627678665775, -0.00009843624342367707, id="water+"
            ),
            pytest.param(14, 20, 0, 0, -150.44888149662128, -0.0009771901016828637, -0.0009770344136827323, id="dimer"),
        ],
    )
    def test_energy_and_forces(self, start, stop, charge, spin, bare, pair, atm):
        rows = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/ks_d4.npy")[start:stop]
        numbers = rows[:, 0].astype(int).tolist()
        masses = {1: 1.008, 7: 14.007, 8: 15.999}
        frame = _make_frame(numbers, [masses[z] for z in numbers], rows[:, 1:4].tolist())
        f0, grad_pair, grad_atm = np.split(rows[:, 4:], 3, axis=1)
        if spin:
            method = atv.scf.UKS("STO-3G", 5, 4, "PBE", charge=charge, max_iter=200)
        else:
            method = atv.scf.RKS("STO-3G", "PBE", charge=charge, max_iter=200)
        method.set_grid("Fine")
        method.set_convergence(1e-11, residual=1e-9)
        d4 = atv.scf.D4()
        d4.set_charge(charge)

        def check_energy(correction):
            assert method.converged()
            assert method.energy_disp() == pytest.approx(correction, abs=1e-12, rel=0)
            assert method.energy() == pytest.approx(bare + correction, abs=1e-8, rel=0)
            for key in ("energy", "energy_electronic"):
                assert frame.meta[key] / _HARTREE_IN_EV == pytest.approx(bare + correction, abs=1e-8, rel=0)

        def columns():
            return np.column_stack([frame["atoms"][f"f{axis}"] for axis in "xyz"])

        def solve(correction, gradient):
            previous = columns()
            assert method.calc_energy(frame).energy_ha == pytest.approx(bare + correction, abs=1e-8, rel=0)
            check_energy(correction)
            np.testing.assert_array_equal(columns(), previous)
            forces = method.calc_forces(frame)
            check_energy(correction)
            np.testing.assert_array_equal(columns(), forces)
            actual = forces / _HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM
            np.testing.assert_allclose(actual, f0 - gradient, atol=1e-6, rtol=0)
            return actual

        for axis in "xyz":
            frame["atoms"].insert(f"f{axis}", np.full(len(rows), 42.0))
        uncorrected = solve(0, 0)
        method.set_dispersion(dispersion=d4)
        two = solve(pair, grad_pair)
        np.testing.assert_allclose(two - uncorrected, -grad_pair, atol=1e-6, rtol=0)
        energy_pair = method.energy_disp()
        d4.set_three_body(1)
        method.set_dispersion(d4)
        three = solve(atm, grad_atm)
        np.testing.assert_allclose(three - uncorrected, -grad_atm, atol=1e-6, rtol=0)
        assert method.energy_disp() - energy_pair == pytest.approx(atm - pair, abs=1e-12, rel=0)
        np.testing.assert_allclose(three - two, grad_pair - grad_atm, atol=1e-10, rtol=0)
        method.set_dispersion(None)
        assert method.energy_disp() == pytest.approx(atm, abs=1e-12, rel=0)
        solve(0, 0)
        assert method.energy_disp() == 0

    @pytest.mark.parametrize("charge", [0, 1])
    def test_set_dispersion_snapshot_and_charge(self, charge):
        method = atv.scf.UKS("STO-3G", 5, 4, "PBE", charge=1) if charge else atv.scf.RKS("STO-3G", "PBE")
        assert method.dispersion is None
        d4 = atv.scf.D4()
        d4.set_charge(charge)
        method.set_dispersion(d4)
        d4.set_charge(charge + 1)
        method.dispersion.set_three_body(1)
        with pytest.raises(AttributeError):
            method.dispersion = None
        method.calc_energy(_h2o_pyscf_frame())
        before = method.energy_disp()
        with pytest.raises(ValueError, match="set_charge"):
            method.set_dispersion(d4)
        assert method.dispersion.charge == charge
        assert method.dispersion.s9 == 0
        assert method.energy_disp() == before
        diagnostic = method.spin_square if charge else method.grid_electrons
        assert np.isfinite(diagnostic())
        method.set_dispersion(None)
        assert method.dispersion is None
        with pytest.raises(RuntimeError, match="converged"):
            diagnostic()


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestD4:
    def test_constructor(self):
        from atomiverse.scf import D4

        assert atv.scf.D4 is D4
        defaults = D4()
        params = {
            "s6": 1,
            "s8": 0.95948085,
            "a1": 0.38574991,
            "a2": 4.80688534,
            "ga": 3,
            "gc": 2,
            "wf": 6,
            "charge": 0,
            "s9": 0,
        }
        custom = D4()
        custom.set_damping(s6=2, s8=3, a1=4, a2=5)
        custom.set_reference_weighting(ga=6, gc=7, wf=8)
        custom.set_charge(9)
        custom.set_three_body(10)
        for i, (key, value) in enumerate(params.items(), 2):
            assert getattr(defaults, key) == value
            assert getattr(custom, key) == i
            with pytest.raises(AttributeError):
                setattr(custom, key, value)

    def test_forces_preserve_geometry_and_outlive_frame(self):
        from atomiverse.scf import D4

        xyz = [(0, 0, 0), (0.76, 0, 0.59), (-0.75, 0, 0.58)]
        frame = _make_frame([8, 1, 1], [16, 1, 1], xyz)
        d4 = D4()
        d4.set_three_body(1)
        assert d4.calc_energy(frame) < 0
        forces = d4.calc_forces(frame)
        assert forces.shape == (3, 3)
        assert forces.dtype == np.float64
        for i, axis in enumerate("xyz"):
            np.testing.assert_array_equal(frame["atoms"][axis], np.asarray(xyz)[:, i])
        assert "fx" not in frame["atoms"]
        assert "energy" not in frame.meta
        reverse = d4.calc_forces(_make_frame([1, 1, 8], [1, 1, 16], xyz[::-1]))
        del frame, d4
        gc.collect()
        assert np.any(forces)
        np.testing.assert_allclose(forces, reverse[::-1], atol=1e-15, rtol=0)

    def test_single_atom(self):
        from atomiverse.scf import D4

        frame = _make_frame([1], [1], [(0, 0, 0)])
        assert D4().calc_energy(frame) == 0
        np.testing.assert_array_equal(D4().calc_forces(frame), np.zeros((1, 3)))

    def test_coincident_atoms(self):
        from atomiverse.scf import D4

        frame = _make_frame([1, 1, 8], [1, 1, 16], [(0, 0, 0), (0, 0, 0), (0, 1, 0)])
        d4 = D4()
        for method in (d4.calc_energy, d4.calc_forces):
            with pytest.raises(RuntimeError, match="D4: coincident atomic positions"):
                method(frame)

    def test_empty_frame_rejected_by_exchange(self):
        from atomiverse.scf import D4

        frame = _make_frame([], [], [])
        d4 = D4()
        for method in (d4.calc_energy, d4.calc_forces):
            with pytest.raises(RuntimeError, match=r"atoms\.x.*missing or empty"):
                method(frame)

    def test_frame_length_units(self):
        from atomiverse.scf import D4

        angstrom = _make_frame([1, 1], [1, 1], [(0, 0, 0), (1, 0, 0)])
        si = _make_frame([1, 1], [1, 1], [(0, 0, 0), (1e-10, 0, 0)])
        si.meta["units_style"] = "si"
        d4 = D4()
        assert d4.calc_energy(si) == pytest.approx(d4.calc_energy(angstrom), abs=1e-15)
        np.testing.assert_allclose(d4.calc_forces(si), d4.calc_forces(angstrom), atol=1e-15, rtol=0)

    @pytest.mark.parametrize("z", [0, 95])
    def test_unsupported_species(self, z):
        from atomiverse.scf import D4

        frame = _make_frame([z], [1], [(0, 0, 0)])
        d4 = D4()
        for method in (d4.calc_energy, d4.calc_forces):
            with pytest.raises(RuntimeError, match=f"D4: element Z={z} "):
                method(frame)


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
def test_uks_delta_scf_recovers_after_invalid_target():
    frame = _h2o_pyscf_frame()
    method = UKS("STO-3G", 5, 5, "LSDA", tol=1e-12, max_iter=200)
    method.set_grid("Fine")
    method.set_init_guess("minao")
    method.set_damping(0.0)
    first = method.delta_scf(frame, from_mo=4, to_mo=5)
    snapshot = method.occupations_alpha
    energy = frame.meta["energy"]
    with pytest.raises((ValueError, IndexError), match="index out of range"):
        method.delta_scf(frame, 4, 99)
    assert frame.meta["energy"] == energy
    with pytest.raises(RuntimeError, match="converged"):
        _ = method.occupations_alpha
    repeat = method.delta_scf(frame, 4, 5)
    assert repeat.delta_e_ev == pytest.approx(first.delta_e_ev, abs=1e-9)
    np.testing.assert_array_equal(snapshot, method.occupations_alpha)
    assert method.occupations_beta.sum() == 5


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestComplexGHF:
    def test_constructor_read_only_settings(self):
        method = atv.scf.ComplexGHF("6-31G*", charge=1, tol=1e-12, max_iter=15, x2c=False)
        assert method.basis == "6-31G*"
        assert method.charge == 1
        assert method.tol == 1e-12
        assert method.residual_tol == 1e-6
        assert method.max_iter == 15
        assert not method.x2c
        with pytest.raises(AttributeError):
            method.x2c = True
        with pytest.raises(ValueError, match="residual"):
            atv.scf.ComplexGHF("STO-3G", residual=0.0)

    def test_calc_energy_requires_unmixed_residual(self):
        # Neutral HCl, Cartesian 6-31G*, contracted X2C-1e. With a loose
        # energy threshold both changes pass by step three. Only the
        # occupied–virtual threshold differs between the two solves.
        frame = _make_frame([17, 1], [35.45, 1.008], [(0.0, 0.0, 0.0), (0.0, 0.0, 1.275)])
        loose = atv.scf.ComplexGHF("6-31G*", tol=10.0, max_iter=3, residual=10.0)
        assert loose.calc_energy(frame).iterations == 3
        strict = atv.scf.ComplexGHF("6-31G*", tol=10.0, max_iter=3, residual=1e-8)
        with pytest.raises(RuntimeError, match="did not converge in 3 iterations"):
            strict.calc_energy(frame)

    def test_calc_energy_publishes_result(self):
        # PySCF 2.15.1 direct GHF, neutral HCl 1.275 Å, Cartesian 6-31G*,
        # contracted X2C-1e, hcore guess, conv_tol=1e-11, conv_tol_grad=1e-8.
        frame = _make_frame([17, 1], [35.45, 1.008], [(0.0, 0.0, 0.0), (0.0, 0.0, 1.275)])
        method = atv.scf.ComplexGHF("6-31G*", tol=1e-11, max_iter=100, residual=1e-8)
        assert method.residual_tol == 1e-8
        result = method.calc_energy(frame)
        assert isinstance(result, atv.scf.EnergyResult)
        assert result.converged
        assert method.iterations == result.iterations > 0
        assert method.energy == result.energy_ha
        assert abs(result.energy_ha + 461.51187816282436) < 1e-8
        assert abs(frame.meta["energy"] / _HARTREE_IN_EV - result.energy_ha) < 1e-10
        assert "fx" not in frame["atoms"]
