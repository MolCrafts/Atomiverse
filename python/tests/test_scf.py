"""Gaussian SCF single-point Python surface tests (spec: py-scf-single-point).

Binds the concrete mean-field methods ``RHF`` / ``UHF`` / ``RKS`` / ``UKS``
as single-point evaluators over a ``molpy.Frame``: ``run(frame)`` writes the
total energy [eV] into ``frame.meta["energy"]``, ``forces(frame)`` returns an
(N, 3) array [eV/Å] and writes ``fx``/``fy``/``fz`` back to the frame, and
``energy()`` / ``converged()`` / ``iterations()`` report the last run
(Hartree / flag / count). Parameters are **constructor arguments** — basis and
functional are strings, there is no Config bag and no factory.

No new oracles: every number below is the value an existing C++ regression
already pins, cited per test. All goldens are hard-coded — nothing here runs
PySCF, reads a file, or touches the network.

===================================  =========================================
Pinned quantity                      Source (hard-coded golden)
===================================  =========================================
E_RHF/STO-3G(H₂O) = −74.961754 Ha    regressions/scf/rhf/REFERENCE.md
                                     (LibreTexts §28.2; window 1e-3 Ha)
E_UHF/6-31G*(N₂⁺) =                  regressions/scf/uhf/REFERENCE.md
  −108.365971102534 Ha               (PySCF 2.14.0, conv_tol 1e-12)
E_B3LYP/def2-SVP(H₂O) =              regressions/scf/rks/
  −76.35814183099154 Ha              REFERENCE.md (PySCF 2.14.0; window 1e-6 Ha)
∂E/∂z(O) = −6.142775911808e-02       regressions/scf/rhf/
  Ha/Bohr                            REFERENCE.md:34 (PySCF 2.14.0 analytic)
===================================  =========================================

Sign convention (verified, not assumed): Atomiverse publishes **forces**
F = −∂E/∂R in eV/Å — see
``regressions/scf/rhf/h2o_rhf_sto3g_grad.cpp:69-73``, which
negates the reported force to recover the PySCF gradient. The pinned oxygen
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

import numpy as np
import pytest
import molpy

from atomiverse._binding import _cpp, extension_available

_HAS_HF: bool = extension_available() and hasattr(_cpp, "RHF")

if _HAS_HF:
    from atomiverse import TDDFT, UKSTDDFT, ExcitationChannel, ExcitedStatesResult
    from atomiverse.scf import RHF, RKS, ROKS, UHF, UKS, UKSTDA
else:  # capability-gated wheel: names resolve to nothing, classes skip
    RHF = RKS = ROKS = UHF = UKS = UKSTDA = TDDFT = UKSTDDFT = None  # type: ignore[misc, assignment]


# ── Unit factors (core/units.h) ─────────────────────────────────────

_HARTREE_IN_EV: float = 27.211386245988  # units::kHartreeInEv
_ANGSTROM_IN_BOHR: float = 1.8897261245650618  # units::kAngstromInBohr
# units::kHartreePerBohrInEvPerAngstrom = 51.422067474673923
_HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM: float = _HARTREE_IN_EV * _ANGSTROM_IN_BOHR


# ── Hard-coded goldens + their stated windows ───────────────────────

# regressions/scf/rhf/REFERENCE.md (LibreTexts §28.2, PySCF-checked).
_E_RHF_H2O_STO3G_HA: float = -74.961754
_TOL_RHF_H2O_HA: float = 1.0e-3  # the regression's own milli-Hartree window

# regressions/scf/uhf/REFERENCE.md (PySCF 2.14.0, conv_tol 1e-12).
_E_UHF_N2_CATION_HA: float = -108.365971102534
# The C++ case grades the DERIVED ionization energies at ±1e-3 eV, i.e.
# 1e-3 / 27.211386245988 = 3.7e-5 Ha on the underlying total energies. 1e-4 Ha
# is a deliberately looser band on the raw total energy of the cation alone.
_TOL_UHF_N2_HA: float = 1.0e-4

# regressions/scf/rks/REFERENCE.md (PySCF 2.14.0, ac-006).
_E_RKS_B3LYP_H2O_DEF2SVP_HA: float = -76.35814183099154
_TOL_RKS_B3LYP_HA: float = 1.0e-6  # the regression's own window

# regressions/scf/rhf/REFERENCE.md:34 — PySCF analytic dE/dz on
# oxygen [Ha/Bohr]; F = −∂E/∂R, so the force is positive along +z.
_GRAD_O_Z_HA_PER_BOHR: float = -6.142775911808e-02
_FORCE_O_Z_EV_PER_ANGSTROM: float = (
    -_GRAD_O_Z_HA_PER_BOHR * _HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM
)
_TOL_FORCE_EV_PER_ANGSTROM: float = 1.0e-4  # numerical-force tolerance


# ── Geometries ──────────────────────────────────────────────────────

# regressions/scf/rhf/h2o_rhf_sto3g.cpp:22-26 — derived from the
# citation geometry with the same formulas (R = 0.95 Å, ∠HOH = 104.5°), NOT
# from the rounded table in that case's REFERENCE.md.
_R_OH_ANGSTROM: float = 0.95
_HALF_HOH_RAD: float = 0.5 * 104.5 * math.pi / 180.0
_H_X: float = _R_OH_ANGSTROM * math.sin(_HALF_HOH_RAD)  # 0.7511550950566511
_H_Z: float = _R_OH_ANGSTROM * math.cos(_HALF_HOH_RAD)  # 0.5816064160327268

_BOX_ANGSTROM: float = 20.0  # gas-phase cell; does not enter the isolated SCF


def _make_frame(
    atomic_numbers: list[int],
    masses: list[float],
    xyz: list[tuple[float, float, float]],
) -> "molpy.Frame":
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


def _h2o_libretexts_frame() -> "molpy.Frame":
    """Water at R(O–H) = 0.95 Å / ∠HOH = 104.5° (LibreTexts pin geometry)."""
    return _make_frame(
        [8, 1, 1],
        [15.999, 1.008, 1.008],
        [(0.0, 0.0, 0.0), (_H_X, 0.0, _H_Z), (-_H_X, 0.0, _H_Z)],
    )


def _h2o_pyscf_frame() -> "molpy.Frame":
    """Water at the PySCF oracle preset geometry (`pin_scf.py --geom water`)."""
    return _make_frame(
        [8, 1, 1],
        [15.999, 1.008, 1.008],
        [
            (0.0, 0.0, 0.1173),
            (0.0, 0.7572, -0.4692),
            (0.0, -0.7572, -0.4692),
        ],
    )


def _n2_frame() -> "molpy.Frame":
    """N₂ at the experimental bond length 1.0977 Å (n2_ionization geometry)."""
    return _make_frame([7, 7], [14.007, 14.007], [(0.0, 0.0, 0.0), (0.0, 0.0, 1.0977)])


def _o2_frame() -> "molpy.Frame":
    """O₂ at 1.2075 Å — the triplet ground state, an open-shell UKS smoke."""
    return _make_frame([8, 8], [15.999, 15.999], [(0.0, 0.0, 0.0), (0.0, 0.0, 1.2075)])


@pytest.fixture
def n2_frame() -> "molpy.Frame":
    return _n2_frame()


# ── The module exists on every build (capability in __all__) ────────


# ── RHF: the flagship STO-3G water pin ──────────────────────────────


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestRHF:
    @pytest.mark.parametrize("basis", ["def2-TZVPPD", "def2-TZVPPD-Cartesian"])
    def test_basis_round_trip(self, basis: str) -> None:
        from atomiverse import scf

        assert RHF(basis=basis).basis == basis
        if hasattr(scf, "CudaRHF"):
            assert scf.CudaRHF(basis=basis).basis == basis

    @pytest.fixture(scope="class")
    @staticmethod
    def rhf_h2o() -> tuple["molpy.Frame", "RHF"]:
        """One RHF/STO-3G water single point, shared read-only below.

        Constructor arguments only (iron law 3): ``RHF(basis="STO-3G")``
        carries the documented defaults — charge 0, tol 1e-9 Ha, 100
        iterations.
        """
        frame = _h2o_libretexts_frame()
        method = RHF(basis="STO-3G")
        method.run(frame)
        return frame, method

    def test_converged(self, rhf_h2o: tuple["molpy.Frame", "RHF"]) -> None:
        """The SCF loop reports convergence (no silent non-stationary read)."""
        _, method = rhf_h2o
        assert method.converged() is True

    def test_iterations_positive(self, rhf_h2o: tuple["molpy.Frame", "RHF"]) -> None:
        """``iterations()`` reports the loop count of the last run."""
        _, method = rhf_h2o
        assert method.iterations() > 0

    def test_frame_meta_energy_matches_libretexts_pin(
        self, rhf_h2o: tuple["molpy.Frame", "RHF"]
    ) -> None:
        """``run()`` writes the total energy [eV] to ``frame.meta["energy"]``;
        converted to Hartree it reproduces the −74.961754 Ha pin of
        regressions/scf/rhf/REFERENCE.md within its 1e-3 Ha window."""
        frame, _ = rhf_h2o
        energy_ev = frame.meta["energy"]
        assert isinstance(energy_ev, float)
        assert np.isfinite(energy_ev)
        energy_ha = energy_ev / _HARTREE_IN_EV
        assert energy_ha == pytest.approx(_E_RHF_H2O_STO3G_HA, abs=_TOL_RHF_H2O_HA)

    def test_energy_accessor_is_hartree(
        self, rhf_h2o: tuple["molpy.Frame", "RHF"]
    ) -> None:
        """``energy()`` is the same total energy in **Hartree** (the C++
        ``MeanFieldMethod::energy()`` currency), not eV."""
        _, method = rhf_h2o
        assert method.energy() == pytest.approx(
            _E_RHF_H2O_STO3G_HA, abs=_TOL_RHF_H2O_HA
        )

    def test_no_result_blocks_on_frame(
        self, rhf_h2o: tuple["molpy.Frame", "RHF"]
    ) -> None:
        """Global results ride typed meta — no invented result block."""
        frame, _ = rhf_h2o
        assert "scalars" not in frame.keys()
        assert "stress" not in frame.keys()


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestMulliken:
    def test_ground_state_arrays(self):
        oh = _make_frame([8, 1], [15.999, 1.008], [(0, 0, 0), (0, 0, 0.96966)])
        for mf, frame, spin in (
            (RHF("STO-3G"), _h2o_pyscf_frame(), 0),
            (UHF("STO-3G", 5, 4), oh, 1),
        ):
            mf.run(frame)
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
        mf.forces(_h2o_pyscf_frame())
        assert mf.mulliken()[0].shape == (3,)
        mf.run(_n2_frame())
        assert mf.mulliken()[0].shape == (2,)
        with pytest.raises(RuntimeError, match="molpy.Frame"):
            mf.run(object())
        with pytest.raises(RuntimeError, match="converged"):
            mf.mulliken()

    def test_nonconvergence(self):
        mf = UHF("STO-3G", 9, 7, max_iter=1)
        mf.run(_o2_frame())
        assert not mf.converged()
        with pytest.raises(RuntimeError, match="converged"):
            mf.mulliken()


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestLowdin:
    # PySCF 2.15.1 ordinary Löwdin pins in regressions/scf/properties/REFERENCE.md.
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
    @pytest.mark.parametrize("cuda", [False, True] if _HAS_HF and hasattr(_cpp, "CudaRHF") else [False])
    def test_populations(self, basis, charge, spin, cuda):
        args = (basis, 5, 4) if sum(spin) else (basis,)
        if sum(spin):
            frame = _make_frame([8, 1], [15.999, 1.008], [(0, 0, 0), (0, 0, 0.96966)])
        else:
            frame = _h2o_pyscf_frame()
        if cuda and _cpp._cuda_precision == "single":
            for key in "xyz":
                frame["atoms"][key][:] = np.asarray(frame["atoms"][key], dtype=np.float32)
        cpu = (UHF if sum(spin) else RHF)(*args, tol=1e-12, max_iter=200)
        cpu.conv_tol_grad = 1e-12
        cpu.run(frame)
        assert cpu.converged()
        solver = cpu
        if cuda:
            from atomiverse.scf import CudaRHF, CudaUHF

            solver = (CudaUHF if sum(spin) else CudaRHF)(*args, tol=1e-12, max_iter=200)
            solver.run(frame)
            np.testing.assert_allclose(solver.lowdin_spin(frame), cpu.lowdin_spin(frame), atol=0, rtol=1e-9)
            np.testing.assert_allclose(solver.lowdin_charge(frame), cpu.lowdin_charge(frame), atol=0, rtol=1e-9)
        assert solver.converged()
        energy = frame.meta["energy"]
        atoms = frame["atoms"]
        before = {key: np.array(atoms[key], copy=True) for key in atoms.keys()}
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
        solver.conv_tol_grad = 1e-12
        solver.run(_h2o_pyscf_frame())
        solver.lowdin_spin(_h2o_pyscf_frame())
        frame = _h2o_libretexts_frame()
        solver.run(frame)
        fresh = RHF("STO-3G", tol=1e-12)
        fresh.conv_tol_grad = 1e-12
        fresh.run(frame)
        np.testing.assert_allclose(
            solver.lowdin_charge(frame), fresh.lowdin_charge(frame), atol=1e-10, rtol=0
        )

    def test_ecp_charge_uses_retained_solve(self):
        frame = _make_frame([79, 1], [196.97, 1.008], [(0, 0, 0), (0, 0, 1.524)])
        solver = RHF("def2-SVP", tol=1e-12, max_iter=200)
        solver.ecp = "def2-ECP"
        solver.run(frame)
        assert solver.converged() and solver.electron_count == 20
        solver.ecp = ""  # Only the next solve should change.
        charge = solver.lowdin_charge(frame)
        np.testing.assert_allclose(charge, [0.135546962260, -0.135546962260], atol=1e-6, rtol=0)
        assert abs(charge.sum()) <= 1e-10
        assert (solver.lowdin_spin(frame) == 0).all()
        np.testing.assert_array_equal(frame["atoms"]["atomic_number"], [79, 1])

    @pytest.mark.parametrize("cuda", [False, True] if _HAS_HF and hasattr(_cpp, "CudaRHF") else [False])
    def test_result_lifetime(self, cuda):
        frame = _h2o_pyscf_frame()
        if cuda:
            from atomiverse.scf import CudaRHF

            solver = CudaRHF("STO-3G")
        else:
            solver = RHF("STO-3G")

        def check_unavailable():
            for observe in (solver.lowdin_charge, solver.lowdin_spin):
                with pytest.raises(RuntimeError, match="converged"):
                    observe(frame)

        check_unavailable()
        for solve in (solver.run, solver.forces):
            solve(frame)
            for observe in (solver.lowdin_charge, solver.lowdin_spin):
                assert observe(frame).shape == (3,)
                with pytest.raises(RuntimeError, match="center matches no atom"):
                    observe(_h2o_libretexts_frame())
            with pytest.raises(RuntimeError, match="molpy.Frame"):
                solve(object())
            check_unavailable()

    @pytest.mark.skipif(not (_HAS_HF and hasattr(_cpp, "CudaRHF")), reason="requires CUDA HF")
    def test_cuda_reference_replacement(self):
        from atomiverse.scf import CudaMP2, CudaRHF

        hf = CudaRHF("STO-3G", tol=1e-12, max_iter=200)
        frame = _h2o_pyscf_frame()
        hf.run(frame)
        original = hf.lowdin_charge(frame.copy())
        other = frame.copy()
        other["atoms"]["atomic_number"][0] = 6
        with pytest.raises(RuntimeError, match="species"):
            hf.lowdin_spin(other)
        np.testing.assert_array_equal(hf.lowdin_charge(frame), original)
        next_frame = _h2o_libretexts_frame()
        hf.forces(next_frame)
        with pytest.raises(RuntimeError, match="center"):
            hf.lowdin_charge(frame)
        assert np.isfinite(hf.lowdin_charge(next_frame)).all()
        assert np.isfinite(hf.polarizability(frame)).all()
        with pytest.raises(RuntimeError, match="converged"):
            hf.lowdin_charge(frame)
        hf.run(frame)
        assert np.isfinite(CudaMP2(hf).run(frame).e_corr)
        with pytest.raises(RuntimeError, match="converged"):
            hf.lowdin_spin(frame)

    @pytest.mark.skipif(not (_HAS_HF and hasattr(_cpp, "CudaUHF")), reason="requires CUDA HF")
    def test_cuda_basis_and_convergence(self):
        from atomiverse.scf import CudaRHF, CudaUHF

        water = _h2o_pyscf_frame()
        spherical = CudaRHF("def2-SVP")
        spherical.run(water)
        assert spherical.converged()
        with pytest.raises(RuntimeError, match="Cartesian"):
            spherical.lowdin_charge(water)
        with pytest.raises(ValueError, match="STO-3G"):
            CudaUHF("6-31G", 9, 7).run(_o2_frame())
        hf = CudaUHF("STO-3G", 9, 7, max_iter=1)
        frame = _o2_frame()
        with pytest.raises(RuntimeError, match="did not converge"):
            hf.run(frame)
        for observe in (hf.lowdin_charge, hf.lowdin_spin):
            with pytest.raises(RuntimeError, match="converged"):
                observe(frame)

    def test_nonconvergence(self):
        solver = UHF("STO-3G", 9, 7, max_iter=1)
        frame = _o2_frame()
        solver.run(frame)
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
        solver.level_shift = 0.2
        solver.run(frame)
        reference = solver.energy()
        driver = Hessian(solver)
        driver.run(frame)
        assert solver.energy() == pytest.approx(reference, abs=1e-10)
        # The two electrons share the same spatial orbital in singlet H2.
        assert solver.spin_square() == pytest.approx(0.0, abs=1e-12)
        assert solver.spin_contamination() == pytest.approx(0.0, abs=1e-12)
        with pytest.raises(RuntimeError, match="molpy.Frame"):
            driver.run(object())
        self._assert_spin_unavailable(solver)

    def test_delta_scf_spin_lifetime(self):
        frame = _h2o_pyscf_frame()
        solver = UHF("STO-3G", 5, 5, tol=1e-12, max_iter=200)
        solver.conv_tol_grad = 1e-9
        solver.delta_scf(frame, 4, 5, lowdin=True)
        # PySCF 2.15.1 water IMOM, delta-scf/lowdin.jsonl. S = 0.
        assert solver.spin_square() == pytest.approx(1.026228586227, abs=1e-6)
        assert solver.spin_contamination() == solver.spin_square()

        # A reused solver can warm-start from the excited density.
        solver = UHF("STO-3G", 5, 5, tol=1e-12, max_iter=200)
        solver.run(frame)
        assert solver.spin_square() == pytest.approx(0.0, abs=1e-6)
        with pytest.raises(ValueError):
            solver.delta_scf(frame, 4, 3)
        self._assert_spin_unavailable(solver)

    @pytest.mark.parametrize("method", [UHF, UKS])
    @pytest.mark.parametrize("counts", [(1, 0), (0, 1)])
    def test_empty_channel_and_result_lifetime(self, method, counts):
        frame = _make_frame([1, 1], [1.008, 1.008], [(0, 0, 0), (0, 0, 0.74)])
        solver = method("STO-3G", *counts, charge=1)
        self._assert_spin_unavailable(solver)
        solver.run(frame)
        assert solver.spin_square() == solver.spin_square() == 0.75
        assert solver.spin_contamination() == 0.0
        with pytest.raises(RuntimeError):
            solver.forces(molpy.Frame())
        self._assert_spin_unavailable(solver)
        solver.forces(frame)
        assert solver.spin_square() == 0.75
        assert solver.spin_contamination() == 0.0
        with pytest.raises(RuntimeError, match="molpy.Frame"):
            solver.run(object())
        self._assert_spin_unavailable(solver)

    @pytest.mark.parametrize("method", [UHF, UKS])
    def test_nonconvergence(self, method):
        solver = method("STO-3G", 9, 7, max_iter=1)
        solver.run(_o2_frame())
        assert not solver.converged()
        self._assert_spin_unavailable(solver)

    def test_spin_exchange_preserves_contaminated_doublet(self):
        frame = _make_frame([8, 1], [15.999, 1.008], [(0, 0, 0), (0, 0, 0.96966)])
        values = []
        for counts in [(5, 4), (4, 5)]:
            solver = UHF("STO-3G", *counts, tol=1e-12)
            solver.init_guess = "minao"
            solver.run(frame)
            values.append(solver.spin_square())
            assert solver.spin_contamination() == pytest.approx(
                0.7532550319517499 - 0.75, rel=0, abs=1e-9
            )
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
    @pytest.mark.parametrize(
        "z, mass, energy",
        [(11, 22.990, -161.78346344062143), (17, 35.45, -459.22724404625984)],
    )
    def test_run_minao_initial_energy(self, z, mass, energy, capfd):
        """PySCF 2.15.1 minao-second-row pins, first UHF input density."""
        frame = _make_frame([z], [mass], [(0.0, 0.0, 0.0)])
        method = UHF("6-31G", (z + 1) // 2, z // 2, max_iter=1)
        assert method.init_guess == "hcore"
        method.init_guess = "minao"
        method.damping = 0.0
        method.run(frame)
        assert "MINAO unavailable" not in capfd.readouterr().out
        assert method.iterations() == 1
        assert method.energy() == pytest.approx(energy, abs=1e-9, rel=0)

    @pytest.mark.parametrize("guess", ["minao", "hcore"])
    def test_initial_density_respects_frame_units(self, guess):
        method = UHF("STO-3G", 1, 1)
        method.init_guess = guess
        seeds = []
        for style, distance in [("electronic", 0.74), ("nano", 0.074)]:
            frame = _make_frame([1, 1], [1.008, 1.008], [(0, 0, 0), (distance, 0, 0)])
            frame.meta["units_style"] = style
            frame.box = molpy.Box.cube(40 * distance)
            seeds.append(method.initial_density(frame, with_overlap=True))
            assert frame.meta["units_style"] == style
            np.testing.assert_array_equal(np.asarray(frame["atoms"]["x"]), [0, distance])
        np.testing.assert_allclose(seeds[0], seeds[1], atol=1e-12, rtol=0)

    def test_initial_density_owned_cold_start(self):
        frame = _make_frame([11], [22.99], [(0.0, 0.0, 0.0)])
        method = UHF("6-31G", 6, 5, max_iter=1)
        alpha, beta = method.initial_density(frame)
        assert alpha.shape == beta.shape == (13, 13)
        assert not np.allclose(alpha, beta)
        method.run(frame)
        energy = method.energy()
        method.init_guess = "minao"
        a, b, overlap = method.initial_density(frame, with_overlap=True)
        np.testing.assert_array_equal(a, b)
        assert not np.shares_memory(a, b)
        assert np.trace((a + b) @ overlap) == pytest.approx(
            10.99943909491162, abs=1e-9, rel=0
        )
        assert method.energy() == energy
        assert method.iterations() == 1

    @pytest.fixture(scope="class")
    @staticmethod
    def uhf_n2_cation() -> "UHF":
        """N₂⁺ doublet: N_e = ΣZ − charge = 13 and M = 2 give α/β = 7/6."""
        frame = _n2_frame()
        method = UHF(
            basis="6-31G*", n_alpha=7, n_beta=6, charge=1, tol=1e-12, max_iter=400
        )
        method.run(frame)
        return method

    def test_converged(self, uhf_n2_cation: "UHF") -> None:
        assert uhf_n2_cation.converged() is True

    def test_energy_matches_pyscf_pin(self, uhf_n2_cation: "UHF") -> None:
        """E_UHF(N₂⁺) reproduces the −108.365971102534 Ha PySCF 2.14.0 pin of
        regressions/scf/uhf/REFERENCE.md within 1e-4 Ha (that case
        grades the derived IPs at ±1e-3 eV ≈ 3.7e-5 Ha)."""
        assert uhf_n2_cation.energy() == pytest.approx(
            _E_UHF_N2_CATION_HA, abs=_TOL_UHF_N2_HA
        )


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
    """PySCF 2.15.1 STO-3G pins from regressions/scf/pbe0, with symmetry zeros."""
    method = cls(basis="STO-3G", xc="PBE0", tol=1e-12, max_iter=200, **spin)
    method.grid = "MatchPySCF"
    method.conv_tol_grad = 1e-8
    assert method.xc == "PBE0"
    actual = (
        np.asarray(method.forces(frame_factory()))
        / _HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM
    )
    assert method.converged()
    assert method.energy() == pytest.approx(energy, abs=1e-8, rel=0)
    np.testing.assert_allclose(actual, forces, atol=1e-6, rtol=0)


# ── RKS: hybrid functional on a polarized basis ─────────────────────


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestRKS:
    def test_b2plyp_water(self) -> None:
        frame = _h2o_pyscf_frame()
        method = RKS("STO-3G", "B2PLYP", tol=1e-12)
        result = method.b2plyp(frame)
        assert method.converged()
        assert result.frozen == 0 and not result.ri
        # PySCF 2.15.1, regressions/scf/rks/REFERENCE.md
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
        assert method.grid == "MatchPySCF"

    def test_pw86pbe_molecular_dispatch(self) -> None:
        assert RKS(basis="STO-3G", xc="PW86PBE").xc == "PW86PBE"

    def test_grid_results_require_convergence(self) -> None:
        method = RKS(basis="STO-3G", xc="LSDA")
        assert method.grid == "MatchPySCF"
        for read in (method.grid_electrons, method.grid_xc_energy):
            with pytest.raises(RuntimeError, match="converged result"):
                read()

    @pytest.fixture(scope="class")
    @staticmethod
    def rks_b3lyp_h2o() -> "RKS":
        """B3LYP/def2-SVP water — the spherical-d hybrid path."""
        frame = _h2o_pyscf_frame()
        method = RKS(basis="def2-SVP", xc="B3LYP", tol=1e-10, max_iter=200)
        method.run(frame)
        return method

    def test_converged(self, rks_b3lyp_h2o: "RKS") -> None:
        assert rks_b3lyp_h2o.converged() is True

    def test_energy_matches_pyscf_pin(self, rks_b3lyp_h2o: "RKS") -> None:
        """E_B3LYP/def2-SVP(H₂O) reproduces the −76.35814183099154 Ha PySCF
        2.14.0 pin of regressions/scf/rks/REFERENCE.md within
        that case's own 1e-6 Ha window."""
        assert rks_b3lyp_h2o.energy() == pytest.approx(
            _E_RKS_B3LYP_H2O_DEF2SVP_HA, abs=_TOL_RKS_B3LYP_HA
        )


# ── UKS: open-shell DFT smoke (ac-001's fourth method) ──────────────


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestUKS:
    def test_optb88_molecular_selector(self) -> None:
        method = UKS(basis="STO-3G", xc="OptB88VdW", n_alpha=9, n_beta=7)
        assert method.grid == "SG0"
        method.grid = "MatchPySCF"
        assert method.xc == "OptB88VdW"
        assert method.grid == "MatchPySCF"

    def test_pw86pbe_molecular_dispatch(self) -> None:
        solver = UKS(basis="STO-3G", n_alpha=9, n_beta=7, xc="PW86PBE")
        assert solver.xc == "PW86PBE"
        with pytest.raises(ValueError, match="PW86PBE"):
            UKS(basis="STO-3G", n_alpha=9, n_beta=7, xc="RPW86")

    @pytest.fixture(scope="class")
    @staticmethod
    def uks_o2_triplet() -> tuple["molpy.Frame", "UKS"]:
        """Triplet O₂ / LSDA / STO-3G. See regressions/scf/tddft for the spectrum."""
        frame = _o2_frame()
        # N_e = 16, M = 3 ⇒ α/β = 9/7.
        method = UKS(basis="STO-3G", n_alpha=9, n_beta=7, xc="LSDA", charge=0)
        method.run(frame)
        return frame, method

    def test_converged(self, uks_o2_triplet: tuple["molpy.Frame", "UKS"]) -> None:
        _, method = uks_o2_triplet
        assert method.converged() is True

    def test_energy_finite_and_negative(
        self, uks_o2_triplet: tuple["molpy.Frame", "UKS"]
    ) -> None:
        _, method = uks_o2_triplet
        energy = method.energy()
        assert np.isfinite(energy)
        assert energy < 0.0

    def test_frame_meta_energy_written(
        self, uks_o2_triplet: tuple["molpy.Frame", "UKS"]
    ) -> None:
        """Open-shell KS writes the same typed meta channel [eV] as RHF."""
        frame, method = uks_o2_triplet
        energy_ev = frame.meta["energy"]
        assert isinstance(energy_ev, float)
        assert energy_ev / _HARTREE_IN_EV == pytest.approx(method.energy(), abs=1e-6)

    @pytest.mark.parametrize("count", [0, -1, 31])
    def test_tda_invalid_count(self, uks_o2_triplet, count):
        _, mf = uks_o2_triplet
        with pytest.raises(ValueError, match="n_states"):
            UKSTDA(mf).run(count)

    def test_tda_requires_convergence(self):
        mf = UKS("STO-3G", 9, 7, max_iter=1)
        td = UKSTDA(mf)
        with pytest.raises(RuntimeError, match="no SCF result"):
            td.run(1)
        mf.run(_o2_frame())
        assert not mf.converged()
        with pytest.raises(RuntimeError, match="no SCF result"):
            td.run(1)

    @pytest.mark.parametrize("xc", ["PBE", "PBE0"])
    def test_tda_requires_lsda(self, xc):
        mf = UKS("STO-3G", 9, 7, xc=xc)
        mf.run(_o2_frame())
        assert mf.converged()
        with pytest.raises(RuntimeError, match="only LSDA"):
            UKSTDA(mf).run(1)

    def test_tda_owned_spectrum(self):
        import atomiverse as av

        mf = UKS("STO-3G", 9, 7)
        mf.run(_o2_frame())
        td = av.UKSTDA(mf)
        del mf
        with pytest.raises(TypeError):
            td.run(1, channel=ExcitationChannel.triplet)
        first = td.run(n_states=1)
        result = td.run(30)
        del td
        assert isinstance(result, av.ExcitedStatesResult)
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

        assert atomiverse.ROKS is ROKS
        method = ROKS("STO-3G", 9, 7)
        assert (method.n_alpha, method.n_beta, method.xc) == (9, 7, "LSDA")
        with pytest.raises(RuntimeError, match="converged result"):
            method.spin_contamination()

    @pytest.mark.parametrize(
        "alpha,beta,message",
        [(7, 9, "n_alpha.*< n_beta"), (9, 6, "inconsistent occupation")],
    )
    def test_run_rejects_invalid_counts(self, alpha: int, beta: int, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            ROKS("STO-3G", alpha, beta).run(_o2_frame())

    @pytest.mark.parametrize("action", ["run", "forces"])
    def test_spin_contamination_after_failed_solve(self, action: str) -> None:
        method = ROKS("STO-3G", 9, 7)
        frame = _o2_frame()
        method.run(frame)
        assert abs(method.spin_contamination()) <= 1e-10
        frame["atoms"]["atomic_number"][:] = [7, 7]
        with pytest.raises(ValueError, match="inconsistent occupation"):
            getattr(method, action)(frame)
        with pytest.raises(RuntimeError, match="converged result"):
            method.spin_contamination()

    def test_forces(self) -> None:
        frame = _o2_frame()
        method = ROKS("STO-3G", 9, 7)
        forces = method.forces(frame)
        assert method.converged()
        assert abs(method.spin_contamination()) <= 1e-10
        assert frame.meta["energy"] / _HARTREE_IN_EV == pytest.approx(
            method.energy(), abs=1e-10
        )
        assert forces.shape == (2, 3)
        assert forces[0, 2] < 0 < forces[1, 2]
        for axis, key in enumerate(("fx", "fy", "fz")):
            np.testing.assert_allclose(
                frame["atoms"][key], forces[:, axis], rtol=0, atol=1e-8
            )


# ── forces(): array out AND fx/fy/fz written back ───────────────────


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestScfForces:
    @pytest.fixture(scope="class")
    @staticmethod
    def rhf_forces_h2o() -> tuple["molpy.Frame", np.ndarray]:
        """RHF/STO-3G analytic forces at the pinned-gradient geometry.

        tol/max_iter mirror regressions/scf/rhf
        (``RHF{STO3G, 0, 1e-12, 200}``) so the comparison is against the pin
        at the settings the pin was taken at.
        """
        frame = _h2o_pyscf_frame()
        method = RHF(basis="STO-3G", tol=1e-12, max_iter=200)
        forces = method.forces(frame)
        return frame, np.asarray(forces, dtype=np.float64)

    def test_returns_n_by_three_array(
        self, rhf_forces_h2o: tuple["molpy.Frame", np.ndarray]
    ) -> None:
        _, forces = rhf_forces_h2o
        assert forces.shape == (3, 3)

    def test_forces_finite(
        self, rhf_forces_h2o: tuple["molpy.Frame", np.ndarray]
    ) -> None:
        _, forces = rhf_forces_h2o
        assert np.all(np.isfinite(forces))

    def test_force_columns_written_back(
        self, rhf_forces_h2o: tuple["molpy.Frame", np.ndarray]
    ) -> None:
        """``forces()`` publishes fx/fy/fz on the molpy.Frame, matching the
        returned array (same write-back contract as MD)."""
        frame, forces = rhf_forces_h2o
        fx = np.asarray(frame["atoms"]["fx"], dtype=np.float64)
        fy = np.asarray(frame["atoms"]["fy"], dtype=np.float64)
        fz = np.asarray(frame["atoms"]["fz"], dtype=np.float64)
        assert fx.shape == (3,)
        assert np.any(np.abs(fz) > 0.0)
        assert fx == pytest.approx(forces[:, 0], abs=_TOL_FORCE_EV_PER_ANGSTROM)
        assert fy == pytest.approx(forces[:, 1], abs=_TOL_FORCE_EV_PER_ANGSTROM)
        assert fz == pytest.approx(forces[:, 2], abs=_TOL_FORCE_EV_PER_ANGSTROM)

    def test_oxygen_z_force_matches_pinned_gradient(
        self, rhf_forces_h2o: tuple["molpy.Frame", np.ndarray]
    ) -> None:
        """F_z(O) = −∂E/∂z(O) at the PySCF pin: −(−6.142775911808e-02 Ha/Bohr)
        = +3.158742374 eV/Å (regressions/scf/rhf/REFERENCE.md:34;
        sign convention read off reg_h2o_rhf_sto3g_grad.cpp:69-73)."""
        _, forces = rhf_forces_h2o
        assert forces[0, 2] == pytest.approx(
            _FORCE_O_Z_EV_PER_ANGSTROM, abs=_TOL_FORCE_EV_PER_ANGSTROM
        )

    def test_forces_sum_to_zero(
        self, rhf_forces_h2o: tuple["molpy.Frame", np.ndarray]
    ) -> None:
        """Translational invariance: Σ_A F_A = 0 (the C++ case grades the
        equivalent gradient sum at 1e-8 Ha/Bohr ≈ 5e-7 eV/Å)."""
        _, forces = rhf_forces_h2o
        assert forces.sum(axis=0) == pytest.approx(
            np.zeros(3), abs=_TOL_FORCE_EV_PER_ANGSTROM
        )


# ── Fail-loud boundaries (no fallback basis / functional / occupation) ──


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestScfFailsLoud:
    def test_unknown_basis_raises(self) -> None:
        """An unsupported basis name fails at construction and lists the
        supported names (no silent fallback to STO-3G)."""
        with pytest.raises(ValueError, match="STO-3G"):
            RHF(basis="6-311++G(3df,3pd)")

    @pytest.mark.parametrize("method,args", [(RKS, ()), (UKS, (5, 4))])
    @pytest.mark.parametrize("name", ["WB97M", "CAMB3LYP", "PBE"])
    def test_xc_roundtrip(self, method, args, name):
        solver = method("def2-TZVPPD", *args, xc=name, charge=int(method is UKS))
        assert solver.xc == name
        with pytest.raises(AttributeError):
            solver.xc = "LSDA"

    @pytest.mark.parametrize("method,args", [(RKS, ()), (UKS, (5, 4))])
    @pytest.mark.parametrize("name", ["WB97M-V", "WB97M_D3BJ", "WB79M", "M06-2X"])
    def test_unknown_functional_raises(self, method, args, name):
        with pytest.raises(ValueError, match="supported: .*B3LYP.*WB97M"):
            method("STO-3G", *args, xc=name, charge=int(method is UKS))

    def test_bad_occupation_raises_at_run(self, n2_frame: "molpy.Frame") -> None:
        """An α/β split that does not sum to the electron count is only
        detectable once N_e = ΣZ − charge is known, so it fails at ``run``:
        neutral N₂ has 14 electrons, not 7 + 6."""
        method = UHF(basis="STO-3G", n_alpha=7, n_beta=6)
        with pytest.raises(ValueError, match="n_alpha"):
            method.run(n2_frame)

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
    method = UHF(basis, alpha, alpha - 1, max_iter=200).with_lowdin()
    method.ecp = ecp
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
    method.conv_tol_grad = 1e-9
    plain = method.delta_scf(frame, 4, 5)
    assert isinstance(plain, DeltaScfResult)
    assert plain.lowdin_charge is None and plain.lowdin_spin is None
    first = method.delta_scf(frame, 4, 5, MomStyle.IMOM, lowdin=True)
    assert first.e_excited == pytest.approx(plain.e_excited, abs=1e-10)
    assert method.with_lowdin() is method
    disabled = method.delta_scf(frame, 4, 5, lowdin=False)
    assert disabled.lowdin_charge is None and disabled.lowdin_spin is None
    second = method.delta_scf(frame, 3, 5, "mom")
    assert second.converged and second.iterations == method.iterations()
    assert second.e_excited == method.energy()
    assert second.delta_e_ev == pytest.approx(
        (second.e_excited - second.e_ground) * _HARTREE_IN_EV
    )
    energy = frame.meta["energy"]
    assert energy == pytest.approx(second.e_excited * _HARTREE_IN_EV)
    with pytest.raises(ValueError):
        method.delta_scf(frame, 4, 3, lowdin=True)
    with pytest.raises(ValueError):
        method.delta_scf(frame, 4, 5, "aufbau")
    with pytest.raises(RuntimeError):
        UHF("STO-3G", 5, 5, max_iter=1).delta_scf(frame, 4, 5, lowdin=True)
    assert frame.meta["energy"] == energy
    plain = method.with_lowdin(False).delta_scf(frame, 4, 5)
    assert plain.lowdin_charge is None and plain.lowdin_spin is None
    # PySCF 2.15.1, regressions/scf/uhf/delta-scf/lowdin.jsonl
    for result, q, spin in [(first, .09148848491, -.81747774062),
                            (second, .01226983667, -.57438544207)]:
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
        method.ecp = "def2-ECP"
        with pytest.raises(RuntimeError, match="Supported: def2-ECP"):
            method.ecp = "unknown"
        assert method.ecp == "def2-ECP"
        method.ecp = ""
        assert method.ecp == ""

    @pytest.mark.parametrize(
        "numbers,masses,distance,count,total",
        [
            ([53, 53], [126.90, 126.90], 2.666, 50, -593.3161818794337),
            ([79, 1], [196.97, 1.008], 1.524, 20, -135.34256700791678),
        ],
    )
    def test_run_valence_energy(self, numbers, masses, distance, count, total):
        """PySCF 2.15.1 pins in regressions/scf/relativistic/REFERENCE.md."""
        frame = _make_frame(numbers, masses, [(0, 0, 0), (0, 0, distance)])
        method = RHF("def2-SVP", tol=1e-12, max_iter=200)
        method.ecp = "def2-ECP"
        method.run(frame)
        assert method.converged()
        assert method.electron_count == count
        assert method.energy() == pytest.approx(total, abs=1e-8)
        assert frame.meta["energy"] == pytest.approx(
            method.energy() * _HARTREE_IN_EV, abs=1e-10
        )

    @pytest.mark.parametrize("unrestricted", [False, True])
    def test_ks_hessian_keeps_valence_count_at_each_displacement(
        self, unrestricted, capfd
    ):
        from atomiverse.scf import Hessian

        frame = _make_frame([37], [85.47], [(0, 0, 0)])
        method = (
            UKS("def2-SVP", 4, 4, "LSDA", charge=1, max_iter=200)
            if unrestricted
            else RKS("def2-SVP", "LSDA", charge=1, max_iter=200)
        )
        method.ecp = "def2-ECP"
        Hessian(method).run(frame)
        assert method.electron_count == 8
        # RKS can silently refill the core and still restore the right count.
        log = capfd.readouterr()
        solves = [
            line
            for line in (log.out + log.err).splitlines()
            if "[integrals] start" in line
        ]
        assert len(solves) == 8  # Reference, six displacements, restored reference.
        assert all("electrons=8 charge=1 ecp=def2-ECP " in line for line in solves)

    def test_run_rejects_missing_orbital_data(self):
        method = RHF("STO-3G")
        method.ecp = "def2-ECP"
        with pytest.raises(RuntimeError, match="no data for Z=79"):
            method.run(_make_frame([79], [196.97], [(0, 0, 0)]))

    def test_run_rejects_all_electron_occupation_after_core_removal(self):
        method = UHF("def2-SVP", n_alpha=27, n_beta=26)
        method.ecp = "def2-ECP"
        with pytest.raises(ValueError, match="n_electrons=25"):
            method.run(_make_frame([53], [126.90], [(0, 0, 0)]))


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
        mf.init_guess = "minao"
        mf.conv_tol_grad = 1e-8
        method = UCCSD(mf)
        frame = _o2_frame()
        first = method.run(frame)
        assert mf.energy() == pytest.approx(-147.6339467854502, abs=1e-8)
        assert first.e_corr == pytest.approx(-0.10798953758869409, abs=1e-6)
        assert first.e_tot == pytest.approx(-147.7419363230389, abs=1e-6)
        assert first.converged and 1 < first.iterations <= 100
        assert 0 <= method.residual_max <= method.residual_l2 < 1e-10
        charges, spins = mf.mulliken()
        assert charges.sum() == pytest.approx(0, abs=1e-8)
        assert spins.sum() == pytest.approx(2, abs=1e-8)
        with pytest.raises(RuntimeError, match="molpy.Frame"):
            method.run(object())
        with pytest.raises(RuntimeError, match="converged"):
            mf.mulliken()
        del mf
        second = method.run(frame)
        assert second.e_tot == pytest.approx(first.e_tot, abs=1e-10)
        assert frame.meta["energy"] == pytest.approx(second.e_tot * _HARTREE_IN_EV, abs=1e-9)

    @pytest.mark.parametrize("scf_cap, cc_cap", [(1, 100), (100, 1)])
    def test_run_does_not_publish_failed_energy(self, scf_cap, cc_cap):
        from atomiverse.scf import UCCSD

        mf = UHF("STO-3G", 9, 7, tol=1e-12, max_iter=scf_cap)
        mf.init_guess = "minao"
        frame = _o2_frame()
        frame.meta["energy"] = 42.0
        with pytest.raises(ValueError, match="did not converge"):
            UCCSD(mf, max_iter=cc_cap).run(frame)
        assert frame.meta["energy"] == 42.0


@pytest.mark.skipif(not (_HAS_HF and hasattr(_cpp, "CudaUCCSD")), reason="extension built without CUDA HF")
class TestCudaUCCSD:
    @pytest.mark.parametrize("na, nb", [(9, 7), (5, 4), (5, 5), (1, 1)])
    def test_run_matches_cpu(self, na, nb):
        from atomiverse.scf import UCCSD, CudaUCCSD, CudaUHF

        if na == 9:
            frame = _o2_frame()
        elif nb == 4:
            frame = _make_frame([8, 1], [15.999, 1.008], [(0., 0., 0.), (0., 0., .969660)])
        elif na == 5:
            frame = _h2o_pyscf_frame()
        else:
            frame = _make_frame([1, 1], [1.008, 1.008], [(0., 0., 0.), (0., 0., .74)])
        cpu = UHF("STO-3G", na, nb, tol=1e-12)
        cpu.init_guess = "minao"
        cpu.conv_tol_grad = 1e-8
        expected = UCCSD(cpu).run(frame)
        gpu = CudaUHF("STO-3G", na, nb, tol=1e-12)
        method = CudaUCCSD(gpu)
        result = method.run(frame)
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
        method = CudaUCCSD(CudaUHF("STO-3G", 9, 7, max_iter=scf_cap), max_iter=cc_cap)
        with pytest.raises((RuntimeError, ValueError), match="did not converge"):
            method.run(frame)
        assert frame.meta["energy"] == 42.0


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestTDDFT:
    def test_constructor_requires_ks(self):
        with pytest.raises(TypeError):
            TDDFT(RHF("STO-3G"))
        with pytest.raises(TypeError):
            TDDFT(UHF("STO-3G", 9, 7))

    def test_run_requires_converged_uks(self):
        mf = UKS("STO-3G", 9, 7, max_iter=1)
        td = TDDFT(mf)
        with pytest.raises(RuntimeError, match="converged UKS"):
            td.run(1)
        mf.run(_o2_frame())
        assert not mf.converged()
        with pytest.raises(RuntimeError, match="converged UKS"):
            td.run(1)

    def test_run_rejects_stale_uks_after_frame_error(self):
        mf = UKS("STO-3G", 9, 7)
        mf.run(_o2_frame())
        assert mf.converged()
        td = TDDFT(mf)
        with pytest.raises(RuntimeError, match="molpy.Frame"):
            mf.run(object())
        with pytest.raises(RuntimeError, match="converged UKS"):
            td.run(1)

    def test_run_rejects_uks_gga(self):
        mf = UKS("STO-3G", 9, 7, "PBE")
        mf.init_guess = "minao"
        mf.run(_o2_frame())
        assert mf.converged()
        with pytest.raises(RuntimeError, match="only LSDA"):
            TDDFT(mf).run(1)

    @pytest.mark.parametrize("response_type", [TDDFT, UKSTDDFT])
    def test_run_uks_retains_reference_and_combines_spin_blocks(self, response_type):
        mf = UKS("STO-3G", 9, 7, "LSDA", tol=1e-12, max_iter=200)
        td = response_type(mf=mf)
        mf.init_guess = "minao"
        mf.grid = "MatchPySCF"
        mf.run(_o2_frame())
        assert mf.converged()
        del mf
        gc.collect()
        for count in (0, 31):
            with pytest.raises(ValueError, match="n_states"):
                td.run(count)
        result = td.run(30, channel=ExcitationChannel.triplet)
        assert isinstance(result, ExcitedStatesResult)
        assert result.channel == ExcitationChannel.singlet
        assert not result.tda and result.alda
        e, f, mu = result.energy_ev, result.oscillator_strength, result.transition_dipole_au
        del result
        assert e.shape == f.shape == (30,) and mu.shape == (30, 3)
        again = td.run(30)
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
            td.run(1)
        mf.run(_h2o_pyscf_frame())
        assert not mf.converged()
        with pytest.raises(RuntimeError, match="no SCF result"):
            td.run(1)

    def test_run_rejects_range_separation(self):
        with pytest.raises(ValueError, match="range-separated"):
            TDDFT(RKS("STO-3G", "CAMB3LYP")).run(1)

    @pytest.fixture(scope="class")
    @staticmethod
    def response():
        from atomiverse.scf import TDDFT

        mf = RKS("STO-3G", "PBE", tol=1e-12)
        mf.grid = "MatchPySCF"
        mf.run(_make_frame([1, 1], [1.008, 1.008], [(0, 0, 0), (0, 0, 0.74)]))
        return TDDFT(mf)

    def test_run_rejects_invalid_count(self, response):
        for count in (0, 2):
            with pytest.raises(ValueError, match="n_states"):
                response.run(count)

    def test_run_retains_reference_and_returns_owned_arrays(self, response):
        result = response.run(1)
        assert isinstance(result, ExcitedStatesResult)
        assert result.channel == ExcitationChannel.singlet
        assert not result.tda and not result.alda
        e, f, mu = result.energy_ev, result.oscillator_strength, result.transition_dipole_au
        del result
        dark = response.run(1, channel=ExcitationChannel.triplet)
        assert dark.channel == ExcitationChannel.triplet
        assert not dark.oscillator_strength.any() and not dark.transition_dipole_au.any()
        assert e.shape == f.shape == (1,) and mu.shape == (1, 3)
        assert e[0] > 0 and f[0] > 0
        assert f[0] == pytest.approx(2 * e[0] * (mu[0] @ mu[0]) / (3 * _HARTREE_IN_EV))


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestCPCM:
    @pytest.mark.parametrize("field", ["eps", "radii_scale"])
    @pytest.mark.parametrize("value", [0, -1, math.inf, math.nan])
    def test_invalid_solvent(self, field, value):
        from atomiverse import CPCM

        with pytest.raises(ValueError, match=field):
            CPCM("STO-3G", **{field: value})

    def test_run_updates_frame_and_solvent(self):
        from atomiverse import CPCM, scf

        assert scf.CPCM is CPCM
        method = CPCM("6-31G*", tol=1e-10)
        for _ in range(2):
            frame = _h2o_pyscf_frame()
            method.run(frame)
            assert method.converged() and 0 < method.iterations() <= 100
            assert math.isfinite(method.e_solvent()) and method.e_solvent() < 0
            assert math.isfinite(method.energy())
            assert frame.meta["energy"] == pytest.approx(
                method.energy() * _HARTREE_IN_EV, abs=1e-9
            )

    def test_failed_run_invalidates_previous_result(self):
        from atomiverse import CPCM

        method = CPCM("STO-3G")
        method.run(_h2o_pyscf_frame())
        assert method.converged()
        radical = _make_frame(
            [7, 1, 1], [14.007, 1.008, 1.008], [(0, 0, 0), (0, 0, 1), (1, 0, 0)]
        )
        with pytest.raises(ValueError, match="occupation"):
            method.run(radical)
        assert not method.converged()
        assert method.iterations() == 0
        for read in (method.energy, method.e_solvent):
            with pytest.raises(RuntimeError, match="converged"):
                read()
        method.run(_h2o_pyscf_frame())
        assert method.converged() and method.e_solvent() < 0

    def test_unit_dielectric_recovers_gas_phase(self):
        from atomiverse import CPCM

        frame = _h2o_pyscf_frame()
        gas = RHF("STO-3G")
        vacuum = CPCM("STO-3G", eps=1)
        gas.run(frame)
        vacuum.run(frame)
        assert gas.converged() and vacuum.converged()
        assert vacuum.e_solvent() == 0
        assert vacuum.energy() == pytest.approx(gas.energy(), abs=1e-9)


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
@pytest.mark.parametrize("name,count", [("MKCharges", 364), ("ChelpgCharges", 8485)])
def test_esp_grid_and_fit(name, count):
    from atomiverse import scf

    model = getattr(scf, name)()
    water = _h2o_pyscf_frame()
    assert np.shape(model.grid(water)) == (count, 3)
    rhf = RHF("6-31G*", tol=1e-12, max_iter=200)
    rhf.conv_tol_grad = 1e-11
    with pytest.raises(RuntimeError, match="converged"):
        model.fit(rhf, water)
    rhf.run(water)
    state = rhf.energy(), rhf.iterations(), water.meta["energy"]
    oxygen, h1, h2 = model.fit(rhf, water)
    assert oxygen < 0 < min(h1, h2)
    assert abs(oxygen + h1 + h2) <= 1e-10
    assert abs(h1 - h2) <= 2e-3
    assert state == (rhf.energy(), rhf.iterations(), water.meta["energy"])
    with pytest.raises(RuntimeError):
        rhf.run(molpy.Frame())
    with pytest.raises(RuntimeError, match="converged"):
        model.fit(rhf, water)
    short = RHF("STO-3G", max_iter=1)
    short.run(water)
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


@pytest.mark.skipif(not _HAS_HF, reason="extension built without ATV_BUILD_HF")
class TestD4:
    def test_constructor(self):
        import atomiverse as av
        from atomiverse.scf import D4

        assert av.D4 is D4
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
        custom = D4(**{key: i for i, key in enumerate(params, 2)})
        for i, (key, value) in enumerate(params.items(), 2):
            assert getattr(defaults, key) == value
            assert getattr(custom, key) == i
            with pytest.raises(AttributeError):
                setattr(custom, key, value)

    def test_forces_preserve_geometry_and_outlive_frame(self):
        from atomiverse.scf import D4

        xyz = [(0, 0, 0), (0.76, 0, 0.59), (-0.75, 0, 0.58)]
        frame = _make_frame([8, 1, 1], [16, 1, 1], xyz)
        d4 = D4(s9=1)
        assert d4.energy(frame) < 0
        forces = d4.forces(frame)
        assert forces.shape == (3, 3)
        assert forces.dtype == np.float64
        for i, axis in enumerate("xyz"):
            np.testing.assert_array_equal(frame["atoms"][axis], np.asarray(xyz)[:, i])
        assert "fx" not in frame["atoms"]
        assert "energy" not in frame.meta
        reverse = d4.forces(_make_frame([1, 1, 8], [1, 1, 16], xyz[::-1]))
        del frame, d4
        gc.collect()
        assert np.any(forces)
        np.testing.assert_allclose(forces, reverse[::-1], atol=1e-15, rtol=0)

    def test_single_atom(self):
        from atomiverse.scf import D4

        frame = _make_frame([1], [1], [(0, 0, 0)])
        assert D4().energy(frame) == 0
        np.testing.assert_array_equal(D4().forces(frame), np.zeros((1, 3)))

    def test_coincident_atoms(self):
        from atomiverse.scf import D4

        frame = _make_frame([1, 1, 8], [1, 1, 16], [(0, 0, 0), (0, 0, 0), (0, 1, 0)])
        d4 = D4()
        for method in (d4.energy, d4.forces):
            with pytest.raises(RuntimeError, match="D4: coincident atomic positions"):
                method(frame)

    def test_empty_frame_rejected_by_exchange(self):
        from atomiverse.scf import D4

        frame = _make_frame([], [], [])
        d4 = D4()
        for method in (d4.energy, d4.forces):
            with pytest.raises(RuntimeError, match="atoms.x.*missing or empty"):
                method(frame)

    def test_frame_length_units(self):
        from atomiverse.scf import D4

        angstrom = _make_frame([1, 1], [1, 1], [(0, 0, 0), (1, 0, 0)])
        si = _make_frame([1, 1], [1, 1], [(0, 0, 0), (1e-10, 0, 0)])
        si.meta["units_style"] = "si"
        d4 = D4()
        assert d4.energy(si) == pytest.approx(d4.energy(angstrom), abs=1e-15)
        np.testing.assert_allclose(d4.forces(si), d4.forces(angstrom), atol=1e-15, rtol=0)

    @pytest.mark.parametrize("z", [0, 95])
    def test_unsupported_species(self, z):
        from atomiverse.scf import D4

        frame = _make_frame([z], [1], [(0, 0, 0)])
        d4 = D4()
        for method in (d4.energy, d4.forces):
            with pytest.raises(RuntimeError, match=f"D4: element Z={z} "):
                method(frame)
