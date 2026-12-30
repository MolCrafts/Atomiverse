"""Tests of the semiempirical Python surface.

Every method has ``calc_energy(frame)`` (energy and charges), ``calc_forces(frame)`` (also
forces, returned as an (N, 3) array) and the ``last_*()`` results. AM1: Dewar,
Zoebisch, Healy, Stewart, J. Am. Chem. Soc. 1985, 107, 3902-3909, DOI
10.1021/ja00299a024. Its reference values are hard-coded and cited:

===================================  =========================================
Pinned quantity                      Source (hard-coded golden)
===================================  =========================================
CH4 Mulliken q(C) = -0.262125 e,     MOPAC AM1 reference 23.2.5,
q(H) = +0.065531 e at h = 0.629118   ``AM1 1SCF XYZ``, transcribed
Å per axis component (C-H ~ 1.0897
Å)
Water AM1 optimum r(O-H) = 0.961267  OpenMOPAC / MOPAC 7.00 ``AM1 PRECISE EF``
Å, angle(HOH) = 103.53103 deg, and   transcript
its stationarity gate max|F| <=
5e-3 eV/Å
Off-equilibrium water fixture        chosen here
O(0,0,0) H(1.05,0,0) H(-0.26,1,0),
net-force gate |sum F_d| <= 1e-5
eV/Å, non-triviality gate
sum|F|^2 >= 1e-10
===================================  =========================================

The water coordinates are DERIVED here from the pinned internal
coordinates with the same trigonometry as the C++ case (C2v frame: O at the
origin, H1 on +x, H2 in the xy plane at the full HOH angle), never
transcribed from a rounded Cartesian table.

Tolerances: the molpy.Frame ``charge`` column is checked to 2.5e-3 e
(covers single-precision storage on an ``ATV_REAL_STORAGE=float`` wheel);
``last_charges()`` is always double and is checked to 5.0e-5 e, mirroring
the C++ unit test's own tolerance. Energies are double on both sides and are
compared at 1e-10.

``data/gfn1_open_shell.jsonl`` holds the open-shell GFN1 results of xtb 6.8.0
(103e542), called through its C API at accuracy 1e-4: one molecule and one
electronic temperature per line, input and output together.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv

# ── Pinned CH4 oracle (MOPAC AM1 reference 23.2.5, `AM1 1SCF XYZ`; see the
# module docstring — the C++ unit test that carried it no longer exists) ──

_H = 0.629118  # [A] per-axis H displacement -> C-H = 1.0897 A
_ORACLE_C = -0.262125  # [e]
_ORACLE_H = 0.065531  # [e]
_TOL_FRAME_CHARGE = 2.5e-3  # [e] float-storage wheel tolerance
_TOL_RESULT_CHARGE = 5.0e-5  # [e] mirrors the C++ EXPECT_NEAR tolerance


def _make_ch4_frame() -> molpy.Frame:
    """Tetrahedral CH4 molpy.Frame (type = atomic number Z; C at origin,
    H along the body diagonals) — the geometry the MOPAC pin was taken at."""
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("x", np.array([0.0, _H, -_H, -_H, _H], dtype=np.float64))
    atoms.insert("y", np.array([0.0, _H, -_H, _H, -_H], dtype=np.float64))
    atoms.insert("z", np.array([0.0, _H, _H, -_H, -_H], dtype=np.float64))
    atoms.insert(
        "mass",
        np.array([12.011, 1.008, 1.008, 1.008, 1.008], dtype=np.float64),
    )
    atoms.insert("atomic_number", np.array([6, 1, 1, 1, 1], dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(20.0)
    return frame


@pytest.fixture
def ch4_frame() -> molpy.Frame:
    return _make_ch4_frame()


# ── py-am1-forces: water fixtures + gates borrowed from the C++ cases ──

#: MOPAC 7.00 `AM1 PRECISE EF` optimized internal coordinates of water.
_R_OH_MOPAC = 0.961267  # [Å]
_HOH_MOPAC_DEG = 103.53103  # [degrees]
#: The same case's cubic cell (isolation only; AM1 here is non-periodic).
_BOX_MOPAC = 30.0  # [Å]
#: Cubic cell of the distorted fixture.
_BOX_FORCE = 20.0  # [Å]

#: MOPAC stopped at
#: RMS gradient 0.00141 kcal/mol/Å, so the published optimum must also be a
#: stationary point of ATV's own AM1 surface.
_TOL_STATIONARY_EV_A = 5.0e-3  # [eV/Å]
#: Net-force (translation-invariance) gate.
_TOL_NET_FORCE_EV_A = 1.0e-5  # [eV/Å]
#: Non-triviality gate: sum of squared force components on the distorted
#: fixture.
_MIN_FORCE_SQ_EV_A = 1.0e-10  # [(eV/Å)²]
#: frame.meta['energy'] and last_energy() are double on both sides of the
#: molpy boundary — no narrowing, so the exact-energy tier applies.
_TOL_ENERGY_EV = 1.0e-10  # [eV]
#: O-H stretch used for the displacement-response case (well above the SCF
#: energy tolerance, well below anharmonicity).
_STRETCH_A = 0.01  # [Å]


def _c2v_water_coords(oh_angstrom: float, hoh_degrees: float) -> np.ndarray:
    """Water Cartesians in MOPAC's C2v frame [Å].

    O at the
    origin, H1 on +x at *oh_angstrom*, H2 at the full HOH angle in the xy
    plane. Deriving rather than transcribing keeps this file free of a
    second, rounded copy of the pinned geometry.

    @param oh_angstrom: O-H bond length [Å] (both bonds; C2v).
    @param hoh_degrees: H-O-H bond angle [degrees].
    @return (3, 3) positions [Å]; row 0 = O, rows 1-2 = H.
    """
    theta = math.radians(hoh_degrees)
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [oh_angstrom, 0.0, 0.0],
            [oh_angstrom * math.cos(theta), oh_angstrom * math.sin(theta), 0.0],
        ],
        dtype=np.float64,
    )


def _make_water_frame(coords: np.ndarray, box_angstrom: float) -> molpy.Frame:
    """Water molpy.Frame (O, H, H) at *coords* in a cubic cell.

    @param coords: (3, 3) positions [Å]; row 0 = O, rows 1-2 = H.
    @param box_angstrom: Cubic cell edge [Å]; isolation only.
    @return molpy.Frame with x/y/z/mass/atomic_number columns.
    """
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for axis, key in enumerate(("x", "y", "z")):
        atoms.insert(key, np.ascontiguousarray(coords[:, axis], dtype=np.float64))
    atoms.insert("mass", np.array([15.999, 1.008, 1.008], dtype=np.float64))
    atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(box_angstrom)
    return frame


@pytest.fixture(scope="module")
def am1_ch4() -> tuple[molpy.Frame, atv.semiempirical.AM1]:
    """One converged AM1 CH4 single point, shared read-only by the
    oracle assertions below."""
    frame = _make_ch4_frame()
    method = atv.semiempirical.AM1()
    atv.single_point(frame, method)
    return frame, method


# ── One contract for every method ────────────────────────────────────


def _dftb2():
    return atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio, boundary=atv.semiempirical.DftbBoundary.cluster)


def _dftb3():
    method = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob)
    method.set_hubbard_derivatives(atv.semiempirical.k3obHubbardDerivsHa)
    return method


_METHODS = [
    pytest.param(make, id=name)
    for name, make in {
        **{
            m.__name__: m
            for m in (atv.semiempirical.AM1, atv.semiempirical.RM1, atv.semiempirical.MNDO, atv.semiempirical.PM3)
        },
        **{
            m.__name__: m
            for m in (
                atv.semiempirical.DFTB0,
                atv.semiempirical.GFN0,
                atv.semiempirical.GFN1,
                atv.semiempirical.GFN2,
                atv.semiempirical.IPEA,
            )
        },
        "DFTB2": _dftb2,
        "DFTB3": _dftb3,
    }.items()
]


@pytest.mark.parametrize("make", _METHODS)
class TestContract:
    XYZ = np.array([[0.0, 0.0, 0.0], [1.05, 0.02, 0.1], [-0.26, 0.95, -0.03]])

    def frame(self, units: str = "electronic") -> molpy.Frame:
        frame = _make_water_frame(self.XYZ, _BOX_MOPAC)
        frame.meta["units_style"] = units
        return frame

    def test_run_writes_no_force_columns(self, make) -> None:
        frame, method = self.frame(), make()
        result = method.calc_energy(frame)
        assert isinstance(result, atv.semiempirical.EnergyResult)
        assert result.converged and result.iterations >= 0
        assert result.energy_ha * 27.211386245988 == pytest.approx(frame.meta["energy"], rel=1e-9)
        assert not {"fx", "fy", "fz"} & set(frame["atoms"].keys())
        other = self.frame()
        atv.single_point(other, make())
        assert other.meta["energy"] == frame.meta["energy"] < 0
        np.testing.assert_array_equal(other["atoms"]["charge"], frame["atoms"]["charge"])
        for key in ("fx", "fy", "fz"):
            frame["atoms"][key] = np.full(3, 7.0)
        atv.single_point(frame, method)
        for key in ("fx", "fy", "fz"):
            np.testing.assert_array_equal(frame["atoms"][key], np.full(3, 7.0))

    def test_forces_returns_the_frame_columns(self, make) -> None:
        frame, method = self.frame(), make()
        forces = method.calc_forces(frame)
        columns = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
        np.testing.assert_array_equal(columns, forces)
        assert forces.shape == (3, 3) and np.abs(forces).max() > 0.1
        energy = frame.meta["energy"]
        method.calc_energy(frame)
        assert frame.meta["energy"] == pytest.approx(energy, abs=1e-8)

    def test_last_results_use_frame_units(self, make) -> None:
        electronic, real = self.frame(), self.frame("real")
        method = make()
        assert np.isnan(method.last_energy()) and len(method.last_charges()) == 0
        forces = method.calc_forces(electronic)
        kcal = 23.060547830619  # kcal/mol per eV, exact SI constants
        for frame, scale in ((electronic, 1.0), (real, kcal)):
            result = make()
            np.testing.assert_allclose(result.calc_forces(frame), forces * scale, rtol=1e-7, atol=1e-6)
            assert result.last_energy() == pytest.approx(frame.meta["energy"], rel=1e-14)
            assert result.last_energy() == pytest.approx(method.last_energy() * scale, rel=1e-9)
            np.testing.assert_allclose(result.last_charges(), frame["atoms"]["charge"], atol=1e-7)
            assert result.last_charges().sum() == pytest.approx(0, abs=1e-6)


# ── AM1 construction (parameters assigned in the constructor) ───────


class TestAM1:
    def test_default_construction(self) -> None:
        """AM1() carries the documented defaults."""
        m = atv.semiempirical.AM1()
        assert m.charge == 0
        assert m.multiplicity == 1
        assert m.max_iter == 200
        assert m.density_tol == pytest.approx(1e-8)
        assert m.energy_tol == pytest.approx(1e-10)

    def test_doublet_requires_odd_electron_count(self) -> None:
        frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), 20.0)
        with pytest.raises(RuntimeError, match="multiplicity"):
            atv.semiempirical.AM1(multiplicity=2).calc_energy(frame)
        ion = atv.semiempirical.AM1(charge=1, multiplicity=2)
        ion.calc_energy(frame)
        assert ion.has_density()
        assert ion.last_charges().sum() == pytest.approx(1.0)

    def test_kwargs_roundtrip(self) -> None:
        """Constructor kwargs land on the matching getters."""
        m = atv.semiempirical.AM1(charge=-1, multiplicity=2, sto6g=True)
        assert (m.charge, m.multiplicity, m.sto6g) == (-1, 2, True)

    def test_set_convergence_derives_energy_tolerance(self) -> None:
        m = atv.semiempirical.AM1()
        m.set_convergence(density_tol=1e-6)
        assert m.energy_tol == pytest.approx(1e-8)
        m.set_convergence(density_tol=1e-6, energy_tol=1e-9)
        assert m.energy_tol == pytest.approx(1e-9)
        with pytest.raises(ValueError, match="AM1: density_tol"):
            m.set_convergence(0)

    @pytest.mark.parametrize(
        "factory", [atv.semiempirical.AM1, atv.semiempirical.RM1, atv.semiempirical.MNDO, atv.semiempirical.PM3]
    )
    def test_identity_and_live_controls(self, factory) -> None:
        """Identity is fixed; numerical controls belong to the mounted method."""
        from atomiverse._binding import _cpp

        m = factory()
        assert isinstance(m, getattr(_cpp, factory.__name__))
        assert m.device == "cpu"
        for name in ("charge", "multiplicity", "max_iter", "density_tol", "energy_tol"):
            with pytest.raises(AttributeError):
                setattr(m, name, 2)
        m.set_max_iter(300)
        m.set_convergence(1e-9, 1e-11)
        assert (m.max_iter, m.density_tol, m.energy_tol) == (300, 1e-9, 1e-11)
        assert callable(m.calc_energy) and callable(m.calc_forces)
        assert not m.has_density()
        assert (
            atv.semiempirical.AM1Result
            is atv.semiempirical.RM1Result
            is atv.semiempirical.MNDOResult
            is atv.semiempirical.PM3Result
        )

    @pytest.mark.parametrize(
        "factory", [atv.semiempirical.AM1, atv.semiempirical.RM1, atv.semiempirical.MNDO, atv.semiempirical.PM3]
    )
    def test_borrowed_evaluate_keeps_method_alive(self, factory) -> None:
        """Mounting adds an owning Python reference without cloning controls."""
        import sys

        method = factory()
        before = sys.getrefcount(method)
        evaluation = atv.Evaluate().set_evaluator(method)
        assert sys.getrefcount(method) > before
        method.set_max_iter(7)
        assert method.max_iter == 7
        del evaluation
        assert sys.getrefcount(method) == before

    @pytest.mark.parametrize(
        "factory", [atv.semiempirical.AM1, atv.semiempirical.RM1, atv.semiempirical.MNDO, atv.semiempirical.PM3]
    )
    @pytest.mark.parametrize("driver_name", ["MD", "Minimize"])
    def test_loop_mount_keeps_native_method(self, factory, driver_name) -> None:
        import sys

        from atomiverse._binding import _cpp

        if not hasattr(_cpp, driver_name):
            pytest.skip(f"{driver_name} binding not built")
        method = factory()
        count = sys.getrefcount(method)
        driver = {"MD": lambda: atv.md.MD, "Minimize": lambda: atv.minimizer.Minimize}[driver_name]()().set_evaluator(
            method
        )
        assert sys.getrefcount(method) > count
        method.set_max_iter(11)
        assert not method.has_density()
        del driver
        assert sys.getrefcount(method) == count

    @pytest.mark.parametrize(
        "factory", [atv.semiempirical.AM1, atv.semiempirical.RM1, atv.semiempirical.MNDO, atv.semiempirical.PM3]
    )
    def test_backend_selection_is_explicit(self, factory) -> None:
        from atomiverse._binding import _cpp

        with pytest.raises(ValueError, match="Unknown device"):
            factory(device="metal")
        if not hasattr(_cpp, "_Cuda" + factory.__name__):
            with pytest.raises(ValueError, match="CUDA"):
                factory(device="cuda")
        else:
            method = factory(device="cuda")
            assert isinstance(method, getattr(_cpp, "_Cuda" + factory.__name__))
            assert method.device == "cuda"
            with pytest.raises(ValueError, match="same device"):
                atv.Evaluate().set_evaluator(method)

    @pytest.mark.parametrize("factory", [atv.semiempirical.MNDO, atv.semiempirical.PM3])
    @pytest.mark.parametrize("identity", [{"charge": 1}, {"multiplicity": 3}])
    def test_cpu_new_method_identity_rejected_before_scf(self, factory, identity) -> None:
        """CPU stores identity in the ctor, then rejects unsupported preparation."""
        method = factory(**identity)
        for key, value in identity.items():
            assert getattr(method, key) == value
        frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), 20.0)
        frame.meta["energy"] = 123.0
        with pytest.raises(ValueError, match="neutral closed-shell"):
            method.calc_energy(frame)
        assert not method.has_density()
        assert np.isnan(method.last_energy())
        assert frame.meta["energy"] == 123.0

    @pytest.mark.parametrize("factory", [atv.semiempirical.MNDO, atv.semiempirical.PM3])
    @pytest.mark.parametrize("identity", [{"charge": 1}, {"multiplicity": 3}])
    def test_cuda_new_method_identity_rejected_at_construction(self, factory, identity) -> None:
        from atomiverse._binding import _cpp

        if not hasattr(_cpp, "_Cuda" + factory.__name__):
            pytest.skip("CUDA binding not built")
        with pytest.raises(ValueError, match=r"zero charge|closed-shell molecules only"):
            factory(device="cuda", **identity)


# ── CH4 single point: energy channel + charge write-back ────────────


class TestAM1SinglePointCH4:
    def test_energy_written_back_finite_negative(self, am1_ch4) -> None:
        """Typed frame metadata energy [eV] is finite and negative."""
        frame, _ = am1_ch4
        assert "scalars" not in frame
        assert "stress" not in frame
        energy = frame.meta["energy"]
        assert isinstance(energy, float)
        assert np.isfinite(energy)
        assert energy < 0.0

    def test_frame_charge_column_matches_oracle(self, am1_ch4) -> None:
        """The molpy.Frame charge column carries the 5 Mulliken charges
        within the float-storage tolerance (write_back contract)."""
        frame, _ = am1_ch4
        charges = np.asarray(frame["atoms"]["charge"], dtype=np.float64)
        assert charges.shape == (5,)
        assert charges[0] == pytest.approx(_ORACLE_C, abs=_TOL_FRAME_CHARGE)
        for i in range(1, 5):
            assert charges[i] == pytest.approx(_ORACLE_H, abs=_TOL_FRAME_CHARGE), f"atom {i}"

    def test_last_charges_match_oracle(self, am1_ch4) -> None:
        """last_charges() (always double) match the pinned oracle at the C++
        unit test's own tolerance."""
        _, method = am1_ch4
        np.testing.assert_allclose(
            method.last_charges(), [_ORACLE_C] + [_ORACLE_H] * 4, rtol=0, atol=_TOL_RESULT_CHARGE
        )


# ── py-am1-forces: forces(frame) — array out AND fx/fy/fz written back ──


class TestAM1Forces:
    """``AM1.calc_forces(frame)``: nuclear forces [eV/Å].

    Each solve is shared by a class-scoped fixture (an AM1 SCF plus the
    fixed-density displacement sweep is the expensive part). The fixtures
    are ``@staticmethod`` because a class-scoped fixture written as an
    instance method binds an instance pytest throws away before the tests
    run; nothing here needs ``self``.
    """

    @pytest.fixture(scope="class")
    @staticmethod
    def ch4_forces() -> tuple[molpy.Frame, np.ndarray, atv.semiempirical.AM1]:
        """One AM1 force evaluation on the pinned CH4 geometry."""
        frame = _make_ch4_frame()
        method = atv.semiempirical.AM1()
        forces = np.asarray(method.calc_forces(frame), dtype=np.float64)
        return frame, forces, method

    @pytest.fixture(scope="class")
    @staticmethod
    def water_optimum() -> tuple[molpy.Frame, np.ndarray]:
        """AM1 forces at MOPAC's published AM1 optimum for water."""
        frame = _make_water_frame(_c2v_water_coords(_R_OH_MOPAC, _HOH_MOPAC_DEG), _BOX_MOPAC)
        forces = np.asarray(atv.semiempirical.AM1().calc_forces(frame), dtype=np.float64)
        return frame, forces

    @pytest.fixture(scope="class")
    @staticmethod
    def water_stretched() -> tuple[molpy.Frame, np.ndarray]:
        """The same optimum with H1 pushed +0.01 Å along its own O-H axis.

        H1 sits on +x with O at the origin, so the O->H1 unit vector IS +x
        and the stretch is a pure bond elongation — no rotation, no angle
        change, which is what makes the sign of F_x(H1) readable.
        """
        coords = _c2v_water_coords(_R_OH_MOPAC, _HOH_MOPAC_DEG)
        coords[1, 0] += _STRETCH_A
        frame = _make_water_frame(coords, _BOX_MOPAC)
        forces = np.asarray(atv.semiempirical.AM1().calc_forces(frame), dtype=np.float64)
        return frame, forces

    @pytest.fixture(scope="class")
    @staticmethod
    def water_distorted() -> tuple[molpy.Frame, np.ndarray]:
        """The distorted fixture."""
        coords = np.array(
            [[0.0, 0.0, 0.0], [1.05, 0.0, 0.0], [-0.26, 1.0, 0.0]],
            dtype=np.float64,
        )
        frame = _make_water_frame(coords, _BOX_FORCE)
        forces = np.asarray(atv.semiempirical.AM1().calc_forces(frame), dtype=np.float64)
        return frame, forces

    # ── shape / finiteness / write-back ──

    def test_returns_n_by_three_array(self, ch4_forces: tuple[molpy.Frame, np.ndarray, atv.semiempirical.AM1]) -> None:
        _, forces, _ = ch4_forces
        assert forces.shape == (5, 3)

    def test_forces_finite(self, ch4_forces: tuple[molpy.Frame, np.ndarray, atv.semiempirical.AM1]) -> None:
        _, forces, _ = ch4_forces
        assert np.all(np.isfinite(forces))

    def test_forces_translation_invariance(
        self, ch4_forces: tuple[molpy.Frame, np.ndarray, atv.semiempirical.AM1]
    ) -> None:
        """Σ_A F_A = 0 per component, at the C++ case's own net-force gate
        (1e-5 eV/Å): a rigid translation of an
        isolated molecule cannot change its energy."""
        _, forces, _ = ch4_forces
        assert forces.sum(axis=0) == pytest.approx(np.zeros(3), abs=_TOL_NET_FORCE_EV_A)

    # ── Physics: stationarity, non-triviality, displacement response ──

    def test_forces_stationary_at_mopac_optimum(self, water_optimum: tuple[molpy.Frame, np.ndarray]) -> None:
        """MOPAC's AM1 optimum is stationary on ATV's AM1 surface too.

        Gate: 5e-3 eV/Å. If ATV's AM1 is the
        same functional as MOPAC's, the geometry MOPAC converged to must
        have a vanishing gradient here as well.
        """
        _, forces = water_optimum
        max_force = float(np.max(np.abs(forces)))
        assert max_force <= _TOL_STATIONARY_EV_A, (
            f"max|F| = {max_force!r} eV/Å at MOPAC's AM1 optimum exceeds the "
            f"C++ case's stationarity gate {_TOL_STATIONARY_EV_A!r}"
        )

    def test_forces_do_not_vanish_off_optimum(self, water_distorted: tuple[molpy.Frame, np.ndarray]) -> None:
        """The distorted fixture keeps the stationarity gate honest.

        Non-triviality gate: sum of
        squared components >= 1e-10 (eV/Å)². This deliberately does NOT
        borrow kOffOptimumFloorEvA = 0.5 eV/Å — that floor is pinned for
        the MOPAC *input* geometry (1.0 Å, 105°), not for this fixture.
        """
        _, forces = water_distorted
        force_sq = float(np.sum(forces**2))
        assert force_sq >= _MIN_FORCE_SQ_EV_A, f"forces vanished on distorted water (sum|F|² = {force_sq!r})"

    def test_distorted_forces_translation_invariance(self, water_distorted: tuple[molpy.Frame, np.ndarray]) -> None:
        """Σ_A F_A = 0 on the distorted fixture — this is exactly the check
        same 1e-5 eV/Å gate."""
        _, forces = water_distorted
        assert forces.sum(axis=0) == pytest.approx(np.zeros(3), abs=_TOL_NET_FORCE_EV_A)

    def test_stretched_bond_raises_energy(
        self,
        water_optimum: tuple[molpy.Frame, np.ndarray],
        water_stretched: tuple[molpy.Frame, np.ndarray],
    ) -> None:
        """E(optimum + 0.01 Å O-H stretch) > E(optimum).

        The optimum is a minimum, so any displacement raises the energy;
        with an O-H force constant of order 50 eV/Å² the rise is ~2.6e-3 eV,
        far above the SCF energy tolerance (1e-10 eV by default). This is the
        cheapest statement that the force channel and the energy channel
        describe the same surface.
        """
        optimum_frame, _ = water_optimum
        stretched_frame, _ = water_stretched
        assert stretched_frame.meta["energy"] > optimum_frame.meta["energy"]

    def test_stretched_bond_force_points_back_at_oxygen(self, water_stretched: tuple[molpy.Frame, np.ndarray]) -> None:
        """The stretched H is pulled back toward O: F(H1)·d̂ < 0.

        d̂ = +x is the O->H1 direction (O is at the origin, H1 on +x), so a
        restoring force has a negative x component. The magnitude must also
        clear the stationarity gate — otherwise the sign would just be
        reading the residual gradient noise of the optimum rather than a
        real response to the displacement.
        """
        _, forces = water_stretched
        projection = float(forces[1, 0])
        assert projection < -_TOL_STATIONARY_EV_A, (
            f"F_x(H1) = {projection!r} eV/Å does not restore the stretched O-H bond (expected clearly negative)"
        )


# ── Fail-loud boundary: unsupported element ─────────────────────────


class TestUnsupportedElement:
    def test_z99_raises_runtime_error(self) -> None:
        """Z=99 has no AM1 parameters — single_point raises RuntimeError
        across the binding boundary (no fallback, no crash)."""
        frame = molpy.Frame()
        frame.meta["units_style"] = "electronic"
        atoms = molpy.Block()
        atoms.insert("x", np.array([0.0], dtype=np.float64))
        atoms.insert("y", np.array([0.0], dtype=np.float64))
        atoms.insert("z", np.array([0.0], dtype=np.float64))
        atoms.insert("mass", np.array([252.0], dtype=np.float64))
        atoms.insert("atomic_number", np.array([99], dtype=np.uint32))
        frame["atoms"] = atoms
        frame.box = molpy.Box.cube(20.0)

        with pytest.raises(RuntimeError):
            atv.single_point(frame, atv.semiempirical.AM1())


# ── Fail-loud boundary: overlapping nuclei and an exhausted SCF ──────

#: A carbon 0.64 Å from methane's carbon — the C13–C101 fault (0.643 Å) of
#: the 205-atom assembly that made AM1 iterate to "did not converge". The
#: NDDO limit is 0.6 × (r_C + r_C) = 0.912 Å (Cordero covalent radii).
_STRAY_C_Z = 0.64  # [Å]


def _ch4_with_stray_carbon() -> molpy.Frame:
    frame = _make_ch4_frame()
    atoms = frame["atoms"]
    grown = molpy.Block()
    for key, extra in (("x", 0.0), ("y", 0.0), ("z", _STRAY_C_Z), ("mass", 12.011)):
        grown.insert(key, np.append(np.asarray(atoms[key], dtype=np.float64), extra))
    grown.insert("atomic_number", np.append(np.asarray(atoms["atomic_number"]), 6).astype(np.uint32))
    frame["atoms"] = grown
    return frame


class TestImpossibleGeometry:
    @pytest.mark.parametrize(
        "factory", [atv.semiempirical.AM1, atv.semiempirical.RM1, atv.semiempirical.MNDO, atv.semiempirical.PM3]
    )
    def test_overlap_refused_before_scf_with_pair_named(self, factory) -> None:
        method = factory()
        with pytest.raises(ValueError, match="before the SCF") as excinfo:
            atv.single_point(_ch4_with_stray_carbon(), method)
        message = str(excinfo.value)
        assert "before the SCF" in message
        assert "1 atom pair" in message
        assert "C0-C5 0.640 A (limit 0.912 A)" in message
        assert np.isnan(method.last_energy())

    def test_am1bcc_refuses_the_same_geometry(self) -> None:
        mol = molpy.Atomistic()
        frame = _ch4_with_stray_carbon()
        atoms = frame["atoms"]
        added = [
            mol.add_atom(atomic_number=int(z), x=float(x), y=float(y), z=float(w))
            for z, x, y, w in zip(atoms["atomic_number"], atoms["x"], atoms["y"], atoms["z"], strict=True)
        ]
        for i in (1, 2, 3, 4, 5):
            mol.add_bond(added[0], added[i], bond_type=1, bond_number=1)
        model = atv.semiempirical.AM1BCCCharges(method=atv.semiempirical.AM1(charge=0), correction="bcc")
        with pytest.raises(ValueError, match=r"C0-C5 0\.640 A .*before the SCF|before the SCF.*C0-C5 0\.640 A"):
            model.assign(mol)

    def test_h2_bond_length_is_legal(self) -> None:
        frame = molpy.Frame()
        frame.meta["units_style"] = "electronic"
        atoms = molpy.Block()
        atoms.insert("x", np.array([0.0, 0.74]))
        atoms.insert("y", np.zeros(2))
        atoms.insert("z", np.zeros(2))
        atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint32))
        frame["atoms"] = atoms
        method = atv.semiempirical.AM1()
        atv.single_point(frame, method)
        assert np.isfinite(method.last_energy())


def _make_h2_frame(length: float) -> molpy.Frame:
    """H2 along z with bond *length* [Å]."""
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(30.0)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.ones(2, dtype=np.uint32))
    for key, column in zip("xyz", ([0.0, 0.0], [0.0, 0.0], [0.0, length]), strict=True):
        atoms.insert(key, np.array(column))
    frame["atoms"] = atoms
    return frame


@needs("ATV_BUILD_VIB")
def test_hessian_uses_the_sto6g_overlaps_of_am1():
    """The curvature of H2 is the slope of the forces of the same method."""
    curvature = {}
    for sto6g in (False, True):
        method = atv.semiempirical.AM1(sto6g=sto6g)
        method.set_convergence(1e-11)
        driver = atv.vibration.Hessian()
        driver.set_evaluator(method)
        curvature[sto6g] = driver.run(_make_h2_frame(0.74)).hessian[5, 5]
        slope = [method.calc_forces(_make_h2_frame(0.74 + shift))[1, 2] for shift in (-1e-3, 1e-3)]
        assert curvature[sto6g] == pytest.approx((slope[0] - slope[1]) / 2e-3, abs=1e-4)
    assert abs(curvature[True] - curvature[False]) > 1e-3  # eV/Å², far above the tolerance


@needs("ATV_BUILD_VIB")
@pytest.mark.parametrize("name", ["GFN0", "GFN1", "GFN2", "PM3"])
def test_hessian_differentiates_the_forces_of_the_method(name) -> None:
    method = getattr(atv.semiempirical, name)()
    driver = atv.vibration.Hessian()
    driver.set_evaluator(method)
    curvature = driver.run(_make_h2_frame(0.74)).hessian[5, 5]
    slope = [method.calc_forces(_make_h2_frame(0.74 + shift))[1, 2] for shift in (-1e-3, 1e-3)]
    assert curvature > 1.0
    assert curvature == pytest.approx((slope[0] - slope[1]) / 2e-3, rel=1e-4)


class TestScfExhaustion:
    def test_message_reports_iterations_residuals_and_thresholds(self) -> None:
        method = atv.semiempirical.AM1()
        method.set_max_iter(2)
        with pytest.raises(RuntimeError) as excinfo:
            atv.single_point(_make_ch4_frame(), method)
        message = str(excinfo.value)
        assert "AM1 SCF did not converge in 2 iteration(s)" in message
        assert "density_tol 1.000e-08" in message
        assert "energy_tol 1.000e-10 eV" in message
        match = re.search(r"max\|dP\| = (\S+) .*\|dE\| = (\S+) eV", message)
        assert match, message
        # Two iterations of a cold start are far from both thresholds.
        assert float(match.group(1)) > 1e-8
        assert math.isfinite(float(match.group(2)))
        assert np.isnan(method.last_energy())


# ── Mulliken parity with AmberTools SQM on a 71-atom molecule ────────

#: SQM prints Mulliken charges to 1e-3 e, so rounding alone allows 5e-4 e;
#: up to another 5e-4 e covers its STO-6G overlap and legacy constants.
#: Observed maximum: 5.99e-4 e.
_TOL_SQM_CHARGE = 1.0e-3  # [e]
#: H-capped PBIX-Br repeat unit: atomic number, position [Å] and the Mulliken
#: charge of AmberTools 26.1 SQM (AM1, scfconv 1e-8, no optimization).
_SQM_MONOMER = [
    (6, 5.057146, -1.835262, 1.749825, -0.208),
    (6, 4.617435, -0.828290, 0.683967, -0.027),
    (6, 5.857493, -0.195827, 0.149660, -0.203),
    (6, 3.623556, 0.160145, 1.268840, -0.135),
    (6, 2.722541, 0.454252, 0.124461, 0.039),
    (6, 2.722970, -0.821815, -0.629536, -0.074),
    (6, 1.847291, -1.370100, -1.562579, -0.107),
    (6, 2.103990, -2.621721, -2.126998, -0.132),
    (6, 3.219713, -3.361004, -1.791256, -0.127),
    (6, 4.085909, -2.817219, -0.867394, -0.117),
    (6, 3.827099, -1.586837, -0.317000, -0.075),
    (6, 3.225853, 1.502641, -0.831550, -0.144),
    (6, 2.587776, 2.745811, -0.321831, -0.023),
    (6, 2.344869, 3.774199, -1.403861, -0.202),
    (6, 3.453085, 3.387446, 0.740201, -0.205),
    (6, 1.313661, 2.242678, 0.239693, -0.049),
    (6, 0.135757, 2.898555, 0.517450, -0.149),
    (6, -0.959581, 2.237642, 1.052004, 0.083),
    (8, -2.087837, 3.008063, 1.287454, -0.309),
    (6, -0.918745, 0.868460, 1.334993, -0.084),
    (6, -2.105499, 0.222160, 1.901014, -0.075),
    (6, -1.881085, -1.025483, 2.671668, 0.431),
    (9, -3.145645, -1.451009, 3.110210, -0.174),
    (9, -1.166738, -0.804692, 3.843940, -0.153),
    (9, -1.368407, -2.055128, 1.936848, -0.147),
    (6, -3.175679, 0.011229, 0.893806, -0.079),
    (6, -3.131531, -1.001686, -0.051520, -0.103),
    (6, -4.138933, -1.194651, -0.982841, -0.130),
    (6, -5.241398, -0.374857, -1.006792, -0.064),
    (6, -6.355824, -0.522724, -1.974328, -0.123),
    (6, -7.441234, -1.427483, -1.480363, -0.163),
    (6, -6.953261, -2.825141, -1.197378, -0.211),
    (35, -8.478489, -3.837584, -0.575575, -0.054),
    (6, -5.311376, 0.631819, -0.086675, -0.134),
    (6, -4.312606, 0.822804, 0.836518, -0.109),
    (6, 0.269108, 0.238566, 1.047997, -0.084),
    (6, 1.367581, 0.896562, 0.512997, -0.076),
    (1, 1.437082, -3.067559, -2.854341, 0.126),
    (1, 3.461213, -4.321497, -2.193564, 0.134),
    (1, -2.658087, 3.206892, 0.456578, 0.238),
    (1, -2.544430, 0.969419, 2.637489, 0.157),
    (1, 5.346795, -1.284274, 2.668272, 0.076),
    (1, 6.001885, -2.280854, 1.368621, 0.065),
    (1, 4.335477, -2.635735, 1.906826, 0.091),
    (1, 5.930303, -0.215861, -0.960830, 0.085),
    (1, 6.794985, -0.726408, 0.483557, 0.068),
    (1, 6.005054, 0.838088, 0.571123, 0.075),
    (1, 4.115575, 1.009645, 1.741547, 0.105),
    (1, 3.047016, -0.408607, 2.025206, 0.096),
    (1, 0.958291, -0.862117, -1.878137, 0.129),
    (1, 4.982346, -3.377260, -0.577571, 0.131),
    (1, 2.746492, 1.278455, -1.828933, 0.092),
    (1, 4.301395, 1.545192, -0.966648, 0.112),
    (1, 1.535483, 4.436362, -1.048689, 0.076),
    (1, 2.089568, 3.288683, -2.366738, 0.085),
    (1, 3.242298, 4.383778, -1.503138, 0.077),
    (1, 3.029818, 3.147015, 1.752790, 0.087),
    (1, 3.423835, 4.490125, 0.632229, 0.071),
    (1, 4.519111, 3.108195, 0.651345, 0.083),
    (1, 0.079676, 3.970936, 0.304374, 0.141),
    (1, -2.303257, -1.677496, -0.095385, 0.139),
    (1, -4.110528, -1.986513, -1.726267, 0.133),
    (1, -5.957880, -0.918137, -2.924391, 0.090),
    (1, -6.831303, 0.467499, -2.163004, 0.095),
    (1, -8.198600, -1.508145, -2.286560, 0.089),
    (1, -7.980418, -0.993923, -0.609278, 0.105),
    (1, -6.165657, -2.872183, -0.435351, 0.128),
    (1, -6.613174, -3.269460, -2.157774, 0.109),
    (1, -6.173653, 1.291960, -0.087211, 0.132),
    (1, -4.437718, 1.635061, 1.532541, 0.133),
    (1, 0.382042, -0.805796, 1.235246, 0.143),
]


def _sqm_monomer() -> tuple[molpy.Frame, np.ndarray]:
    table = np.array(_SQM_MONOMER)
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for axis, column in zip("xyz", table[:, 1:4].T, strict=True):
        atoms.insert(axis, column.copy())
    atoms.insert("atomic_number", table[:, 0].astype(np.uint32))
    frame["atoms"] = atoms
    return frame, table[:, 4]


class TestSqmMonomerParity:
    def test_mulliken_charges_match_sqm(self) -> None:
        frame, sqm_charges = _sqm_monomer()
        assert sqm_charges.shape == (71,)
        method = atv.semiempirical.AM1(charge=0)
        atv.single_point(frame, method)
        np.testing.assert_allclose(method.last_charges(), sqm_charges, rtol=0, atol=_TOL_SQM_CHARGE)


# ── AM1-BCC / ABCG2 charges (the GAFF / GAFF2 charge model) ─────────

#: Acetate at a fixed geometry, and the charges of AmberTools 26.1
#: antechamber there. Tolerance 6e-4 e: sqm prints its AM1 charges
#: to 1e-3 and antechamber corrects that rounded table.
_ACETATE_Z = [6, 6, 8, 8, 1, 1, 1]
_ACETATE_XYZ = [
    [0.000, 0.000, 0.000],
    [1.520, 0.000, 0.000],
    [2.145, 1.083, 0.000],
    [2.145, -1.083, 0.000],
    [-0.363, 0.000, 1.028],
    [-0.363, -0.890, -0.514],
    [-0.363, 0.890, -0.514],
]
_ACETATE_BONDS = [(0, 1), (1, 2), (1, 3), (0, 4), (0, 5), (0, 6)]
_ACETATE_BCC = [-0.204100, 0.899600, -0.861300, -0.861300, 0.009367, 0.009367, 0.009367]
_ACETATE_ABCG2 = [
    -0.204100,
    0.689000,
    -0.756000,
    -0.756000,
    0.009367,
    0.009367,
    0.009367,
]
_TOL_BCC = 6.0e-4  # [e]


def _make_acetate_frame(with_bonds: bool = True) -> molpy.Frame:
    """Acetate molpy.Frame: atomic numbers, positions [Å] and, unless
    *with_bonds* is False, the bonds block AM1-BCC types from."""
    xyz = np.array(_ACETATE_XYZ, dtype=np.float64)
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for axis, key in enumerate(("x", "y", "z")):
        atoms.insert(key, np.ascontiguousarray(xyz[:, axis]))
    atoms.insert("atomic_number", np.array(_ACETATE_Z, dtype=np.uint32))
    frame["atoms"] = atoms
    if with_bonds:
        bonds = molpy.Block()
        bonds.insert("atomi", np.array([i for i, _ in _ACETATE_BONDS], dtype=np.uint32))
        bonds.insert("atomj", np.array([j for _, j in _ACETATE_BONDS], dtype=np.uint32))
        bonds.insert("type_id", np.zeros(len(_ACETATE_BONDS), dtype=np.uint32))
        frame["bonds"] = bonds
    frame.box = molpy.Box.cube(40.0)
    return frame


class TestAM1BCCCharges:
    @pytest.mark.parametrize(
        "correction, expected",
        [("bcc", _ACETATE_BCC), ("abcg2", _ACETATE_ABCG2)],
    )
    def test_acetate_matches_antechamber(self, correction: str, expected: list[float]) -> None:
        """Equivalent atoms share one charge and the total is the net charge."""
        molecule = molpy.Atomistic.from_frame(_make_acetate_frame())
        method = atv.semiempirical.AM1(charge=-1, device="cpu")
        method.set_convergence(1e-10)
        model = atv.semiempirical.AM1BCCCharges(method=method, correction=correction)
        q = model.assign(molecule)
        raw = model.last_am1_result().mulliken_charges
        np.testing.assert_allclose(
            raw,
            [-0.272, 0.319, -0.596, -0.596, 0.048, 0.049, 0.049],
            atol=_TOL_BCC,
            rtol=0.0,
        )
        np.testing.assert_allclose(q, expected, atol=_TOL_BCC, rtol=0.0)
        assert q[2] == q[3] and q[4] == q[5] == q[6]
        assert q.sum() == pytest.approx(-1.0, abs=1e-6)

    def test_frame_without_bonds_raises(self) -> None:
        """BCC corrections are looked up per bond: a multi-atom frame with
        no bonds is refused before any SCF, never silently left as AM1."""
        molecule = molpy.Atomistic.from_frame(_make_acetate_frame(with_bonds=False))
        with pytest.raises(ValueError, match="no bonds"):
            atv.semiempirical.AM1BCCCharges(method=atv.semiempirical.AM1(charge=-1)).assign(molecule)


# tblite 0.8.0, GFN2-xTB singlepoint on the neutral closed-shell water below (Å).
# 0 K, max-iter 250, accuracy 5e-4 (RMS 1e-8), molecular-multipoles and
# electric-field in atomic units. Result.get("energy") relative to zero field,
# "charges" and negative "gradient", using 27.211386245988 eV/Eh and
# 1.8897261245650618 Bohr/Å. Checked against accuracy 5e-5.
_GFN2_WATER = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.10]])


@pytest.mark.parametrize(
    "field,shift,charges,forces",
    [
        (
            [0, 0, 0],
            0,
            [-0.5624169474894274, 0.2813498972705991, 0.2810670502188264],
            [
                [0.10250289745638119, 0.4541853316571367, 0.04883713243625544],
                [0.0247593445588406, -0.1894653041903643, -0.020372613353804945],
                [-0.12726224201522268, -0.2647200274667714, -0.028464519082450547],
            ],
        ),
        (
            [0.001, 0, 0],
            -0.014972279978628846,
            [-0.5634748322030823, 0.2832733574949322, 0.2802014747081465],
            [
                [0.08032388129629375, 0.4529605674374423, 0.04870543735886532],
                [0.029519514533540972, -0.1916464527058411, -0.02060714545224257],
                [-0.10984339582983438, -0.26131411473160293, -0.028098291906622882],
            ],
        ),
        (
            [-0.001, 0, 0],
            0.014862514166053225,
            [-0.5613567177910943, 0.2794238085451354, 0.2819329092459537],
            [
                [0.12439636370302991, 0.45535724991755694, 0.048963145152424434],
                [0.020359850460593666, -0.18726563524977943, -0.020136089811803513],
                [-0.14475621416362341, -0.26809161466777703, -0.02882705534062101],
            ],
        ),
        (
            [0, 0.001, 0],
            -0.019195568409395698,
            [-0.5637982955891045, 0.2809556400616364, 0.28284265552746524],
            [
                [0.10132955834346363, 0.4311900437571046, 0.0508116739985725],
                [0.024872576986628033, -0.1716465130765869, -0.02067917937448196],
                [-0.12620213533009128, -0.25954353068051705, -0.03013249462409062],
            ],
        ),
        (
            [0, -0.001, 0],
            0.019105461729037532,
            [-0.5610339399029334, 0.28174480468556173, 0.2792891352173723],
            [
                [0.10368669684841006, 0.4768775331937405, 0.046847130014350466],
                [0.024654951502145382, -0.20730460737693973, -0.02006456338071664],
                [-0.1283416483505563, -0.2695729258167996, -0.02678256663363386],
            ],
        ),
    ],
)
def test_gfn2_electric_field(field, shift, charges, forces):
    method = atv.semiempirical.GFN2()
    method.set_convergence(1e-8)
    method.set_max_iter(250)
    method.calc_energy(_make_water_frame(_GFN2_WATER, _BOX_FORCE))
    e0 = method.last_energy()
    assert e0 == pytest.approx(-137.97132301792504, abs=1e-4, rel=0)
    method.set_electric_field(field)
    np.testing.assert_array_equal(method.electric_field, field)
    frame = _make_water_frame(_GFN2_WATER, _BOX_FORCE)
    result = method.calc_energy(frame)
    energy = method.last_energy()
    assert energy - e0 == pytest.approx(shift, abs=1e-4, rel=0)
    assert frame.meta["energy"] == energy
    assert result.energy_ha * 27.211386245988 == pytest.approx(energy, abs=1e-10, rel=0)
    np.testing.assert_allclose(frame["atoms"]["charge"], charges, atol=1e-4, rtol=0)
    frame = _make_water_frame(_GFN2_WATER, _BOX_FORCE)
    actual = method.calc_forces(frame)
    assert method.last_energy() == frame.meta["energy"] == energy
    np.testing.assert_allclose(method.last_charges(), charges, atol=1e-4, rtol=0)
    np.testing.assert_allclose(actual, forces, atol=1e-3, rtol=0)
    for k, key in enumerate(("fx", "fy", "fz")):
        np.testing.assert_array_equal(frame["atoms"][key], actual[:, k])


def test_gfn2_electric_field_reset():
    method = atv.semiempirical.GFN2()
    forces = method.calc_forces(_make_water_frame(_GFN2_WATER, _BOX_FORCE))
    energy = method.last_energy()
    charges = method.last_charges()
    method.set_electric_field((0.001, 0, 0))
    method.calc_energy(_make_water_frame(_GFN2_WATER, _BOX_FORCE))
    assert method.last_energy() != energy
    method.set_electric_field((0, 0, 0))
    assert math.isnan(method.last_energy())
    assert method.last_charges().size == 0
    assert method.last_scc_iterations() == 0
    assert method.last_scc_residual() == 0
    np.testing.assert_array_equal(method.calc_forces(_make_water_frame(_GFN2_WATER, _BOX_FORCE)), forces)
    np.testing.assert_array_equal(method.last_charges(), charges)
    assert method.last_energy() == energy


def test_gfn2_electric_field_uses_input_origin():
    # Translating a charge Q by t in a uniform field changes E by -Q F·t.
    method = atv.semiempirical.GFN2(charge=2)
    method.set_max_iter(250)
    method.set_electric_field((0, 0, 0.001))
    method.calc_energy(_make_water_frame(_GFN2_WATER, _BOX_FORCE))
    energy = method.last_energy()
    moved = _make_water_frame(_GFN2_WATER + np.array([0, 0, 1]), _BOX_FORCE)
    forces = method.calc_forces(moved)
    net = 2 * 0.001 * 27.211386245988 * 1.8897261245650618
    assert method.last_energy() - energy == pytest.approx(-net, abs=1e-7, rel=0)
    np.testing.assert_allclose(forces.sum(axis=0), [0, 0, net], atol=1e-7, rtol=0)


def test_gfn2_publishes_in_frame_order():
    xyz = np.array([[0.0, 0.0, 0.0], [1.10, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    order = [0, 2, 1]
    method = atv.semiempirical.GFN2()
    forces = method.calc_forces(_make_water_frame(xyz, _BOX_FORCE))
    charges = method.last_charges()
    assert forces[1, 0] < -1
    np.testing.assert_allclose(
        method.calc_forces(_make_water_frame(xyz[order], _BOX_FORCE)), forces[order], atol=1e-6, rtol=0
    )
    np.testing.assert_allclose(method.last_charges(), charges[order], atol=1e-7, rtol=0)


@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
def test_gfn2_hydrogen_fluoride(order):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([1, 9], dtype=np.uint32)[order])
    atoms.insert("mass", np.array([1.008, 18.998403163])[order])
    atoms.insert("x", np.array([0.0, 1.12])[order])
    for axis in "yz":
        atoms.insert(axis, np.zeros(2))
    frame["atoms"] = atoms
    atv.semiempirical.GFN2().calc_forces(frame)
    q = frame["atoms"]["charge"]
    assert abs(sum(q)) < 1e-12
    h, f = order
    assert q[h] > 0 > q[f]
    assert frame["atoms"]["fx"][h] > 0 > frame["atoms"]["fx"][f]


def test_gfn2_single_point_rejects_neon():
    frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), 20.0)
    frame["atoms"]["atomic_number"] = np.array([10, 1, 1], dtype=np.uint32)
    with pytest.raises(RuntimeError, match="unsupported element Z=10"):
        atv.single_point(frame, atv.semiempirical.GFN2())


def test_gfn2_single_point_rejects_invalid_occupations(ch4_frame):
    with pytest.raises(RuntimeError, match="odd"):
        atv.single_point(ch4_frame, atv.semiempirical.GFN2(charge=1))
    with pytest.raises(ValueError, match="orbital capacity"):
        atv.single_point(ch4_frame, atv.semiempirical.GFN2(charge=-10))


def test_gfn2_single_point_reports_exhausted_scc(ch4_frame):
    method = atv.semiempirical.GFN2()
    method.set_max_iter(1)
    with pytest.raises(RuntimeError, match="SCC did not converge"):
        atv.single_point(ch4_frame, method)


class TestGFN0:
    def test_constructor(self):
        from atomiverse.semiempirical import GFN0

        assert atv.semiempirical.GFN0 is GFN0
        method = GFN0()
        assert method.charge == 0
        with pytest.raises(AttributeError):
            method.charge = 1

        assert method.multiplicity == 1
        with pytest.raises(AttributeError):
            method.multiplicity = 2
        with pytest.raises(ValueError, match="multiplicity"):
            GFN0(multiplicity=0)

    # xTB 6.8.0, neutral CH3 and CH2 at the first four and three positions below (Å).
    # --gfn 0 --chrg 0 --uhf (M-1) --etemp 0 --acc 1.0 --grad --json --norestart
    # gradient: SCF energy (Eh), negative gradients (Eh/bohr), converted to eV and eV/Å.
    # xtbout.json: partial charges (e).
    @pytest.mark.parametrize(
        "multiplicity,energy,charges,forces",
        [
            (
                2,
                -100.94557497165269,
                [-0.67826788, 0.22828793, 0.22443507, 0.22554489],
                [
                    [-0.3150768159341016, -0.08397182701910612, -0.07269012575011863],
                    [-0.6974711373204356, -0.35710161896582265, 0.01913392695970291],
                    [0.16769316744307797, -0.3451388769899207, -0.019699093626812342],
                    [0.8448547858114438, 0.786212322974834, 0.07325529241722857],
                ],
            ),
            (
                3,
                -83.12863146449453,
                [-0.45470483, 0.22689568, 0.22780915],
                [
                    [0.6822017659384456, 0.998163806575555, 0.009483017635655006],
                    [-0.23655201786240646, -0.5973184211933682, -0.018988668457941286],
                    [-0.4456497480760341, -0.4008453853822022, 0.00950565082228628],
                ],
            ),
        ],
        ids=["CH3", "CH2"],
    )
    @pytest.mark.parametrize("entry", ["calc_energy", "calc_forces"])
    def test_open_shell(self, multiplicity, energy, charges, forces, entry):
        xyz = np.array([[0.01, -0.02, 0.03], [1.09, 0.04, -0.05], [-0.53, 0.91, 0.13], [-0.58, -0.94, -0.07]])
        frame = molpy.Frame()
        frame.meta["units_style"] = "electronic"
        atoms = molpy.Block()
        atoms.insert("atomic_number", np.array([6, 1, 1, 1][: len(charges)], dtype=np.uint32))
        for key, column in zip("xyz", xyz[: len(charges)].T, strict=True):
            atoms.insert(key, column.copy())
        frame["atoms"] = atoms
        method = atv.semiempirical.GFN0(charge=0, multiplicity=multiplicity)
        assert method.multiplicity == multiplicity
        if entry == "calc_energy":
            result = method.calc_energy(frame)
            assert result.energy_ha * 27.211386245988 == pytest.approx(energy, abs=1e-4, rel=0)
        else:
            np.testing.assert_allclose(method.calc_forces(frame), forces, atol=1e-3, rtol=0)
            columns = np.column_stack([frame["atoms"][k] for k in ("fx", "fy", "fz")])
            np.testing.assert_allclose(columns, forces, atol=1e-3, rtol=0)
        assert frame.meta["energy"] == pytest.approx(energy, abs=1e-4, rel=0)
        np.testing.assert_allclose(frame["atoms"]["charge"], charges, atol=1e-6, rtol=0)
        assert np.sum(frame["atoms"]["charge"]) == pytest.approx(0, abs=1e-6)

    def test_single_point_ammonium(self):
        frame = _make_ch4_frame()
        frame.meta["units_style"] = "metal"
        frame["atoms"]["atomic_number"] = np.array([7, 1, 1, 1, 1], dtype=np.uint32)
        frame["atoms"]["mass"] = np.array([14.007] + [1.008] * 4)
        frame["atoms"]["charge"] = np.full(5, 42.0)
        method = atv.semiempirical.GFN0(charge=1)
        atv.single_point(frame, method)
        assert method.charge == 1
        assert np.isfinite(method.last_energy())
        assert frame.meta["energy"] == pytest.approx(method.last_energy())
        assert np.sum(frame["atoms"]["charge"]) == pytest.approx(1.0)

    @pytest.mark.parametrize("charge,multiplicity", [(0, 1), (1, 2)])
    def test_evaluate_reuses_method(self, charge, multiplicity):
        frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), 20.0)
        frame.meta["units_style"] = "metal"
        method = atv.semiempirical.GFN0(charge=charge, multiplicity=multiplicity)
        driver = atv.Evaluate(units="metal").set_evaluator(method)
        driver.run(frame)
        energy = method.last_energy()
        force = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
        assert np.isfinite(force).all() and np.any(force)
        assert np.sum(frame["atoms"]["charge"]) == pytest.approx(charge, abs=1e-6)
        del method
        frame["atoms"]["x"] = np.array([0.0, 1.1, -0.24])
        driver.run(frame)
        assert frame.meta["energy"] != pytest.approx(energy)

    @pytest.mark.parametrize("z,reason", [(9, "unsupported"), (7, "odd")])
    def test_single_point_rejects_invalid_molecule(self, z, reason):
        frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), 20.0)
        frame.meta["units_style"] = "metal"
        frame["atoms"]["atomic_number"] = np.array([z, 1, 1], dtype=np.uint32)
        with pytest.raises((ValueError, RuntimeError), match=reason):
            atv.single_point(frame, atv.semiempirical.GFN0())


class TestIPEA:
    @needs("ATV_BUILD_VIB")
    def test_hessian_owns_force_settings(self, ch4_frame):
        method = atv.semiempirical.IPEA()
        atv.single_point(ch4_frame, method)
        previous = method.last_energy(), method.last_scc_iterations()
        method.set_compute_vip(True)
        method.set_compute_vea(True)
        driver = atv.vibration.Hessian()
        driver.set_evaluator(method)
        method.set_max_iter(1)
        xyz = [np.array(ch4_frame["atoms"][key]) for key in "xyz"]
        result = driver.run(ch4_frame)
        matrix, modes = result.hessian, result.frequencies
        assert matrix.shape == (15, 15)
        assert np.isfinite(matrix).all()
        np.testing.assert_allclose(matrix, matrix.T, atol=1e-8, rtol=0)
        assert not result.is_linear and result.n_imaginary == 0
        assert modes.shape == (9,)
        assert np.isfinite(modes).all() and (modes > 0).all()
        np.testing.assert_allclose(driver.run(ch4_frame).hessian, matrix)
        for key, values in zip("xyz", xyz, strict=True):
            np.testing.assert_allclose(ch4_frame["atoms"][key], values, atol=1e-12, rtol=0)
        # A new geometry must get its own equilibrium populations.
        ch4_frame["atoms"]["x"] = xyz[0] * 1.05
        fresh = atv.vibration.Hessian()
        fresh.set_evaluator(atv.semiempirical.IPEA())
        np.testing.assert_allclose(
            driver.run(ch4_frame).hessian,
            fresh.run(ch4_frame).hessian,
            atol=1e-10,
            rtol=0,
        )
        assert method.compute_vip and method.compute_vea
        assert previous == (method.last_energy(), method.last_scc_iterations())
        with pytest.raises(RuntimeError, match="already run"):
            driver.set_evaluator(method)

    @needs("ATV_BUILD_VIB")
    def test_hessian_rejects_wrong_parity(self, ch4_frame):
        driver = atv.vibration.Hessian()
        driver.set_evaluator(atv.semiempirical.IPEA(charge=1))
        with pytest.raises(RuntimeError, match="parity"):
            driver.run(ch4_frame)

    @needs("ATV_BUILD_VIB")
    def test_hessian_preserves_doublet(self):
        frame = _gfn_frame([7, 1, 1], np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]))
        driver = atv.vibration.Hessian()
        driver.set_evaluator(atv.semiempirical.IPEA(multiplicity=2))
        matrix = driver.run(frame).hessian
        assert matrix.shape == (9, 9)
        assert np.isfinite(matrix).all()
        np.testing.assert_allclose(matrix, matrix.T, atol=1e-8, rtol=0)

    @needs("ATV_BUILD_VIB")
    def test_hessian_respects_scc_limit(self, ch4_frame):
        driver = atv.vibration.Hessian()
        method = atv.semiempirical.IPEA()
        method.set_max_iter(1)
        driver.set_evaluator(method)
        with pytest.raises(RuntimeError, match="SCC did not converge in 1"):
            driver.run(ch4_frame)

    def test_constructor_and_controls(self):
        from atomiverse.semiempirical import IPEA

        assert IPEA is atv.semiempirical.IPEA
        method = IPEA(charge=2, multiplicity=1)
        assert (method.charge, method.multiplicity) == (2, 1)
        assert not (method.compute_vip or method.compute_vea)
        method.set_convergence(1e-9)
        method.set_max_iter(150)
        method.set_mixing(0.3)
        assert (method.tol, method.max_iter, method.mix_beta) == (1e-9, 150, 0.3)

    def test_built_copy_computes_water_cation_affinity(self):
        from atomiverse._binding import require_cpp

        frame = _make_water_frame(np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]), 20.0)
        source = atv.semiempirical.IPEA(charge=1, multiplicity=2)
        source.set_compute_vea(True)
        copied = require_cpp()._test_ipea_copy_vea(source, frame)
        assert not source.compute_vea and np.isnan(source.last_vea())
        assert copied.vea_multiplicity == 1
        assert np.isfinite(copied.last_vea())
        assert np.isnan(copied.last_vip())

    def test_vertical_energies_only_on_request(self, ch4_frame):
        method = atv.semiempirical.IPEA()
        method.calc_energy(ch4_frame)
        assert np.isnan([method.last_vip(), method.last_vea()]).all()
        method.set_compute_vip(True)
        method.set_compute_vea(True)
        method.calc_energy(ch4_frame)
        assert method.last_vip() > 0 > method.last_vea()

        # tblite 0.8.0 IPEA1-xTB, ch4_frame, 300 K, accuracy 0.01,
        # Q=0,+1,-1 with uhf=0,1,1. Both gaps include the 4.84550412446845 eV shift.
        assert method.last_energy() == pytest.approx(-127.09010863132106, abs=1e-4, rel=0)
        assert method.last_vip() == pytest.approx(13.009543935492529, abs=1e-4, rel=0)
        assert method.last_vea() == pytest.approx(-1.4559509721342274, abs=1e-4, rel=0)
        cation = atv.semiempirical.IPEA(charge=1, multiplicity=2)
        cation.calc_energy(ch4_frame)
        assert cation.last_energy() == pytest.approx(-109.23506057136008, abs=1e-4, rel=0)

    @pytest.mark.parametrize("index, q, spin", [(0, 0, 2), (1, 1, 1), (2, -1, 1), (3, 1, 3), (4, -1, 3)])
    def test_allyl_free_energy_charges_and_forces(self, index, q, spin):
        # tblite 0.8.0 IPEA1-xTB singlepoint, uhf=M-1, no spin polarization,
        # accuracy 0.01, 250 iterations, kT=300*3.166808578545117e-6 Eh.
        # Each row in the order above is E [eV], charges [e], -gradient [eV/Å]
        # using 27.211386245988 eV/Eh and 1.8897261245650618 Bohr/Å.
        xyz = np.array(
            [
                [-1.215, -0.348, 0.012],
                [0, 0.358, 0],
                [1.196, -0.351, -0.009],
                [-2.154, 0.193, 0.031],
                [-1.217, -1.432, -0.015],
                [0.011, 1.439, 0.023],
                [2.142, 0.182, -0.021],
                [1.199, -1.442, 0.018],
            ]
        )
        frame = _gfn_frame([6, 6, 6, 1, 1, 1, 1, 1], xyz)
        pin = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/ipea_allyl.npy")[index]
        method = atv.semiempirical.IPEA(charge=q, multiplicity=spin)
        method.set_convergence(2e-7)
        if q == 0:
            method.set_compute_vip(True)
            method.set_compute_vea(True, daughter_multiplicity=3)
        forces = method.calc_forces(frame)
        assert method.last_scc_residual() < method.tol
        assert method.last_energy() == pytest.approx(pin[0], abs=1e-4, rel=0)
        assert frame.meta["energy"] == method.last_energy()
        np.testing.assert_allclose(method.last_charges(), pin[1:9], atol=1e-4, rtol=0)
        np.testing.assert_allclose(frame["atoms"]["charge"], pin[1:9], atol=1e-4, rtol=0)
        np.testing.assert_allclose(forces, pin[9:].reshape(-1, 3), atol=1e-3, rtol=0)
        np.testing.assert_array_equal(np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]), forces)
        if q == 0:
            # From the same five energies, subtract 0.178069 * 27.21138505 eV once.
            assert (method.vip_multiplicity, method.vea_multiplicity) == (1, 3)
            assert method.last_vip() == pytest.approx(7.50900513874047, abs=1e-4, rel=0)
            assert method.last_vea() == pytest.approx(-1.462486936428638, abs=1e-4, rel=0)
            method.set_compute_vip(True, daughter_multiplicity=3)
            assert np.isnan(method.last_vip()) and np.isfinite(method.last_vea())
            method.set_compute_vea(True)
            assert np.isnan(method.last_vea())
            method.calc_energy(frame)
            assert (method.vip_multiplicity, method.vea_multiplicity) == (3, 1)
            assert method.last_vip() == pytest.approx(11.221396740364876, abs=1e-4, rel=0)
            assert method.last_vea() == pytest.approx(0.5470179887161635, abs=1e-4, rel=0)

    def test_invalid_parent_and_daughter_counts(self, ch4_frame):
        with pytest.raises(ValueError, match="multiplicity must be positive"):
            atv.semiempirical.IPEA(multiplicity=0)
        with pytest.raises(RuntimeError, match="parity"):
            atv.single_point(ch4_frame, atv.semiempirical.IPEA(charge=1))
        method = atv.semiempirical.IPEA(multiplicity=2)
        for switch in (method.set_compute_vip, method.set_compute_vea):
            with pytest.raises(ValueError, match="disabled"):
                switch(False, daughter_multiplicity=1)
            with pytest.raises(ValueError, match="differ by one"):
                switch(True, daughter_multiplicity=2)
        h = _gfn_frame([1], np.zeros((1, 3)))
        method.set_compute_vip(True)
        method.calc_energy(h)
        assert np.isfinite(method.last_vip()) and np.isnan(method.last_vea())
        method.set_compute_vip(True, 3)
        with pytest.raises(RuntimeError, match="too few electrons"):
            method.calc_energy(h)
        assert np.isnan(method.last_vip())

    def test_single_point_rejects_unsupported_species(self):
        frame = molpy.Frame()
        frame.meta["units_style"] = "electronic"
        frame.box = molpy.Box.cube(20.0)
        atoms = molpy.Block()
        for axis in "xyz":
            atoms.insert(axis, np.zeros(1))
        atoms.insert("atomic_number", np.array([9], dtype=np.uint32))
        frame["atoms"] = atoms
        with pytest.raises(RuntimeError, match="unsupported element Z=9"):
            atv.single_point(frame, atv.semiempirical.IPEA())


def _gfn_frame(numbers, xyz):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(60.0)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    for key, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, column.copy())
    frame["atoms"] = atoms
    return frame


# xtb 6.8.0 (103e542), neutral singlets, XYZ in Å in the data file.
# --gfn 1 --grad --chrg 0 --uhf 0 --etemp 300 --acc 0.0001 --iterations 500 --norestart --json
# xtbout.json total energy (Eh), partial charges, fractional occupation and
# gradient file (-Eh/Bohr), converted with 27.211386245988 eV/Eh and 1.8897261245650618 Bohr/Å.
_GFN1_PS = [json.loads(line) for line in (Path(__file__).parent / "data/gfn1_ps.jsonl").read_text().splitlines()]


def _gfn_ps_geometry(pin, operation):
    numbers = pin["Z"]
    xyz = np.array(pin["xyz_A"])
    charges = pin["charges"]
    forces = np.array(pin["forces_eV_A"])
    if operation == "reordered":
        numbers, xyz, charges, forces = numbers[::-1], xyz[::-1], charges[::-1], forces[::-1]
    elif operation == "rotated":
        rotation = np.array([[0.36, -0.8, 0.48], [0.48, 0.6, 0.64], [-0.8, 0, 0.6]])
        xyz = xyz @ rotation.T + [2.2, -0.42, 1.81]
        forces = forces @ rotation.T
    frame = _gfn_frame(numbers, xyz)
    return frame, charges, forces


# xtb 6.8.0, XYZ in Å, --gfn 0 --grad --chrg Q --uhf (M-1) --etemp 0 --acc 1 --json --norestart.
# gradient SCF energy and negative derivatives converted with 27.211386245988 eV/Eh
# and 1.8897261245650618 Bohr/Å. Charges are xtbout.json partial charges.
_GFN0_PS = [json.loads(line) for line in (Path(__file__).parent / "data/gfn0_ps.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("pin", _GFN0_PS, ids=lambda p: p["case"])
@pytest.mark.parametrize("operation", ["energy", "forces", "reordered", "rotated"])
def test_gfn0_phosphorus_sulfur(pin, operation):
    frame, charges, forces = _gfn_ps_geometry(pin, operation)
    frame["atoms"]["charge"] = np.full(len(charges), 42.0)
    method = atv.semiempirical.GFN0(charge=pin["charge"], multiplicity=pin["multiplicity"])
    if operation == "energy":
        result = method.calc_energy(frame)
        assert result.energy_ha * 27.211386245988 == pytest.approx(pin["energy_eV"], abs=1e-4, rel=0)
    else:
        actual = method.calc_forces(frame)
        np.testing.assert_allclose(actual, forces, atol=1e-3, rtol=0)
        np.testing.assert_array_equal(actual, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))
    assert frame.meta["energy"] == pytest.approx(pin["energy_eV"], abs=1e-4, rel=0)
    np.testing.assert_allclose(frame["atoms"]["charge"], charges, atol=1e-6, rtol=0)
    assert np.sum(frame["atoms"]["charge"]) == pytest.approx(pin["charge"], abs=1e-6, rel=0)


@pytest.mark.parametrize("z", [9, 14, 17])
@pytest.mark.parametrize("entry", ["calc_energy", "calc_forces"])
def test_gfn0_unsupported_species(z, entry):
    frame = _gfn_frame([15, 16, z], np.arange(9, dtype=float).reshape(-1, 3))
    with pytest.raises(RuntimeError, match=f"unsupported element Z={z}"):
        getattr(atv.semiempirical.GFN0(), entry)(frame)


@pytest.mark.parametrize("pin", _GFN1_PS, ids=lambda p: p["case"])
@pytest.mark.parametrize("operation", ["energy", "forces", "reordered", "rotated"])
def test_gfn1_phosphorus_sulfur(pin, operation):
    frame, charges, forces = _gfn_ps_geometry(pin, operation)
    method = atv.semiempirical.GFN1(0, 1, 300, device="cpu")
    method.set_convergence(2e-9)  # maximum shell error vs 2e-9 e RMS in the reference
    method.set_max_iter(500)
    if operation == "energy":
        result = method.calc_energy(frame)
        assert result.converged
        assert result.energy_ha * 27.211386245988 == pytest.approx(pin["energy_eV"], abs=1e-5, rel=0)
    else:
        actual = method.calc_forces(frame)
        np.testing.assert_allclose(actual, forces, atol=1e-4, rtol=0)
        np.testing.assert_array_equal(actual, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))
    assert method.last_scc_residual() < 2e-9
    assert method.last_energy() == pytest.approx(pin["energy_eV"], abs=1e-5, rel=0)
    assert frame.meta["energy"] == method.last_energy()
    np.testing.assert_allclose(method.last_charges(), charges, atol=1e-6, rtol=0)
    np.testing.assert_allclose(frame["atoms"]["charge"], charges, atol=1e-6, rtol=0)
    np.testing.assert_allclose(method.last_occupations(), pin["occupations"], atol=1e-6, rtol=0)
    assert method.last_electron_count() == pytest.approx(sum(pin["occupations"]), abs=1e-9, rel=0)


@pytest.mark.parametrize("numbers", [[9], [17], [15, 16, 9], [16, 15, 17]])
def test_gfn1_unsupported_species(numbers):
    frame = _gfn_frame(numbers, np.arange(3 * len(numbers), dtype=float).reshape(-1, 3))
    with pytest.raises(RuntimeError, match=f"unsupported element Z={numbers[-1]}"):
        atv.semiempirical.GFN1().calc_energy(frame)


_GFN1_OPEN_SHELL = [
    json.loads(line) for line in (Path(__file__).parent / "data/gfn1_open_shell.jsonl").read_text().splitlines()
]


@pytest.mark.parametrize("pin", _GFN1_OPEN_SHELL, ids=lambda p: f"{p['case']}-{p['temperature_K']:g}K")
def test_gfn1_open_shell(pin):
    """Energy, forces, occupations and charges of xtb 6.8.0."""
    hartree, bohr = 27.211386245988, 1 / 1.8897261245650618  # eV, Å
    xyz = np.array(pin["xyz_A"]).reshape(-1, 3)
    frame = _gfn_frame(pin["Z"], xyz)
    kelvin, unpaired = pin["temperature_K"], pin["uhf"]
    method = atv.semiempirical.GFN1(pin["charge"], unpaired + 1, kelvin)
    method.set_convergence(1e-11)
    method.set_max_iter(500)
    forces = method.calc_forces(frame)

    assert method.last_energy() / hartree == pytest.approx(pin["free_energy_Eh"], abs=1e-7)
    np.testing.assert_allclose(
        forces * bohr / hartree,
        -np.array(pin["gradient_Eh_bohr"]).reshape(-1, 3),
        rtol=0,
        atol=1e-6,
    )
    occupations = method.last_occupations()
    # The C API converts the fitted eV levels to Hartree with the 2010 constant.
    np.testing.assert_allclose(
        method.last_orbital_energies(), np.array(pin["eigenvalues_Eh"]) * 27.21138505, rtol=0, atol=1e-4
    )
    np.testing.assert_allclose(occupations, pin["occupations"], rtol=0, atol=1e-5)
    np.testing.assert_allclose(method.last_charges(), pin["charges"], rtol=0, atol=1e-6)
    assert method.last_electron_count() == pytest.approx(sum(pin["occupations"]), abs=1e-9)
    if kelvin == 0:
        pairs = np.count_nonzero(occupations == 2)
        assert occupations.tolist() == [2] * pairs + [1] * unpaired + [0] * (len(occupations) - pairs - unpaired)
        assert method.last_entropy() == 0
    # The reference code's own Boltzmann constant [Hartree/K].
    ts = 3.166808578545117e-6 * hartree * kelvin * method.last_entropy()
    assert method.last_internal_energy() == pytest.approx(method.last_energy() + ts, abs=1e-10)


# xtb 6.8.0 (103e542), xtbout.json "orbital energies / eV" and "HOMO-LUMO gap / eV".
# The water below and the CH3 geometry in gfn1_open_shell.jsonl, --gfn 1 --chrg 0
# --uhf 0 (water) or 1 (CH3) --etemp T --acc 0.0001 --iterations 500 --norestart --grad --json.
_GFN1_LEVELS = {
    ("water", 300): (
        9.31237305,
        [-20.63884255, -16.62329414, -14.93780715, -13.61667517, -4.30430212, -1.37007988, 9.02531367, 12.55538382],
    ),
    ("water", 10000): (
        9.34284106,
        [-20.66414538, -16.64578161, -14.96753018, -13.64998271, -4.30714164, -1.37142142, 9.01363601, 12.54560730],
    ),
    ("ch3", 300): (
        6.40532902,
        [
            -16.68063618,
            -14.28404835,
            -14.18936553,
            -9.89949586,
            -3.49416684,
            -1.73934819,
            -1.71301114,
            7.98519365,
            8.93968963,
            11.36640936,
        ],
    ),
    ("ch3", 10000): (
        6.37350123,
        [
            -16.65115334,
            -14.25527290,
            -14.16417751,
            -9.85510514,
            -3.48160391,
            -1.73374561,
            -1.70032184,
            8.00640848,
            8.96407051,
            11.39540232,
        ],
    ),
}


@pytest.mark.parametrize("case, kelvin", _GFN1_LEVELS)
def test_gfn1_orbital_spectrum(case, kelvin):
    gap, expected = _GFN1_LEVELS[case, kelvin]
    if case == "water":
        frame = _make_water_frame(np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]), 30)
    else:
        pin = next(p for p in _GFN1_OPEN_SHELL if p["case"] == case and p["temperature_K"] == kelvin)
        frame = _gfn_frame(pin["Z"], np.array(pin["xyz_A"]).reshape(-1, 3))
    method = atv.semiempirical.GFN1(multiplicity=2 if case == "ch3" else 1, electronic_temperature=kelvin)
    method.set_max_iter(500)
    method.set_convergence(2e-9)
    assert method.calc_energy(frame).converged
    levels = method.last_orbital_energies()
    assert levels.shape == method.last_occupations().shape == (len(expected),)
    assert np.all(np.diff(levels) >= 0)
    assert method.last_homo_lumo_gap() == levels[4] - levels[3]
    assert method.last_homo_lumo_gap() == pytest.approx(gap, abs=1e-4, rel=0)
    np.testing.assert_allclose(levels, expected, rtol=0, atol=1e-4)
    levels[0] = 42
    assert method.last_orbital_energies()[0] == pytest.approx(expected[0], abs=1e-4, rel=0)
    frame.meta["units_style"] = "real"
    method.calc_forces(frame)
    np.testing.assert_allclose(method.last_orbital_energies(), expected, rtol=0, atol=1e-4)
    assert method.last_homo_lumo_gap() == pytest.approx(gap, abs=1e-4, rel=0)
    assert levels[0] == 42
    if case == "water" and kelvin == 10000:
        # Thermal filling must not move the integer frontier.
        assert method.last_occupations().shape == (8,)
        assert 0 < method.last_occupations()[4] < 1


@pytest.mark.parametrize("charge", [2, -6])
def test_gfn1_gap_requires_both_frontier_levels(charge):
    # H2 has four spatial levels and 2 - charge electrons. Either all
    # levels are empty (no HOMO) or all are doubly occupied (no LUMO).
    method = atv.semiempirical.GFN1(charge=charge)
    assert method.calc_energy(_make_h2_frame(0.74)).converged
    assert method.last_orbital_energies().size == 4
    assert np.isnan(method.last_homo_lumo_gap())


@pytest.mark.parametrize(
    "setter, control, value",
    [("set_convergence", "tol", 1e-10), ("set_mixing", "mix_beta", 0.3), ("set_max_iter", "max_iter", 500)],
)
def test_gfn1_orbital_controls(setter, control, value):
    method = atv.semiempirical.GFN1(electronic_temperature=10000)
    method.calc_energy(_make_ch4_frame())
    levels = method.last_orbital_energies()
    # Tetrahedral symmetry gives a triply degenerate occupied t2 manifold.
    assert levels.size == 12
    np.testing.assert_allclose(levels[1:4], levels[1], atol=1e-10, rtol=0)
    change = getattr(method, setter)
    with pytest.raises(ValueError, match="GFN1"):
        change(0)
    np.testing.assert_array_equal(method.last_orbital_energies(), levels)
    change(getattr(method, control))
    np.testing.assert_array_equal(method.last_orbital_energies(), levels)
    change(value)
    _assert_gfn1_empty(method)


def _assert_gfn1_empty(method):
    assert method.last_orbital_energies().size == method.last_occupations().size == method.last_charges().size == 0
    assert np.isnan(method.last_homo_lumo_gap())
    assert np.isnan(method.last_energy()) and np.isnan(method.last_internal_energy())
    assert method.last_electron_count() == method.last_entropy() == 0
    assert method.last_scc_iterations() == method.last_scc_residual() == 0


def test_gfn1_orbital_retry():
    method = atv.semiempirical.GFN1(electronic_temperature=10000)
    _assert_gfn1_empty(method)
    frame = _make_ch4_frame()
    method.calc_forces(frame)
    saved = method.last_orbital_energies()
    energy = frame.meta["energy"]
    columns = {name: frame["atoms"][name].copy() for name in ("charge", "fx", "fy", "fz")}
    frame["atoms"]["atomic_number"] = np.array([9, 1, 1, 1, 1], dtype=np.uint32)
    with pytest.raises((ValueError, RuntimeError), match="Z=9"):
        method.calc_forces(frame)
    _assert_gfn1_empty(method)
    assert frame.meta["energy"] == energy
    for key, values in columns.items():
        np.testing.assert_array_equal(frame["atoms"][key], values)
    method.calc_energy(_make_h2_frame(0.74))
    levels = method.last_orbital_energies()
    assert levels.size == 4 and saved.size == 12
    method.calc_energy(_make_h2_frame(1.1))
    assert not np.allclose(levels, method.last_orbital_energies())


def test_gfn1_thermal_water():
    """Compare both public paths on the 10000 K xtb 6.8.0 water pin."""
    from atomiverse._binding import _cpp

    xyz = np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    frame = _make_water_frame(xyz, 30)
    cpu = atv.semiempirical.GFN1(electronic_temperature=10000)
    cpu.set_convergence(1e-11)
    cpu.calc_forces(frame)
    # xtb 6.8.0
    assert frame.meta["energy"] == pytest.approx(-5.769281985371722 * 27.211386245988, abs=1e-4)
    assert cpu.last_electron_count() == pytest.approx(8, abs=1e-10)
    assert cpu.last_entropy() > 0
    assert cpu.last_internal_energy() > cpu.last_energy()
    assert cpu.last_occupations()[4] == pytest.approx(0.009681395678579039, abs=1e-5)
    assert cpu.last_charges()[0] == pytest.approx(-0.6628498584879172, abs=1e-5)

    if not hasattr(_cpp, "_CudaGFN1"):
        with pytest.raises(ValueError, match="CUDA"):
            atv.semiempirical.GFN1(device="cuda")
        return
    gpu = atv.semiempirical.GFN1(electronic_temperature=10000, device="cuda")
    gpu.set_convergence(cpu.tol)
    frame = _make_water_frame(xyz, 30)
    forces = cpu.calc_forces(frame)
    other = _make_water_frame(xyz, 30)
    np.testing.assert_allclose(gpu.calc_forces(other), forces, rtol=1e-9, atol=0)
    assert other.meta["energy"] == pytest.approx(frame.meta["energy"], rel=1e-9)
    np.testing.assert_allclose(gpu.last_occupations(), cpu.last_occupations(), atol=1e-10, rtol=0)
    np.testing.assert_allclose(gpu.last_charges(), cpu.last_charges(), atol=1e-10, rtol=0)
    gpu.calc_energy(other)
    assert gpu.last_energy() == pytest.approx(cpu.last_energy(), rel=1e-9)


def test_gfn1_borrowed_evaluate_retry():
    """A rejected SCC trial preserves the Frame. CPU diagnostics clear on failure."""
    from atomiverse._binding import _cpp

    xyz = np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    for device in ["cpu", "cuda"] if hasattr(_cpp, "_CudaGFN1") else ["cpu"]:
        frame = _make_water_frame(xyz, 30)
        frame.meta["units_style"] = "metal"
        method = atv.semiempirical.GFN1(electronic_temperature=10000, device=device)
        driver = atv.Evaluate(device=device, units="metal").set_evaluator(method)
        method.set_convergence(1e-11)
        driver.run(frame)
        assert method.last_energy() == pytest.approx(frame.meta["energy"])
        assert method.last_scc_residual() <= method.tol
        assert method.last_electron_count() == pytest.approx(8)
        charges = method.last_charges()
        assert charges[0] == pytest.approx(-0.6628498584879172, abs=1e-5)
        assert np.any(frame["atoms"]["fx"])
        if device == "cuda":
            method.set_max_iter(1)
            frame.meta["energy"] = 42.0
            frame["atoms"]["fx"] = np.full(3, 17.0)
            with pytest.raises(RuntimeError, match="SCC did not converge"):
                driver.run(frame)
            assert frame.meta["energy"] == 42.0
            np.testing.assert_array_equal(frame["atoms"]["fx"], np.full(3, 17.0))
            np.testing.assert_array_equal(method.last_charges(), charges)
            method.set_max_iter(250)
        else:
            assert method.last_homo_lumo_gap() == pytest.approx(_GFN1_LEVELS["water", 10000][0], abs=1e-4, rel=0)
            method.set_max_iter(1)
            with pytest.raises(RuntimeError, match=r"SCC did not converge.*tol 1\.0+e-11"):
                method.calc_energy(frame)
            _assert_gfn1_empty(method)
            method.set_max_iter(250)
        del method
        driver.run(frame)
        assert frame.meta["energy"] == pytest.approx(-5.769281985371722 * 27.211386245988, abs=1e-4)
        np.testing.assert_array_equal(frame["atoms"]["x"], xyz[:, 0])
