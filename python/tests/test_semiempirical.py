"""AM1 semiempirical Python surface tests (specs: python-api-namespaces-am1,
py-am1-forces).

Exposes ``cpu::semiempirical::AM1`` (AM1: Dewar,
Zoebisch, Healy, Stewart, J. Am. Chem. Soc. 1985, 107, 3902-3909, DOI
10.1021/ja00299a024) through ``atv.single_point`` (energy [eV] + Mulliken
charges [e]) and, per spec py-am1-forces, through ``AM1.forces``
(nuclear forces [eV/Å] returned as an (N, 3) array and written back to
fx/fy/fz, same convention as the SCF binding's ``forces``).

No new reference values are introduced here; every golden below is
hard-coded and cited:

===================================  =========================================
Pinned quantity                      Source (hard-coded golden)
===================================  =========================================
CH4 Mulliken q(C) = -0.262125 e,     MOPAC AM1 reference 23.2.5,
q(H) = +0.065531 e at h = 0.629118   ``AM1 1SCF XYZ``, transcribed. NOTE: the
Å per axis component (C-H ~ 1.0897   C++ unit test that used to carry this pin
Å)                                   (``tests/cpu/semiempirical/
                                     test_am1_scaffold.cpp``) has been deleted
                                     and no in-tree file re-derives it; the
                                     surviving C++ AM1 anchors are the two
                                     regressions below, which pin water, not
                                     CH4. The geometry alone also lives in
                                     ``regressions/launcher/lj_parity/
                                     atv_am1.py:17``.
Water AM1 optimum r(O-H) = 0.961267  ``regressions/semiempirical/
Å, angle(HOH) = 103.53103 deg, and   am1-water-mopac-energy/
its stationarity gate max|F| <=      reg_am1-water-mopac-energy.cpp:40-41,58``
5e-3 eV/Å                            (OpenMOPAC / MOPAC 7.00 ``AM1 PRECISE EF``
                                     transcript)
Off-equilibrium water fixture        ``regressions/semiempirical/
O(0,0,0) H(1.05,0,0) H(-0.26,1,0),   am1_water_force/
net-force gate |sum F_d| <= 1e-5     reg_am1_water_force.cpp:36-46,94,101``
eV/Å, non-triviality gate
sum|F|^2 >= 1e-10
===================================  =========================================

The water coordinates are DERIVED here from the pinned internal
coordinates with the same trigonometry as the C++ case (C2v frame: O at the
origin, H1 on +x, H2 in the xy plane at the full HOH angle), never
transcribed from a rounded Cartesian table.

Tolerances: the molpy.Frame ``charge`` column is checked to 2.5e-3 e
(covers single-precision storage on an ``ATV_REAL_STORAGE=float`` wheel);
``last_result().mulliken_charges`` is always double and is checked to
5.0e-5 e, mirroring the C++ unit test's own tolerance. Force columns
carry the same storage caveat and use 1e-4 eV/Å (the numerical-force
tolerance test_scf.py already uses for fx/fy/fz write-back); values that
never touch a storage column (``last_result()`` fields, ``frame.meta``)
are double on both sides and are compared at 1e-10.

Units: typed frame metadata energy [eV]; ``electronic_energy_hartree`` [Hartree];
``heat_of_formation_kcal_mol`` [kcal/mol]; charges [e]; forces [eV/Å].
"""

from __future__ import annotations

import math
import re

import numpy as np
import pytest
import molpy

from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as av

# ── Pinned CH4 oracle (MOPAC AM1 reference 23.2.5, `AM1 1SCF XYZ`; see the
# module docstring — the C++ unit test that carried it no longer exists) ──

_H = 0.629118  # [A] per-axis H displacement -> C-H = 1.0897 A
_ORACLE_C = -0.262125  # [e]
_ORACLE_H = 0.065531  # [e]
_TOL_FRAME_CHARGE = 2.5e-3  # [e] float-storage wheel tolerance
_TOL_RESULT_CHARGE = 5.0e-5  # [e] mirrors the C++ EXPECT_NEAR tolerance


def _make_ch4_frame() -> "molpy.Frame":
    """Tetrahedral CH4 molpy.Frame (type = atomic number Z; C at origin,
    H along the body diagonals) — the geometry the MOPAC pin was taken at,
    also spelled out in regressions/launcher/lj_parity/atv_am1.py:17."""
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
def ch4_frame() -> "molpy.Frame":
    return _make_ch4_frame()


# ── py-am1-forces: water fixtures + gates borrowed from the C++ cases ──

#: MOPAC 7.00 `AM1 PRECISE EF` optimized internal coordinates of water,
#: reg_am1-water-mopac-energy.cpp:40-41.
_R_OH_MOPAC = 0.961267  # [Å]
_HOH_MOPAC_DEG = 103.53103  # [degrees]
#: The same case's cubic cell (isolation only; AM1 here is non-periodic).
_BOX_MOPAC = 30.0  # [Å]
#: reg_am1_water_force.cpp:47 uses a 20 Å cell for its distorted fixture.
_BOX_FORCE = 20.0  # [Å]

#: kStationaryTolEvA — reg_am1-water-mopac-energy.cpp:58. MOPAC stopped at
#: RMS gradient 0.00141 kcal/mol/Å, so the published optimum must also be a
#: stationary point of ATV's own AM1 surface.
_TOL_STATIONARY_EV_A = 5.0e-3  # [eV/Å]
#: Net-force (translation-invariance) gate — reg_am1_water_force.cpp:101.
_TOL_NET_FORCE_EV_A = 1.0e-5  # [eV/Å]
#: Non-triviality gate: sum of squared force components on the distorted
#: fixture — reg_am1_water_force.cpp:94.
_MIN_FORCE_SQ_EV_A = 1.0e-10  # [(eV/Å)²]
#: fx/fy/fz are StorageReal columns; test_scf.py grades the same write-back
#: at this window, which covers an ATV_REAL_STORAGE=float wheel.
_TOL_FRAME_FORCE_EV_A = 1.0e-4  # [eV/Å]
#: frame.meta['energy'] and AM1Result fields are double on both sides of the
#: molpy boundary — no narrowing, so the exact-energy tier applies.
_TOL_ENERGY_EV = 1.0e-10  # [eV]
#: O-H stretch used for the displacement-response case (well above the SCF
#: energy tolerance, well below anharmonicity).
_STRETCH_A = 0.01  # [Å]


def _c2v_water_coords(oh_angstrom: float, hoh_degrees: float) -> "np.ndarray":
    """Water Cartesians in MOPAC's C2v frame [Å].

    Same trigonometry as reg_am1-water-mopac-energy.cpp:66-85: O at the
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


def _make_water_frame(coords: "np.ndarray", box_angstrom: float) -> "molpy.Frame":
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
def am1_ch4() -> tuple["molpy.Frame", "av.AM1"]:
    """One converged AM1 CH4 single point, shared read-only by the
    oracle assertions below."""
    frame = _make_ch4_frame()
    method = av.AM1()
    av.single_point(frame, method)
    return frame, method


# ── AM1 construction (parameters assigned in the constructor) ───────


class TestAM1:
    def test_default_construction(self) -> None:
        """AM1() carries the documented defaults."""
        m = av.AM1()
        assert m.charge == 0
        assert m.multiplicity == 1
        assert m.max_iter == 200
        assert m.density_tol == pytest.approx(1e-8)
        assert m.energy_tol == pytest.approx(1e-10)

    def test_doublet_requires_odd_electron_count(self) -> None:
        frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), 20.0)
        with pytest.raises(RuntimeError, match="multiplicity"):
            av.AM1(multiplicity=2).run(frame)
        ion = av.AM1(charge=1, multiplicity=2)
        ion.run(frame)
        assert ion.has_density()
        assert sum(ion.last_result().mulliken_charges) == pytest.approx(1.0)

    def test_kwargs_roundtrip(self) -> None:
        """Constructor kwargs land on the matching members."""
        m = av.AM1(
            charge=-1,
            multiplicity=2,
            max_iter=50,
            density_tol=1e-6,
            energy_tol=1e-8,
        )
        assert m.charge == -1
        assert m.multiplicity == 2
        assert m.max_iter == 50
        assert m.density_tol == pytest.approx(1e-6)
        assert m.energy_tol == pytest.approx(1e-8)

    @pytest.mark.parametrize("factory", [av.AM1, av.RM1, av.MNDO, av.PM3])
    def test_identity_and_live_controls(self, factory) -> None:
        """Identity is fixed; numerical controls belong to the mounted method."""
        from atomiverse._binding import _cpp

        m = factory()
        assert isinstance(m, getattr(_cpp, factory.__name__))
        assert m.device == "cpu"
        for name in ("charge", "multiplicity"):
            with pytest.raises(AttributeError):
                setattr(m, name, 2)
        m.max_iter = 300
        m.density_tol = 1e-9
        m.energy_tol = 1e-11
        assert (m.max_iter, m.density_tol, m.energy_tol) == (300, 1e-9, 1e-11)
        assert callable(m.run) and callable(m.forces)
        assert not m.has_density()
        assert not m.last_result().converged
        assert av.AM1Result is av.RM1Result is av.MNDOResult is av.PM3Result

    @pytest.mark.parametrize("factory", [av.AM1, av.RM1, av.MNDO, av.PM3])
    def test_borrowed_evaluate_keeps_method_alive(self, factory) -> None:
        """Mounting adds an owning Python reference without cloning controls."""
        import sys

        method = factory()
        before = sys.getrefcount(method)
        evaluation = av.Evaluate().set_evaluator(method)
        assert sys.getrefcount(method) > before
        method.max_iter = 7
        assert method.max_iter == 7
        del evaluation
        assert sys.getrefcount(method) == before

    @pytest.mark.parametrize("factory", [av.AM1, av.RM1, av.MNDO, av.PM3])
    @pytest.mark.parametrize("driver_name", ["MD", "Minimize"])
    def test_loop_mount_keeps_native_method(self, factory, driver_name) -> None:
        import sys
        from atomiverse._binding import _cpp

        if not hasattr(_cpp, driver_name):
            pytest.skip(f"{driver_name} binding not built")
        method = factory()
        count = sys.getrefcount(method)
        driver = getattr(av, driver_name)().set_evaluator(method)
        assert sys.getrefcount(method) > count
        method.max_iter = 11
        assert not method.has_density()
        del driver
        assert sys.getrefcount(method) == count

    @pytest.mark.parametrize("factory", [av.AM1, av.RM1, av.MNDO, av.PM3])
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
                av.Evaluate().set_evaluator(method)

    @pytest.mark.parametrize("factory", [av.MNDO, av.PM3])
    @pytest.mark.parametrize("identity", [{"charge": 1}, {"multiplicity": 3}])
    def test_cpu_new_method_identity_rejected_before_scf(
        self, factory, identity
    ) -> None:
        """CPU stores identity in the ctor, then rejects unsupported preparation."""
        method = factory(**identity)
        for key, value in identity.items():
            assert getattr(method, key) == value
        frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), 20.0)
        frame.meta["energy"] = 123.0
        with pytest.raises(ValueError, match="neutral closed-shell"):
            method.run(frame)
        assert not method.has_density()
        assert not method.last_result().converged
        assert frame.meta["energy"] == 123.0

    @pytest.mark.parametrize("factory", [av.MNDO, av.PM3])
    @pytest.mark.parametrize("identity", [{"charge": 1}, {"multiplicity": 3}])
    def test_cuda_new_method_identity_rejected_at_construction(
        self, factory, identity
    ) -> None:
        from atomiverse._binding import _cpp

        if not hasattr(_cpp, "_Cuda" + factory.__name__):
            pytest.skip("CUDA binding not built")
        with pytest.raises(ValueError, match="neutral closed-shell"):
            factory(device="cuda", **identity)


# ── CH4 single point: energy channel + charge write-back ────────────


class TestAM1SinglePointCH4:
    def test_energy_written_back_finite_negative(self, am1_ch4) -> None:
        """Typed frame metadata energy [eV] is finite and negative."""
        frame, _ = am1_ch4
        assert "scalars" not in frame.keys()
        assert "stress" not in frame.keys()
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
            assert charges[i] == pytest.approx(_ORACLE_H, abs=_TOL_FRAME_CHARGE), (
                f"atom {i}"
            )

    def test_last_result_mulliken_charges_match_oracle(self, am1_ch4) -> None:
        """last_result().mulliken_charges (always double) match the pinned
        oracle at the C++ unit test's own tolerance."""
        _, method = am1_ch4
        charges = method.last_result().mulliken_charges
        assert len(charges) == 5
        assert charges[0] == pytest.approx(_ORACLE_C, abs=_TOL_RESULT_CHARGE)
        for i in range(1, 5):
            assert charges[i] == pytest.approx(_ORACLE_H, abs=_TOL_RESULT_CHARGE), (
                f"atom {i}"
            )

    def test_last_result_converged(self, am1_ch4) -> None:
        _, method = am1_ch4
        assert method.last_result().converged is True

    def test_last_result_iterations_positive(self, am1_ch4) -> None:
        _, method = am1_ch4
        assert method.last_result().iterations > 0

    def test_last_result_electronic_energy_finite(self, am1_ch4) -> None:
        """electronic_energy_hartree [Hartree] is readable and finite."""
        _, method = am1_ch4
        assert np.isfinite(method.last_result().electronic_energy_hartree)

    def test_last_result_heat_of_formation_finite(self, am1_ch4) -> None:
        """heat_of_formation_kcal_mol [kcal/mol] is readable and finite."""
        _, method = am1_ch4
        assert np.isfinite(method.last_result().heat_of_formation_kcal_mol)


# ── py-am1-forces: forces(frame) — array out AND fx/fy/fz written back ──


class TestAM1Forces:
    """``AM1.forces(frame)``: nuclear forces [eV/Å].

    Each solve is shared by a class-scoped fixture (an AM1 SCF plus the
    fixed-density displacement sweep is the expensive part). The fixtures
    are ``@staticmethod`` because a class-scoped fixture written as an
    instance method binds an instance pytest throws away before the tests
    run; nothing here needs ``self``.
    """

    @pytest.fixture(scope="class")
    @staticmethod
    def ch4_forces() -> tuple["molpy.Frame", "np.ndarray", "av.AM1"]:
        """One AM1 force evaluation on the pinned CH4 geometry."""
        frame = _make_ch4_frame()
        method = av.AM1()
        forces = np.asarray(method.forces(frame), dtype=np.float64)
        return frame, forces, method

    @pytest.fixture(scope="class")
    @staticmethod
    def water_optimum() -> tuple["molpy.Frame", "np.ndarray"]:
        """AM1 forces at MOPAC's published AM1 optimum for water."""
        frame = _make_water_frame(
            _c2v_water_coords(_R_OH_MOPAC, _HOH_MOPAC_DEG), _BOX_MOPAC
        )
        forces = np.asarray(av.AM1().forces(frame), dtype=np.float64)
        return frame, forces

    @pytest.fixture(scope="class")
    @staticmethod
    def water_stretched() -> tuple["molpy.Frame", "np.ndarray"]:
        """The same optimum with H1 pushed +0.01 Å along its own O-H axis.

        H1 sits on +x with O at the origin, so the O->H1 unit vector IS +x
        and the stretch is a pure bond elongation — no rotation, no angle
        change, which is what makes the sign of F_x(H1) readable.
        """
        coords = _c2v_water_coords(_R_OH_MOPAC, _HOH_MOPAC_DEG)
        coords[1, 0] += _STRETCH_A
        frame = _make_water_frame(coords, _BOX_MOPAC)
        forces = np.asarray(av.AM1().forces(frame), dtype=np.float64)
        return frame, forces

    @pytest.fixture(scope="class")
    @staticmethod
    def water_distorted() -> tuple["molpy.Frame", "np.ndarray"]:
        """The distorted fixture of reg_am1_water_force.cpp:36-46."""
        coords = np.array(
            [[0.0, 0.0, 0.0], [1.05, 0.0, 0.0], [-0.26, 1.0, 0.0]],
            dtype=np.float64,
        )
        frame = _make_water_frame(coords, _BOX_FORCE)
        forces = np.asarray(av.AM1().forces(frame), dtype=np.float64)
        return frame, forces

    # ── shape / finiteness / write-back ──

    def test_returns_n_by_three_array(
        self, ch4_forces: tuple["molpy.Frame", "np.ndarray", "av.AM1"]
    ) -> None:
        _, forces, _ = ch4_forces
        assert forces.shape == (5, 3)

    def test_forces_finite(
        self, ch4_forces: tuple["molpy.Frame", "np.ndarray", "av.AM1"]
    ) -> None:
        _, forces, _ = ch4_forces
        assert np.all(np.isfinite(forces))

    def test_force_columns_written_back(
        self, ch4_forces: tuple["molpy.Frame", "np.ndarray", "av.AM1"]
    ) -> None:
        """forces() publishes fx/fy/fz on the SAME molpy.Frame, matching the
        returned array (the write-back contract MD and SCF already keep).

        CH4 is pinned at C-H = 1.0897 Å, which is not AM1's own methane
        minimum, so the H forces are non-zero along the body diagonals and
        every Cartesian component of them is non-zero.
        """
        frame, forces, _ = ch4_forces
        fx = np.asarray(frame["atoms"]["fx"], dtype=np.float64)
        fy = np.asarray(frame["atoms"]["fy"], dtype=np.float64)
        fz = np.asarray(frame["atoms"]["fz"], dtype=np.float64)
        assert fx.shape == (5,)
        assert np.any(fx != 0.0), "fx is all zeros — forces were not written back"
        assert fx == pytest.approx(forces[:, 0], abs=_TOL_FRAME_FORCE_EV_A)
        assert fy == pytest.approx(forces[:, 1], abs=_TOL_FRAME_FORCE_EV_A)
        assert fz == pytest.approx(forces[:, 2], abs=_TOL_FRAME_FORCE_EV_A)

    def test_energy_written_back_finite_negative(
        self, ch4_forces: tuple["molpy.Frame", "np.ndarray", "av.AM1"]
    ) -> None:
        """forces() also lands the total energy [eV]: bound, so negative
        (the same gate as reg_am1_water_force.cpp:77-81)."""
        frame, _, _ = ch4_forces
        energy = frame.meta["energy"]
        assert isinstance(energy, float)
        assert np.isfinite(energy)
        assert energy < 0.0

    def test_forces_translation_invariance(
        self, ch4_forces: tuple["molpy.Frame", "np.ndarray", "av.AM1"]
    ) -> None:
        """Σ_A F_A = 0 per component, at the C++ case's own net-force gate
        (reg_am1_water_force.cpp:101, 1e-5 eV/Å): a rigid translation of an
        isolated molecule cannot change its energy."""
        _, forces, _ = ch4_forces
        assert forces.sum(axis=0) == pytest.approx(np.zeros(3), abs=_TOL_NET_FORCE_EV_A)

    # ── AM1Result force / energy fields ──

    def test_result_forces_field(
        self, ch4_forces: tuple["molpy.Frame", "np.ndarray", "av.AM1"]
    ) -> None:
        """last_result().forces_ev_a is the flat (fx0, fy0, fz0, fx1, …)
        layout of NDDOResult, holding exactly the doubles that were
        returned — same buffer, no conversion, so exact equality."""
        _, forces, method = ch4_forces
        flat = method.last_result().forces_ev_a
        assert len(flat) == 15
        assert np.asarray(flat, dtype=np.float64).tolist() == forces.ravel().tolist()

    def test_result_total_energy_ev_matches_frame_meta(
        self, ch4_forces: tuple["molpy.Frame", "np.ndarray", "av.AM1"]
    ) -> None:
        """AM1Result.total_energy_ev is the number AM1 writes to
        frame.meta['energy'] (src/cpu/semiempirical/am1_solver.cpp:88-92);
        both are double, so the exact-energy tier applies."""
        frame, _, method = ch4_forces
        total = method.last_result().total_energy_ev
        assert np.isfinite(total)
        assert total == pytest.approx(frame.meta["energy"], abs=_TOL_ENERGY_EV)

    # ── Physics: stationarity, non-triviality, displacement response ──

    def test_forces_stationary_at_mopac_optimum(
        self, water_optimum: tuple["molpy.Frame", "np.ndarray"]
    ) -> None:
        """MOPAC's AM1 optimum is stationary on ATV's AM1 surface too.

        Borrowed gate: kStationaryTolEvA = 5e-3 eV/Å
        (reg_am1-water-mopac-energy.cpp:58,167-181). If ATV's AM1 is the
        same functional as MOPAC's, the geometry MOPAC converged to must
        have a vanishing gradient here as well.
        """
        _, forces = water_optimum
        max_force = float(np.max(np.abs(forces)))
        assert max_force <= _TOL_STATIONARY_EV_A, (
            f"max|F| = {max_force!r} eV/Å at MOPAC's AM1 optimum exceeds the "
            f"C++ case's stationarity gate {_TOL_STATIONARY_EV_A!r}"
        )

    def test_forces_do_not_vanish_off_optimum(
        self, water_distorted: tuple["molpy.Frame", "np.ndarray"]
    ) -> None:
        """The distorted fixture keeps the stationarity gate honest.

        Same non-triviality gate as reg_am1_water_force.cpp:94: sum of
        squared components >= 1e-10 (eV/Å)². This deliberately does NOT
        borrow kOffOptimumFloorEvA = 0.5 eV/Å — that floor is pinned for
        the MOPAC *input* geometry (1.0 Å, 105°), not for this fixture.
        """
        _, forces = water_distorted
        force_sq = float(np.sum(forces**2))
        assert force_sq >= _MIN_FORCE_SQ_EV_A, (
            f"forces vanished on distorted water (sum|F|² = {force_sq!r})"
        )

    def test_distorted_forces_translation_invariance(
        self, water_distorted: tuple["molpy.Frame", "np.ndarray"]
    ) -> None:
        """Σ_A F_A = 0 on the distorted fixture — this is exactly the check
        reg_am1_water_force.cpp:100-106 runs, at its own 1e-5 eV/Å gate."""
        _, forces = water_distorted
        assert forces.sum(axis=0) == pytest.approx(np.zeros(3), abs=_TOL_NET_FORCE_EV_A)

    def test_stretched_bond_raises_energy(
        self,
        water_optimum: tuple["molpy.Frame", "np.ndarray"],
        water_stretched: tuple["molpy.Frame", "np.ndarray"],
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

    def test_stretched_bond_force_points_back_at_oxygen(
        self, water_stretched: tuple["molpy.Frame", "np.ndarray"]
    ) -> None:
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
            f"F_x(H1) = {projection!r} eV/Å does not restore the stretched "
            f"O-H bond (expected clearly negative)"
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
            av.single_point(frame, av.AM1())


# ── Fail-loud boundary: overlapping nuclei and an exhausted SCF ──────

#: A carbon 0.64 Å from methane's carbon — the C13–C101 fault (0.643 Å) of
#: the 205-atom assembly that made AM1 iterate to "did not converge". The
#: NDDO limit is 0.6 × (r_C + r_C) = 0.912 Å (Cordero covalent radii).
_STRAY_C_Z = 0.64  # [Å]


def _ch4_with_stray_carbon() -> "molpy.Frame":
    frame = _make_ch4_frame()
    atoms = frame["atoms"]
    grown = molpy.Block()
    for key, extra in (("x", 0.0), ("y", 0.0), ("z", _STRAY_C_Z), ("mass", 12.011)):
        grown.insert(key, np.append(np.asarray(atoms[key], dtype=np.float64), extra))
    grown.insert(
        "atomic_number", np.append(np.asarray(atoms["atomic_number"]), 6).astype(np.uint32)
    )
    frame["atoms"] = grown
    return frame


class TestImpossibleGeometry:
    @pytest.mark.parametrize("factory", [av.AM1, av.RM1, av.MNDO, av.PM3])
    def test_overlap_refused_before_scf_with_pair_named(self, factory) -> None:
        method = factory()
        with pytest.raises(ValueError) as excinfo:
            av.single_point(_ch4_with_stray_carbon(), method)
        message = str(excinfo.value)
        assert "before the SCF" in message
        assert "1 atom pair" in message
        assert "C0-C5 0.640 A (limit 0.912 A)" in message
        assert method.last_result().iterations == 0

    def test_am1bcc_refuses_the_same_geometry(self) -> None:
        mol = molpy.Atomistic()
        frame = _ch4_with_stray_carbon()
        atoms = frame["atoms"]
        added = [
            mol.add_atom(atomic_number=int(z), x=float(x), y=float(y), z=float(w))
            for z, x, y, w in zip(atoms["atomic_number"], atoms["x"], atoms["y"], atoms["z"])
        ]
        for i in (1, 2, 3, 4, 5):
            mol.add_bond(added[0], added[i], bond_type=1, bond_number=1)
        model = av.AM1BCCCharges(method=av.AM1(charge=0), correction="bcc")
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
        method = av.AM1()
        av.single_point(frame, method)
        assert method.last_result().converged


class TestScfExhaustion:
    def test_message_reports_iterations_residuals_and_thresholds(self) -> None:
        method = av.AM1(max_iter=2)
        with pytest.raises(RuntimeError) as excinfo:
            av.single_point(_make_ch4_frame(), method)
        message = str(excinfo.value)
        assert "AM1 SCF did not converge in 2 iteration(s)" in message
        assert "density_tol 1.000e-08" in message
        assert "energy_tol 1.000e-10 eV" in message
        match = re.search(r"max\|dP\| = (\S+) .*\|dE\| = (\S+) eV", message)
        assert match, message
        # Two iterations of a cold start are far from both thresholds.
        assert float(match.group(1)) > 1e-8
        assert math.isfinite(float(match.group(2)))
        assert not method.last_result().converged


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


def _sqm_monomer() -> tuple["molpy.Frame", "np.ndarray"]:
    table = np.array(_SQM_MONOMER)
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for axis, column in zip("xyz", table[:, 1:4].T):
        atoms.insert(axis, column.copy())
    atoms.insert("atomic_number", table[:, 0].astype(np.uint32))
    frame["atoms"] = atoms
    return frame, table[:, 4]


class TestSqmMonomerParity:
    def test_mulliken_charges_match_sqm(self) -> None:
        frame, sqm_charges = _sqm_monomer()
        assert sqm_charges.shape == (71,)
        method = av.AM1(charge=0)
        av.single_point(frame, method)
        charges = np.asarray(method.last_result().mulliken_charges)
        np.testing.assert_allclose(charges, sqm_charges, rtol=0, atol=_TOL_SQM_CHARGE)


# ── AM1-BCC / ABCG2 charges (the GAFF / GAFF2 charge model) ─────────

#: Acetate at the fixed geometry of
#: regressions/semiempirical/am1-bcc (tools/bcc_oracle/
#: inputs/acetate.mol2), and AmberTools 26.1 antechamber's charges there,
#: transcribed from that case. Tolerance 6e-4 e: sqm prints its AM1 charges
#: to 1e-3 and antechamber corrects that rounded table (REFERENCE.md).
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


def _make_acetate_frame(with_bonds: bool = True) -> "molpy.Frame":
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
        ("correction", "expected"),
        [("bcc", _ACETATE_BCC), ("abcg2", _ACETATE_ABCG2)],
    )
    def test_acetate_matches_antechamber(
        self, correction: str, expected: list[float]
    ) -> None:
        """Equivalent atoms share one charge and the total is the net charge."""
        molecule = molpy.Atomistic.from_frame(_make_acetate_frame())
        model = av.AM1BCCCharges(
            method=av.AM1(charge=-1, density_tol=1e-10, device="cpu"),
            correction=correction,
        )
        q = model.assign(molecule)
        raw = model.last_am1_result().mulliken_charges
        np.testing.assert_allclose(
            raw, [-0.272, 0.319, -0.596, -0.596, 0.048, 0.049, 0.049],
            atol=_TOL_BCC, rtol=0.0,
        )
        np.testing.assert_allclose(q, expected, atol=_TOL_BCC, rtol=0.0)
        assert q[2] == q[3] and q[4] == q[5] == q[6]
        assert q.sum() == pytest.approx(-1.0, abs=1e-6)

    def test_frame_without_bonds_raises(self) -> None:
        """BCC corrections are looked up per bond: a multi-atom frame with
        no bonds is refused before any SCF, never silently left as AM1."""
        with pytest.raises(ValueError, match="no bonds"):
            molecule = molpy.Atomistic.from_frame(_make_acetate_frame(with_bonds=False))
            av.AM1BCCCharges(method=av.AM1(charge=-1)).assign(molecule)


def test_gfn2_single_point_converges_on_water():
    xyz = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    method = av.GFN2()
    method.scc_tol = 1e-8
    frame = _make_water_frame(xyz, _BOX_FORCE)
    av.single_point(frame, method)
    energy = frame.meta["energy"]
    assert np.isfinite(energy) and abs(energy) > 1
    assert 0 < method.last_scc_iterations <= method.max_scc
    assert 0 <= method.last_scc_residual < method.scc_tol
    assert len(method.last_mulliken_dq) == 3


def test_gfn2_single_point_forces_on_stretched_water():
    xyz = np.array([[0.0, 0.0, 0.0], [1.10, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    method = av.GFN2()
    method.with_forces = True
    frame = _make_water_frame(xyz, _BOX_FORCE)
    av.single_point(frame, method)
    force = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
    np.testing.assert_allclose(force.sum(axis=0), 0.0, atol=1e-10, rtol=0)
    assert abs(force[0, 0]) + abs(force[1, 1]) > 1e-3

    h = 1e-4  # Å
    for atom, axis in ((0, 0), (1, 1)):
        step = np.zeros_like(xyz)
        step[atom, axis] = h
        minus = _make_water_frame(xyz - step, _BOX_FORCE)
        plus = _make_water_frame(xyz + step, _BOX_FORCE)
        av.single_point(minus, av.GFN2())
        av.single_point(plus, av.GFN2())
        fd = (minus.meta["energy"] - plus.meta["energy"]) / (2 * h)
        assert abs(force[atom, axis] - fd) <= 1e-4  # eV/Å


def test_gfn2_single_point_publishes_in_frame_order():
    xyz = np.array([[0.0, 0.0, 0.0], [1.10, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    method = av.GFN2(charge=0)
    assert not method.with_forces
    frame = _make_water_frame(xyz, _BOX_FORCE)
    av.single_point(frame, method)
    assert frame.meta["energy"] == pytest.approx(method.last_energy)
    assert 0 < method.last_scc_iterations <= method.max_scc
    assert 0 <= method.last_scc_residual < method.scc_tol
    charges = method.last_mulliken_dq
    np.testing.assert_allclose(frame["atoms"]["charge"], charges, atol=1e-7)
    for axis in "xyz":
        assert not np.any(frame["atoms"]["f" + axis])
    method.with_forces = True
    frame = _make_water_frame(xyz[[0, 2, 1]], _BOX_FORCE)
    av.single_point(frame, method)
    np.testing.assert_allclose(
        frame["atoms"]["charge"], np.array(charges)[[0, 2, 1]], atol=1e-7
    )
    assert frame["atoms"]["fx"][2] < -1
    with pytest.raises(AttributeError):
        method.last_energy = 0


@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
def test_gfn2_single_point_hydrogen_fluoride(order):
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
    method = av.GFN2()
    method.with_forces = True
    av.single_point(frame, method)
    assert frame.meta["energy"] == pytest.approx(method.last_energy)
    q = frame["atoms"]["charge"]
    np.testing.assert_allclose(q, method.last_mulliken_dq, atol=1e-12)
    assert abs(sum(q)) < 1e-12
    h, f = order
    assert q[h] > 0 > q[f]
    assert frame["atoms"]["fx"][h] > 0 > frame["atoms"]["fx"][f]


def test_gfn2_single_point_rejects_neon():
    frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), 20.0)
    frame["atoms"]["atomic_number"] = np.array([10, 1, 1], dtype=np.uint32)
    with pytest.raises(RuntimeError, match="unsupported element Z=10"):
        av.single_point(frame, av.GFN2())


def test_gfn2_single_point_rejects_invalid_occupations(ch4_frame):
    with pytest.raises(RuntimeError, match="odd"):
        av.single_point(ch4_frame, av.GFN2(charge=1))
    with pytest.raises(ValueError, match="orbital capacity"):
        av.single_point(ch4_frame, av.GFN2(charge=-10))


def test_gfn2_single_point_reports_exhausted_scc(ch4_frame):
    method = av.GFN2()
    method.max_scc = 1
    with pytest.raises(RuntimeError, match="SCC did not converge"):
        av.single_point(ch4_frame, method)


class TestGFN0:
    def test_constructor(self):
        from atomiverse.semiempirical import GFN0

        assert av.GFN0 is GFN0
        method = GFN0()
        assert method.charge == 0
        assert not method.with_forces
        with pytest.raises(AttributeError):
            method.charge = 1

    def test_single_point_ammonium(self):
        frame = _make_ch4_frame()
        frame.meta["units_style"] = "metal"
        frame["atoms"]["atomic_number"] = np.array([7, 1, 1, 1, 1], dtype=np.uint32)
        frame["atoms"]["mass"] = np.array([14.007] + [1.008] * 4)
        frame["atoms"]["charge"] = np.full(5, 42.0)
        method = av.GFN0(charge=1)
        av.single_point(frame, method)
        assert method.charge == 1
        assert np.isfinite(method.last_energy())
        assert frame.meta["energy"] == pytest.approx(method.last_energy())
        assert np.sum(frame["atoms"]["charge"]) == pytest.approx(1.0)

    def test_evaluate_reuses_method(self):
        frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), 20.0)
        frame.meta["units_style"] = "metal"
        method = av.GFN0()
        driver = av.Evaluate(units="metal").set_evaluator(method)
        method.with_forces = True
        driver.run(frame)
        energy = method.last_energy()
        force = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
        assert np.isfinite(force).all() and np.any(force)
        method.with_forces = False
        del method
        frame["atoms"]["x"] = np.array([0.0, 1.1, -0.24])
        driver.run(frame)
        assert frame.meta["energy"] != pytest.approx(energy)
        for key in ("fx", "fy", "fz"):
            np.testing.assert_array_equal(frame["atoms"][key], np.zeros(3))

    @pytest.mark.parametrize("z,reason", [(9, "unsupported"), (7, "odd")])
    def test_single_point_rejects_invalid_molecule(self, z, reason):
        frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), 20.0)
        frame.meta["units_style"] = "metal"
        frame["atoms"]["atomic_number"] = np.array([z, 1, 1], dtype=np.uint32)
        with pytest.raises((ValueError, RuntimeError), match=reason):
            av.single_point(frame, av.GFN0())


class TestIPEA:
    @needs("ATV_BUILD_VIB")
    def test_hessian_owns_force_settings(self, ch4_frame):
        method = av.IPEA()
        av.single_point(ch4_frame, method)
        previous = method.last_energy(), method.last_scc_iterations()
        method.compute_vip = method.compute_vea = True
        driver = av.Hessian()
        driver.set_evaluator(method)
        method.max_scc = 1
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
        for key, values in zip("xyz", xyz):
            np.testing.assert_allclose(ch4_frame["atoms"][key], values, atol=1e-12, rtol=0)
        # A new geometry must get its own equilibrium populations.
        ch4_frame["atoms"]["x"] = xyz[0] * 1.05
        fresh = av.Hessian()
        fresh.set_evaluator(av.IPEA())
        np.testing.assert_allclose(
            driver.run(ch4_frame).hessian,
            fresh.run(ch4_frame).hessian,
            atol=1e-10,
            rtol=0,
        )
        assert not method.with_forces and method.compute_vip and method.compute_vea
        assert previous == (method.last_energy(), method.last_scc_iterations())
        with pytest.raises(RuntimeError, match="already run"):
            driver.set_evaluator(method)

    @needs("ATV_BUILD_VIB")
    def test_hessian_rejects_open_shell(self, ch4_frame):
        driver = av.Hessian()
        driver.set_evaluator(av.IPEA(multiplicity=3))
        with pytest.raises(RuntimeError, match="open shell"):
            driver.run(ch4_frame)

    @needs("ATV_BUILD_VIB")
    def test_hessian_respects_scc_limit(self, ch4_frame):
        driver = av.Hessian()
        method = av.IPEA()
        method.max_scc = 1
        driver.set_evaluator(method)
        with pytest.raises(RuntimeError, match="SCC did not converge in 1"):
            driver.run(ch4_frame)

    def test_constructor_and_controls(self):
        from atomiverse.semiempirical import IPEA

        assert IPEA is av.IPEA
        method = IPEA(charge=2, multiplicity=1)
        assert (method.charge, method.multiplicity) == (2, 1)
        assert not (method.with_forces or method.compute_vip or method.compute_vea)
        method.scc_tol, method.max_scc, method.mix_beta = 1e-9, 150, 0.3
        assert (method.scc_tol, method.max_scc, method.mix_beta) == (1e-9, 150, 0.3)

    def test_single_point_publishes_requested_results(self, ch4_frame):
        method = av.IPEA()
        av.single_point(ch4_frame, method)
        assert method.last_vip() == method.last_vea() == 0
        method.with_forces = method.compute_vip = method.compute_vea = True
        av.single_point(ch4_frame, method)
        assert ch4_frame.meta["energy"] == pytest.approx(method.last_energy())
        assert method.last_energy() < 0
        assert method.last_vip() > 0 > method.last_vea()
        assert 0 < method.last_scc_iterations() <= method.max_scc
        assert method.last_scc_residual() < method.scc_tol
        for axis in "xyz":
            force = np.asarray(ch4_frame["atoms"]["f" + axis])
            assert np.linalg.norm(force) > 0
            assert abs(force.sum()) < 1e-6

    @pytest.mark.parametrize("charge,spin", [(0, 3), (1, 1)])
    def test_single_point_rejects_open_shell(self, ch4_frame, charge, spin):
        with pytest.raises(RuntimeError, match="closed.shell"):
            av.single_point(ch4_frame, av.IPEA(charge, spin))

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
            av.single_point(frame, av.IPEA())


def test_gfn1_thermal_water():
    """Compare both public paths on the 10000 K xtb 6.8.0 water pin."""
    from atomiverse._binding import _cpp

    xyz = np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    frame = _make_water_frame(xyz, 30)
    cpu = av.GFN1(electronic_temperature=10000)
    cpu.scc_tol = 1e-11
    cpu.forces(frame)
    # regressions/semiempirical/gfn1-xtb/thermal-pins.jsonl
    assert frame.meta["energy"] == pytest.approx(-5.769281985371722 * 27.211386245988,
                                                 abs=1e-4)
    assert cpu.last_electron_count() == pytest.approx(8, abs=1e-10)
    assert cpu.last_entropy() > 0
    assert cpu.last_internal_energy() > cpu.last_energy()
    assert cpu.last_occupations()[4] == pytest.approx(0.009681395678579039, abs=1e-5)
    assert cpu.last_charges()[0] == pytest.approx(-0.6628498584879172, abs=1e-5)

    if not hasattr(_cpp, "_CudaGFN1"):
        with pytest.raises(ValueError, match="CUDA"):
            av.GFN1(device="cuda")
        return
    gpu = av.GFN1(electronic_temperature=10000, device="cuda")
    gpu.scc_tol = cpu.scc_tol
    frame = _make_water_frame(xyz, 30)
    forces = cpu.forces(frame)
    other = _make_water_frame(xyz, 30)
    np.testing.assert_allclose(gpu.forces(other), forces, rtol=1e-9, atol=0)
    assert other.meta["energy"] == pytest.approx(frame.meta["energy"], rel=1e-9)
    np.testing.assert_allclose(gpu.last_occupations(), cpu.last_occupations(), atol=1e-10, rtol=0)
    np.testing.assert_allclose(gpu.last_charges(), cpu.last_charges(), atol=1e-10, rtol=0)
    gpu.run(other)
    assert gpu.last_energy() == pytest.approx(cpu.last_energy(), rel=1e-9)


def test_gfn1_borrowed_evaluate_retry():
    """A rejected SCC trial must leave the last accepted result intact."""
    from atomiverse._binding import _cpp

    xyz = np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    for device in (["cpu", "cuda"] if hasattr(_cpp, "_CudaGFN1") else ["cpu"]):
        frame = _make_water_frame(xyz, 30)
        frame.meta["units_style"] = "metal"
        method = av.GFN1(electronic_temperature=10000, device=device)
        driver = av.Evaluate(device=device, units="metal").set_evaluator(method)
        method.with_forces = True
        method.scc_tol = 1e-11
        driver.run(frame)
        assert method.last_energy() == pytest.approx(frame.meta["energy"])
        assert method.last_scc_residual() <= method.scc_tol
        assert method.last_electron_count() == pytest.approx(8)
        charges = method.last_charges()
        assert charges[0] == pytest.approx(-0.6628498584879172, abs=1e-5)
        assert np.any(frame["atoms"]["fx"])
        if device == "cuda":
            method.max_scc = 1
            frame.meta["energy"] = 42.0
            frame["atoms"]["fx"] = np.full(3, 17.0)
            with pytest.raises(RuntimeError, match="SCC did not converge"):
                driver.run(frame)
            assert frame.meta["energy"] == 42.0
            np.testing.assert_array_equal(frame["atoms"]["fx"], np.full(3, 17.0))
            np.testing.assert_array_equal(method.last_charges(), charges)
            method.max_scc = 250
        else:
            method.max_scc = 1
            with pytest.raises(RuntimeError, match=r"SCC did not converge.*scc_tol 1\.0+e-11"):
                method.run(frame)
            method.max_scc = 250
        del method
        driver.run(frame)
        assert frame.meta["energy"] == pytest.approx(-5.769281985371722 * 27.211386245988,
                                                     abs=1e-4)
        np.testing.assert_array_equal(frame["atoms"]["x"], xyz[:, 0])
