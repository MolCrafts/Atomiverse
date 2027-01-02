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
Å, angle(HOH) = 103.53103 deg        transcript
===================================  =========================================

The water coordinates are derived here from the pinned internal
coordinates, never transcribed from a rounded Cartesian table.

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

# ── Pinned CH4 oracle (MOPAC AM1 reference 23.2.5, `AM1 1SCF XYZ`) ──

_H = 0.629118  # [A] per-axis H displacement -> C-H = 1.0897 A
_ORACLE_C = -0.262125  # [e]
_ORACLE_H = 0.065531  # [e]
_TOL_RESULT_CHARGE = 5.0e-5  # [e]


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


# ── AM1 water fixtures ──

#: MOPAC 7.00 `AM1 PRECISE EF` optimized internal coordinates of water.
_R_OH_MOPAC = 0.961267  # [Å]
_HOH_MOPAC_DEG = 103.53103  # [degrees]
#: The same case's cubic cell (isolation only; AM1 here is non-periodic).
_BOX_MOPAC = 30.0  # [Å]
#: Cubic cell of the other water frames.
_BOX_FORCE = 20.0  # [Å]

#: MOPAC stopped at
#: RMS gradient 0.00141 kcal/mol/Å, so the published optimum must also be a
#: stationary point of ATV's own AM1 surface.
_TOL_STATIONARY_EV_A = 5.0e-3  # [eV/Å]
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
    def test_dipole_snapshots_and_failed_solve(self, factory):
        method = factory()
        assert method.last_result().dipole_debye is None
        assert method.last_result().dipole_norm_debye is None
        method.set_convergence(1e-11, 1e-12)
        frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), _BOX_MOPAC)
        energy = method.calc_energy(frame)
        vector = energy.dipole_debye
        assert vector.shape == (3,) and vector.dtype == np.float64
        assert 1 < energy.dipole_norm_debye < 3  # water, in Debye
        assert energy.dipole_norm_debye == pytest.approx(np.linalg.norm(vector))
        for name in ("dipole_debye", "dipole_norm_debye"):
            with pytest.raises(AttributeError):
                setattr(energy, name, None)
        vector[:] = 0
        assert np.linalg.norm(energy.dipole_debye) > 1

        frame.meta["units_style"] = "invalid"
        with pytest.raises(ValueError, match="unknown style"):
            method.calc_forces(frame)
        rejected = method.last_result()
        assert not rejected.converged
        assert rejected.dipole_debye is None and rejected.dipole_norm_debye is None
        assert rejected.orbital_energies_ev.size == 0 and np.isnan(rejected.homo_lumo_gap_ev)
        assert energy.converged and energy.orbital_energies_ev.size > 0
        assert np.linalg.norm(energy.dipole_debye) > 1

        frame.meta["units_style"] = "real"
        assert method.calc_forces(frame).shape == (3, 3)
        forces = method.last_result()
        np.testing.assert_allclose(forces.dipole_debye, energy.dipole_debye, atol=1e-8, rtol=0)
        method.set_max_iter(1)
        with pytest.raises(RuntimeError, match="did not converge"):
            method.calc_energy(frame)
        failed = method.last_result()
        assert not failed.converged and failed.dipole_debye is None and failed.dipole_norm_debye is None
        assert method.has_density()
        method.set_max_iter(300)
        assert method.calc_energy(frame).dipole_debye is not None
        assert forces.converged and forces.dipole_debye is not None
        assert failed.dipole_debye is None

        for entry in (method.calc_energy, method.calc_forces):
            saved = method.calc_energy(frame)
            with pytest.raises(TypeError, match=r"expected a molpy\.Frame"):
                entry(None)
            rejected = method.last_result()
            assert not rejected.converged
            assert rejected.dipole_debye is None and rejected.dipole_norm_debye is None
            assert rejected.orbital_energies_ev.size == 0 and rejected.occupations.size == 0
            assert np.isnan(rejected.homo_lumo_gap_ev) and np.isnan(rejected.heat_of_formation_kcal_mol)
            assert saved.converged and saved.dipole_debye is not None
            assert saved.orbital_energies_ev.size > 0

        nested = factory()
        nested.set_convergence(1e-11, 1e-12)
        atv.Evaluate(units="real").set_evaluator(nested).run(frame)
        np.testing.assert_allclose(nested.last_result().dipole_debye, energy.dipole_debye, atol=1e-8, rtol=0)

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
    @pytest.mark.parametrize(
        "identity, message", [({"charge": 1}, "even electron count"), ({"multiplicity": 3}, "singlet")]
    )
    def test_cpu_new_method_identity_rejected_before_scf(self, factory, identity, message) -> None:
        """CPU stores identity in the ctor, then rejects unsupported preparation."""
        method = factory(**identity)
        for key, value in identity.items():
            assert getattr(method, key) == value
        frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), 20.0)
        frame.meta["energy"] = 123.0
        with pytest.raises(ValueError, match=message):
            method.calc_energy(frame)
        assert not method.has_density()
        assert np.isnan(method.last_energy())
        assert frame.meta["energy"] == 123.0

    @pytest.mark.parametrize("factory", [atv.semiempirical.MNDO, atv.semiempirical.PM3])
    @pytest.mark.parametrize("charge", [1, -1])
    def test_ion_standalone_and_mounted(self, factory, charge) -> None:
        if charge == 1:
            frame = _make_ch4_frame()
            frame["atoms"]["atomic_number"][0] = 7  # ammonium
            frame["atoms"]["mass"][0] = 14.007
        else:
            frame = _make_acetate_frame(with_bonds=False)
        frame.meta["units_style"] = "metal"
        n = len(frame["atoms"]["x"])
        method = factory(charge=charge)
        method.set_convergence(1e-10)
        for key in ("fx", "fy", "fz"):
            frame["atoms"][key] = np.full(n, 7.0)
        energy = method.calc_energy(frame)
        assert energy.converged and energy.total_energy_ev == frame.meta["energy"]
        np.testing.assert_array_equal(energy.mulliken_charges, frame["atoms"]["charge"])
        for key in ("fx", "fy", "fz"):
            np.testing.assert_array_equal(frame["atoms"][key], np.full(n, 7.0))
        forces = method.calc_forces(frame)
        assert forces.shape == (n, 3) and np.isfinite(forces).all()
        heat = method.last_heat_of_formation()
        assert np.isfinite(heat)

        def check_publication(current):
            result = current.last_result()
            assert result.converged and current.charge == charge
            assert result.total_energy_ev == pytest.approx(energy.total_energy_ev, abs=1e-8)
            assert current.last_energy() == pytest.approx(result.total_energy_ev, abs=1e-8)
            assert frame.meta["energy"] == pytest.approx(result.total_energy_ev, abs=1e-8)
            assert current.last_heat_of_formation() == pytest.approx(heat, abs=1e-8)
            assert sum(result.mulliken_charges) == pytest.approx(charge, abs=1e-8)
            np.testing.assert_allclose(result.mulliken_charges, frame["atoms"]["charge"], rtol=0, atol=1e-8)
            np.testing.assert_allclose(result.forces_ev_a, forces.ravel(), rtol=0, atol=1e-7)
            columns = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
            np.testing.assert_allclose(columns, forces, rtol=0, atol=1e-7)

        check_publication(method)
        mounted = factory(charge=charge)
        mounted.set_convergence(1e-10)
        driver = atv.Evaluate(units="metal").set_evaluator(mounted)
        for _ in range(2):
            frame.meta["energy"] = 123.0
            for key in ("charge", "fx", "fy", "fz"):
                frame["atoms"][key][:] = 7.0
            driver.run(frame)
            check_publication(mounted)

    @pytest.mark.parametrize("factory", [atv.semiempirical.MNDO, atv.semiempirical.PM3])
    @pytest.mark.parametrize("identity", [{"charge": 1}, {"multiplicity": 3}])
    def test_cuda_new_method_identity_rejected_at_construction(self, factory, identity) -> None:
        from atomiverse._binding import _cpp

        if not hasattr(_cpp, "_Cuda" + factory.__name__):
            pytest.skip("CUDA binding not built")
        with pytest.raises(ValueError, match=r"zero charge|closed-shell molecules only"):
            factory(device="cuda", **identity)


# ── CH4 single point ────────────────────────────────────────────────


def test_am1_methane_charges_match_mopac() -> None:
    frame = _make_ch4_frame()
    method = atv.semiempirical.AM1()
    atv.single_point(frame, method)
    assert "scalars" not in frame and "stress" not in frame
    assert isinstance(frame.meta["energy"], float)
    np.testing.assert_allclose(method.last_charges(), [_ORACLE_C] + [_ORACLE_H] * 4, rtol=0, atol=_TOL_RESULT_CHARGE)


# ── AM1 forces around the MOPAC optimum ─────────────────────────────


def test_am1_forces_vanish_at_mopac_optimum() -> None:
    frame = _make_water_frame(_c2v_water_coords(_R_OH_MOPAC, _HOH_MOPAC_DEG), _BOX_MOPAC)
    assert np.abs(atv.semiempirical.AM1().calc_forces(frame)).max() <= _TOL_STATIONARY_EV_A


def test_am1_stretched_bond_force_points_back_at_oxygen() -> None:
    # O is at the origin and H1 on +x, so the stretch is a pure elongation.
    coords = _c2v_water_coords(_R_OH_MOPAC, _HOH_MOPAC_DEG)
    coords[1, 0] += _STRETCH_A
    forces = atv.semiempirical.AM1().calc_forces(_make_water_frame(coords, _BOX_MOPAC))
    assert forces[1, 0] < -_TOL_STATIONARY_EV_A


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
    grown.insert("atomic_number", np.append(np.asarray(atoms["atomic_number"], dtype=np.uint32), np.uint32(6)))
    frame["atoms"] = grown
    return frame


class TestImpossibleGeometry:
    @pytest.mark.parametrize(
        "factory", [atv.semiempirical.AM1, atv.semiempirical.RM1, atv.semiempirical.MNDO, atv.semiempirical.PM3]
    )
    def test_overlap_refused_before_scf_with_pair_named(self, factory) -> None:
        method = factory()
        assert method.calc_energy(_make_ch4_frame()).dipole_debye is not None
        with pytest.raises(ValueError, match="before the SCF") as excinfo:
            atv.single_point(_ch4_with_stray_carbon(), method)
        message = str(excinfo.value)
        assert "before the SCF" in message
        assert "1 atom pair" in message
        assert "C0-C5 0.640 A (limit 0.912 A)" in message
        assert np.isnan(method.last_energy())
        assert not method.last_result().converged
        assert method.last_result().dipole_debye is None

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
def test_hessian_accepts_the_method(name) -> None:
    method = getattr(atv.semiempirical, name)()
    driver = atv.vibration.Hessian()
    if name == "GFN2":
        driver.set_neighbor(atv.neighbor.NeighborList(2.0, 0.3))
    elif name == "GFN0":
        driver.set_neighbor(atv.neighbor.NeighborList(22.0, 0.3))
    driver.set_evaluator(method)
    hessian = driver.run(_make_h2_frame(0.74)).hessian
    assert hessian.shape == (6, 6)
    assert hessian[5, 5] > 1.0


class TestNddoOrbitals:
    @pytest.mark.parametrize("name", ["AM1", "RM1", "MNDO", "PM3"])
    def test_restricted_snapshots_keep_ev_and_own_their_arrays(self, name):
        method = getattr(atv.semiempirical, name)()
        result = method.calc_energy(_make_h2_frame(0.74))
        levels = result.orbital_energies_ev
        assert levels.shape == (2,)
        assert result.homo_lumo_gap_ev == levels[1] - levels[0]
        np.testing.assert_array_equal(result.occupations, [2, 0])
        for field in ("orbital_energies_ev", "occupations"):
            a, b = getattr(result, field), getattr(result, field)
            assert a.dtype == b.dtype == np.float64
            assert not np.shares_memory(a, b)
            a[0] = np.nan
            np.testing.assert_array_equal(getattr(result, field), b)
            with pytest.raises(AttributeError):
                setattr(result, field, b)
        with pytest.raises(AttributeError):
            result.homo_lumo_gap_ev = 0.0
        assert result.alpha_orbital_energies_ev.size == result.beta_orbital_energies_ev.size == 0
        assert result.alpha_occupations.size == result.beta_occupations.size == 0
        assert np.isnan(result.alpha_homo_lumo_gap_ev) and np.isnan(result.beta_homo_lumo_gap_ev)
        frame = _make_h2_frame(0.74)
        frame.meta["units_style"] = "real"
        assert method.calc_forces(frame).shape == (2, 3)
        snapshot = method.last_result()
        assert snapshot.converged
        assert not np.array_equal(method.calc_energy(_make_h2_frame(0.88)).orbital_energies_ev, levels)
        del method
        np.testing.assert_allclose(snapshot.orbital_energies_ev, levels, rtol=0, atol=1e-10)
        np.testing.assert_array_equal(result.orbital_energies_ev, levels)

    @pytest.mark.parametrize("charge, multiplicity", [(0, 1), (1, 2)])
    @pytest.mark.parametrize("entry", ["calc_energy", "calc_forces"])
    @pytest.mark.parametrize("failure", ["units", "overlap", "iterations"])
    def test_failed_trial_withdraws_levels_but_keeps_accepted_guess(self, charge, multiplicity, entry, failure):
        method = atv.semiempirical.AM1(charge=charge, multiplicity=multiplicity)
        xyz = _c2v_water_coords(0.96, 104.5)
        original = _make_water_frame(xyz, _BOX_MOPAC)
        snapshot = method.calc_energy(original)
        fields = [""] if multiplicity == 1 else ["alpha_", "beta_"]
        saved = {}
        for prefix in fields:
            for suffix in ("orbital_energies_ev", "occupations"):
                field = prefix + suffix
                saved[field] = getattr(snapshot, field)
                assert saved[field].dtype == np.float64 and saved[field].shape == (6,)
                copy = getattr(snapshot, field)
                assert not np.shares_memory(copy, saved[field])
                copy[0] = np.nan
        heat = snapshot.heat_of_formation_kcal_mol
        assert np.isfinite(heat)
        method.set_max_iter(1)
        moved = xyz.copy()
        moved[1, 0] = 0.0 if failure == "overlap" else 1.06
        trial = _make_water_frame(moved, _BOX_MOPAC)
        if failure == "units":
            trial.meta["units_style"] = "unknown"
        with pytest.raises(RuntimeError if failure == "iterations" else ValueError):
            getattr(method, entry)(trial)
        failed = method.last_result()
        assert not failed.converged and method.has_density()
        assert np.isnan(failed.heat_of_formation_kcal_mol) and np.isnan(method.last_heat_of_formation())
        assert snapshot.converged and snapshot.heat_of_formation_kcal_mol == heat
        if failure == "iterations":
            assert failed.iterations == 1 and failed.total_energy_ev != snapshot.total_energy_ev
        else:
            assert failed.iterations == 0 and np.isnan(failed.total_energy_ev)
            assert np.isnan(failed.energy_ha) and len(failed.mulliken_charges) == 0
        assert np.isnan(method.last_energy()) and method.last_charges().size == 0
        for prefix in ("", "alpha_", "beta_"):
            assert getattr(failed, prefix + "orbital_energies_ev").size == 0
            assert getattr(failed, prefix + "occupations").size == 0
            assert np.isnan(getattr(failed, prefix + "homo_lumo_gap_ev"))
        # Two iterations suffice at the accepted geometry only with the retained guess.
        method.set_max_iter(2)
        current = method.calc_energy(original)
        assert current.converged and not failed.converged
        for field, values in saved.items():
            np.testing.assert_array_equal(getattr(snapshot, field), values)
            np.testing.assert_allclose(getattr(current, field), values, rtol=0, atol=1e-5)

    def test_hydrogen_has_no_frontier_pair_and_cannot_mount(self):
        frame = _gfn_frame([1], np.zeros((1, 3)))
        method = atv.semiempirical.AM1(multiplicity=2)
        result = method.calc_energy(frame)
        assert result.orbital_energies_ev.size == result.occupations.size == 0
        assert np.isnan(result.homo_lumo_gap_ev)
        np.testing.assert_array_equal(result.alpha_occupations, [1])
        np.testing.assert_array_equal(result.beta_occupations, [0])
        assert result.alpha_orbital_energies_ev.shape == result.beta_orbital_energies_ev.shape == (1,)
        assert np.isnan(result.alpha_homo_lumo_gap_ev) and np.isnan(result.beta_homo_lumo_gap_ev)
        with pytest.raises(ValueError, match="standalone"):
            atv.Evaluate(units="metal").set_evaluator(method).run(frame)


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


# AmberTools 26.0 SQM 19, sqm -O -i sqm.in -o sqm.out. Singlet, qm_theory and
# qmcharge below, maxcyc=0, tight_p_conv=1, scfconv=1.d-10, itrmax=1000,
# verbosity=4, printcharges=1. Total SCF energy and heat of formation in eV,
# Mulliken charges rounded to 0.001 e. Negate "Forces on QM atoms" (gradients)
# and divide by 23.061 kcal/mol per eV to obtain forces in eV/Angstrom.
@pytest.mark.parametrize(
    "factory, charge, energy, heat, charges, forces",
    [
        (
            atv.semiempirical.MNDO,
            +1,
            -256.94719502,
            7.18140672,
            [0.061, 0.242, 0.246, 0.227, 0.223],
            [
                [-0.7969230085, -0.6667069165, 1.092608852],
                [-0.2719669478, -0.0634738813, -0.1267944294],
                [0.7928769539, 0.7310227584, -0.6261648955],
                [-0.267467452, 0.5430477658, -0.059381374],
                [0.5434804544, -0.5438897264, -0.2802681532],
            ],
        ),
        (
            atv.semiempirical.MNDO,
            -1,
            -787.08766869,
            -4.10877188,
            [0.342, -0.602, -0.663, -0.077],
            [
                [-3.1892000774, 2.869571333, 0.2894128966],
                [4.859644599, -1.5847551743, 0.0118329464],
                [-1.5194468001, -0.5712317054, -0.1776203261],
                [-0.1509977214, -0.7135844533, -0.1236255169],
            ],
        ),
        (
            atv.semiempirical.PM3,
            +1,
            -217.07838005,
            6.76597619,
            [0.929, 0.023, 0.027, 0.012, 0.009],
            [
                [-0.675947475, -0.5709585282, 0.8825519364],
                [-1.0236390625, -0.7917879867, -0.7596330723],
                [1.3844303558, 1.347754617, -1.2529867557],
                [0.4374406932, -0.1079446737, 0.6618548969],
                [-0.1222845114, 0.1229365717, 0.4682129948],
            ],
        ),
        (
            atv.semiempirical.PM3,
            -1,
            -722.48934262,
            -4.6666888,
            [0.388, -0.638, -0.701, -0.049],
            [
                [-2.597011792, 2.2195279192, 0.2663455833],
                [2.8416905024, -0.9243778358, -0.0252289786],
                [-0.3879568744, -1.1565325463, -0.1054323896],
                [0.1432781639, -0.1386175371, -0.1356842151],
            ],
        ),
    ],
)
def test_sqm_ion_results_in_metal_units(factory, charge, energy, heat, charges, forces):
    if charge == 1:
        frame = _gfn_frame(
            [7, 1, 1, 1, 1],
            np.array([[0, 0, 0], [0.62, 0.60, 0.56], [-0.59, -0.61, 0.63], [-0.62, 0.54, -0.59], [0.55, -0.58, -0.61]]),
        )
    else:
        frame = _gfn_frame(
            [6, 8, 8, 1], np.array([[0, 0, 0], [1.22, 0.08, 0.03], [-0.61, 1.12, -0.04], [-0.58, -0.94, 0.08]])
        )
    frame.meta["units_style"] = "metal"
    method = factory(charge=charge)
    method.set_convergence(1e-10, 1e-11)
    actual = method.calc_forces(frame)
    result = method.last_result()
    assert result.converged
    assert result.total_energy_ev == pytest.approx(energy, abs=0.001)
    assert method.last_heat_of_formation() == pytest.approx(heat, abs=0.001)
    assert sum(result.mulliken_charges) == pytest.approx(charge, abs=1e-8)
    np.testing.assert_allclose(result.mulliken_charges, charges, rtol=0, atol=0.0006)
    np.testing.assert_allclose(actual, forces, rtol=0, atol=0.002)
    np.testing.assert_allclose(result.forces_ev_a, np.ravel(forces), rtol=0, atol=0.002)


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


def test_gfn2_molecular_moments_require_a_converged_cluster():
    method = atv.semiempirical.GFN2()
    frame = _make_h2_frame(0.92)
    frame["atoms"]["atomic_number"][1] = 9
    lattice = atv.semiempirical.GFN2(boundary=atv.semiempirical.DftbBoundary.lattice)
    for read in (lattice.last_dipole, lattice.last_quadrupole):
        with pytest.raises(RuntimeError, match="cluster"):
            read()
    for read in (method.last_dipole, method.last_quadrupole):
        with pytest.raises(RuntimeError, match="calc_energy"):
            read()
    method.calc_energy(frame)
    for read, size in ((method.last_dipole, 3), (method.last_quadrupole, 6)):
        values = read()
        assert values.shape == (size,)
        assert np.isfinite(values).all()
        values.fill(np.nan)
        assert np.isfinite(read()).all()

    method.set_electric_field([0.0, 0.0, 0.001])
    with pytest.raises(RuntimeError, match="calc_energy"):
        method.last_dipole()
    method.calc_forces(frame)
    assert np.isfinite(method.last_quadrupole()).all()
    method.set_max_iter(1)
    with pytest.raises(RuntimeError, match="did not converge"):
        method.calc_energy(frame)
    with pytest.raises(RuntimeError, match="calc_energy"):
        method.last_quadrupole()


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
            [0, 0.001, 0],
            -0.019195568409395698,
            [-0.5637982955891045, 0.2809556400616364, 0.28284265552746524],
            [
                [0.10132955834346363, 0.4311900437571046, 0.0508116739985725],
                [0.024872576986628033, -0.1716465130765869, -0.02067917937448196],
                [-0.12620213533009128, -0.25954353068051705, -0.03013249462409062],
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


def test_gfn2_thermal_results():
    method = atv.semiempirical.GFN2(electronic_temperature=10000)
    assert method.electronic_temperature == 10000
    with pytest.raises(AttributeError):
        method.electronic_temperature = 0
    with pytest.raises(ValueError, match="temperature"):
        atv.semiempirical.GFN2(electronic_temperature=-1)
    frame = _make_h2_frame(2.5)
    assert method.calc_forces(frame).shape == (2, 3)
    assert method.last_occupations().shape == (2,)
    assert method.last_electron_count() == pytest.approx(2)
    assert method.last_entropy() > 0
    assert method.last_internal_energy() > method.last_energy() == frame.meta["energy"]
    assert method.calc_energy(frame).energy_ha * 27.211386245988 == pytest.approx(method.last_energy())


def test_gfn2_spin_fermi():
    method = atv.semiempirical.GFN2(charge=1, multiplicity=2, electronic_temperature=10000)
    assert method.last_alpha_occupations().size == method.last_beta_occupations().size == 0
    assert method.calc_forces(_make_h2_frame(2.5)).shape == (2, 3)
    assert method.last_alpha_occupations().shape == method.last_beta_occupations().shape == (2,)
    with pytest.raises(ValueError, match="spin_scale"):
        method.set_spin_polarization(1.0)
    method.set_convergence(1e-9)
    assert method.last_alpha_occupations().size == method.last_beta_occupations().size == 0


def test_gfn2_orbital_spectrum():
    method = atv.semiempirical.GFN2(electronic_temperature=300)
    assert method.last_orbital_energies().size == 0
    assert np.isnan(method.last_homo_lumo_gap())
    frame = _make_h2_frame(0.74)
    assert method.calc_energy(frame).converged
    levels = method.last_orbital_energies()
    occupations = method.last_occupations()
    assert levels.shape == occupations.shape == (2,)
    assert levels.dtype == occupations.dtype == np.float64
    assert method.last_homo_lumo_gap() == levels[1] - levels[0] > 0
    # Changing Frame energies to Hartree leaves the spectral levels in eV.
    method.calc_forces(atv.units.convert(frame, "electron"))
    np.testing.assert_allclose(method.last_orbital_energies(), levels, atol=1e-10, rtol=0)
    np.testing.assert_allclose(method.last_occupations(), occupations, atol=1e-10, rtol=0)
    levels.fill(np.nan)
    assert np.isfinite(method.last_orbital_energies()).all()
    method.set_convergence(1e-9)
    assert method.last_orbital_energies().size == method.last_occupations().size == 0
    assert np.isnan(method.last_homo_lumo_gap())
    method.calc_energy(frame)
    with pytest.raises((ValueError, RuntimeError), match="odd valence"):
        method.calc_energy(_gfn_frame([1], np.zeros((1, 3))))
    assert method.last_orbital_energies().size == method.last_occupations().size == 0
    assert np.isnan(method.last_homo_lumo_gap())


def test_gfn2_bond_orders():
    method = atv.semiempirical.GFN2()
    assert method.last_bond_orders().shape == (0, 0)
    assert method.calc_energy(_make_h2_frame(0.74)).converged
    orders = method.last_bond_orders()
    assert orders.shape == (2, 2) and orders.dtype == np.float64
    orders.fill(np.nan)
    assert np.isfinite(method.last_bond_orders()).all()
    with pytest.raises(ValueError, match="tol"):
        method.set_convergence(-1.0)
    assert method.last_bond_orders().shape == (2, 2)
    method.set_mixing(0.2)
    assert method.last_bond_orders().shape == (0, 0)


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


def test_gfn2_periodic_forces_publish_frame_results():
    frame = _make_h2_frame(0.79)
    frame.box = molpy.Box.cube(5.0)
    lattice = atv.semiempirical.DftbBoundary.lattice
    method = atv.semiempirical.GFN2(boundary=lattice)
    forces = method.calc_forces(frame)
    assert method.boundary == lattice
    assert frame.meta["units_style"] == "electronic"
    assert method.last_energy() == frame.meta["energy"]
    np.testing.assert_array_equal(method.last_charges(), frame["atoms"]["charge"])
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))
    with pytest.raises(ValueError, match="multiplicity"):
        atv.semiempirical.GFN2(multiplicity=3, boundary=lattice)


def test_gfn2_hydrogen_fluoride():
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([9, 1], dtype=np.uint32))
    atoms.insert("mass", np.array([18.998403163, 1.008]))
    atoms.insert("x", np.array([1.12, 0.0]))
    for axis in "yz":
        atoms.insert(axis, np.zeros(2))
    frame["atoms"] = atoms
    atv.semiempirical.GFN2().calc_forces(frame)
    q = frame["atoms"]["charge"]
    assert abs(sum(q)) < 1e-12
    f, h = 0, 1
    assert q[h] > 0 > q[f]
    assert frame["atoms"]["fx"][h] > 0 > frame["atoms"]["fx"][f]


def test_gfn2_single_point_rejects_unsupported_element():
    frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), 20.0)
    frame["atoms"]["atomic_number"] = np.array([35, 1, 1], dtype=np.uint32)
    with pytest.raises(RuntimeError, match="unsupported element Z=35"):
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

    def test_thermal_results(self):
        method = atv.semiempirical.GFN0(electronic_temperature=4000)
        assert method.electronic_temperature == 4000
        with pytest.raises(AttributeError):
            method.electronic_temperature = 0
        with pytest.raises(ValueError, match="temperature"):
            atv.semiempirical.GFN0(electronic_temperature=-1)
        frame = _make_h2_frame(3.0)
        assert method.calc_forces(frame).shape == (2, 3)
        assert method.last_occupations().shape == (4,)
        assert method.last_electron_count() == pytest.approx(2)
        assert method.last_entropy() > 0
        assert method.last_energy() == pytest.approx(frame.meta["energy"])
        assert method.last_internal_energy() > method.last_energy()

    # xTB 6.8.0, neutral CH2 (Å): --gfn 0 --chrg 0 --uhf 2 --etemp 0 --acc 1.0 --grad --json --norestart
    # SCF energy (Eh) and negative gradients (Eh/bohr), converted to eV and eV/Å; partial charges (e).
    def test_triplet(self):
        xyz = np.array([[0.01, -0.02, 0.03], [1.09, 0.04, -0.05], [-0.53, 0.91, 0.13]])
        energy = -83.12863146449453
        frame = molpy.Frame()
        frame.meta["units_style"] = "electronic"
        atoms = molpy.Block()
        atoms.insert("atomic_number", np.array([6, 1, 1], dtype=np.uint32))
        for key, column in zip("xyz", xyz.T, strict=True):
            atoms.insert(key, column.copy())
        frame["atoms"] = atoms
        forces = atv.semiempirical.GFN0(charge=0, multiplicity=3).calc_forces(frame)
        expected = [
            [0.6822017659384456, 0.998163806575555, 0.009483017635655006],
            [-0.23655201786240646, -0.5973184211933682, -0.018988668457941286],
            [-0.4456497480760341, -0.4008453853822022, 0.00950565082228628],
        ]
        np.testing.assert_allclose(forces, expected, atol=1e-3, rtol=0)
        assert frame.meta["energy"] == pytest.approx(energy, abs=1e-4, rel=0)
        np.testing.assert_allclose(frame["atoms"]["charge"], [-0.45470483, 0.22689568, 0.22780915], atol=1e-6, rtol=0)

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

    def test_evaluate_reuses_method(self):
        frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), 20.0)
        frame.meta["units_style"] = "metal"
        method = atv.semiempirical.GFN0(charge=1, multiplicity=2)
        driver = atv.Evaluate(units="metal").set_evaluator(method)
        driver.set_neighbor(atv.neighbor.NeighborList(22.0, 0.3))
        driver.run(frame)
        energy = method.last_energy()
        force = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
        assert np.isfinite(force).all() and np.any(force)
        assert np.sum(frame["atoms"]["charge"]) == pytest.approx(1, abs=1e-6)
        del method
        frame["atoms"]["x"] = np.array([0.0, 1.1, -0.24])
        driver.run(frame)
        assert frame.meta["energy"] != pytest.approx(energy)

    def test_calc_energy_and_forces_chlorine_monofluoride(self):
        frame = _gfn_frame([17, 9], np.array([[0.0, 0.0, 0.0], [1.65, 0.12, -0.08]]))
        method = atv.semiempirical.GFN0()
        method.calc_energy(frame)
        energy = frame.meta["energy"]
        np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
        forces = method.calc_forces(frame)
        assert forces.shape == (2, 3)
        assert np.isfinite(forces).all() and np.any(forces)
        assert method.last_energy() == pytest.approx(energy)
        np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))

    @pytest.mark.parametrize("z,reason", [(10, "unsupported element Z=10"), (7, "odd")])
    def test_single_point_rejects_invalid_molecule(self, z, reason):
        frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), 20.0)
        frame.meta["units_style"] = "metal"
        frame["atoms"]["atomic_number"] = np.array([z, 1, 1], dtype=np.uint32)
        with pytest.raises((ValueError, RuntimeError), match=reason):
            atv.single_point(frame, atv.semiempirical.GFN0())


class TestIPEA:
    def test_calc_forces_phosphorus_sulfur(self):
        frame = _gfn_frame([15, 16, 1], np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 1.94], [1.31, 0.03, -0.53]]))
        method = atv.semiempirical.IPEA()
        forces = method.calc_forces(frame)
        assert forces.shape == (3, 3)
        assert np.isfinite(forces).all()
        assert frame.meta["energy"] == method.last_energy()
        np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())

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

    def test_vertical_energies_only_on_request(self, ch4_frame):
        method = atv.semiempirical.IPEA()
        method.calc_energy(ch4_frame)
        assert np.isnan([method.last_vip(), method.last_vea()]).all()
        method.set_compute_vip(True)
        method.set_compute_vea(True)
        method.calc_energy(ch4_frame)
        assert method.last_vip() > 0 > method.last_vea()

    def test_open_shell_daughter_settings_and_frame_results(self, ch4_frame):
        method = atv.semiempirical.IPEA(charge=1, multiplicity=2)
        method.set_compute_vip(True)
        method.set_compute_vea(True, daughter_multiplicity=3)
        forces = method.calc_forces(ch4_frame)
        assert (method.vip_multiplicity, method.vea_multiplicity) == (1, 3)
        assert np.isfinite([method.last_vip(), method.last_vea()]).all()
        # Same electronic-unit methane cation as IPEA.CalcEnergyMatchesMethaneRedox.
        assert method.last_energy() == pytest.approx(-109.23506057136008, abs=1e-4, rel=0)
        assert ch4_frame.meta["energy"] == method.last_energy()
        assert forces.shape == (5, 3)
        atoms = ch4_frame["atoms"]
        np.testing.assert_array_equal(np.column_stack([atoms["f" + k] for k in "xyz"]), forces)
        np.testing.assert_array_equal(atoms["charge"], method.last_charges())
        method.set_compute_vip(True, daughter_multiplicity=3)
        assert np.isnan(method.last_vip()) and np.isfinite(method.last_vea())
        method.set_compute_vea(True)
        assert np.isnan(method.last_vea())
        assert (method.vip_multiplicity, method.vea_multiplicity) == (3, 1)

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

    @pytest.mark.parametrize("z,distance", [(9, 0.93), (17, 1.28)])
    def test_hydrogen_halide_vertical_gaps(self, z, distance):
        frame = _gfn_frame([1, z], np.array([[0.0, 0.0, 0.0], [distance, 0.0, 0.0]]))
        method = atv.semiempirical.IPEA()
        method.set_compute_vip(True)
        method.set_compute_vea(True, daughter_multiplicity=2)
        forces = method.calc_forces(frame)
        assert (method.vip_multiplicity, method.vea_multiplicity) == (2, 2)
        assert np.isfinite([method.last_vip(), method.last_vea()]).all()
        assert forces.shape == (2, 3)
        assert np.isfinite(forces).all()
        assert frame.meta["energy"] == method.last_energy()
        np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())

    def test_single_point_rejects_unsupported_species(self):
        frame = _gfn_frame([10], np.zeros((1, 3)))
        with pytest.raises(RuntimeError, match=r"unsupported element Z=10.*Use H/C/N/O/F/P/S/Cl"):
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


def test_gfn2_boron_chlorine_frame_results():
    frame = _gfn_frame([5, 17], np.array([[0.0, 0.0, 0.0], [1.72, 0.08, -0.05]]))
    method = atv.semiempirical.GFN2()
    atv.single_point(frame, method)
    assert frame.meta["units_style"] == "electronic"
    assert frame.meta["energy"] == method.last_energy()
    np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
    forces = method.calc_forces(frame)
    assert forces.shape == (2, 3)
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))


def test_gfn2_phosphorus_sulfur():
    xyz = np.array(
        [[0, 0, 0], [0.08, -0.06, 1.94], [1.36, 0.035, -0.47], [-0.695, 1.153, -0.51], [-0.635, -1.201, -0.44]]
    )
    frame = _gfn_frame([15, 16, 1, 1, 1], xyz)
    method = atv.semiempirical.GFN2(charge=0)
    method.set_max_iter(250)
    forces = method.calc_forces(frame)
    assert forces.shape == (5, 3)
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))
    np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
    assert frame.meta["energy"] == method.last_energy()
    # H3PS in the GFN2 C++ reference test, in eV.
    assert method.last_energy() == pytest.approx(-198.2969876962123, abs=1e-4, rel=0)


# xtb 6.8.0 (103e542), neutral singlets, XYZ in Å in the data file.
# --gfn 1 --grad --chrg 0 --uhf 0 --etemp 300 --acc 0.0001 --iterations 500 --norestart --json
# xtbout.json total energy (Eh), partial charges, fractional occupation and
# gradient file (-Eh/Bohr), converted with 27.211386245988 eV/Eh and 1.8897261245650618 Bohr/Å.
_GFN1_PS = [json.loads(line) for line in (Path(__file__).parent / "data/gfn1_ps.jsonl").read_text().splitlines()]


# xtb 6.8.0, XYZ in Å, --gfn 0 --grad --chrg Q --uhf (M-1) --etemp 0 --acc 1 --json --norestart.
# gradient SCF energy and negative derivatives converted with 27.211386245988 eV/Eh
# and 1.8897261245650618 Bohr/Å. Charges are xtbout.json partial charges.
_GFN0_PS = [json.loads(line) for line in (Path(__file__).parent / "data/gfn0_ps.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("pin", [p for p in _GFN0_PS if p["case"] in ("ps", "ps_plus")], ids=lambda p: p["case"])
def test_gfn0_phosphorus_sulfur(pin):
    frame = _gfn_frame(pin["Z"], np.array(pin["xyz_A"]))
    frame["atoms"]["charge"] = np.full(len(pin["Z"]), 42.0)
    method = atv.semiempirical.GFN0(charge=pin["charge"], multiplicity=pin["multiplicity"])
    result = method.calc_energy(frame)
    assert result.energy_ha * 27.211386245988 == pytest.approx(pin["energy_eV"], abs=1e-4, rel=0)
    np.testing.assert_allclose(frame["atoms"]["charge"], pin["charges"], atol=1e-6, rtol=0)
    forces = method.calc_forces(frame)
    np.testing.assert_allclose(forces, pin["forces_eV_A"], atol=1e-3, rtol=0)
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))
    assert frame.meta["energy"] == pytest.approx(pin["energy_eV"], abs=1e-4, rel=0)


@pytest.mark.parametrize("pin", _GFN1_PS, ids=lambda p: p["case"])
def test_gfn1_phosphorus_sulfur(pin):
    frame = _gfn_frame(pin["Z"], np.array(pin["xyz_A"]))
    method = atv.semiempirical.GFN1(0, 1, 300, device="cpu")
    method.set_convergence(2e-9)  # maximum shell error vs 2e-9 e RMS in the reference
    method.set_max_iter(500)
    result = method.calc_energy(frame)
    assert result.converged
    assert result.energy_ha * 27.211386245988 == pytest.approx(pin["energy_eV"], abs=1e-5, rel=0)
    forces = method.calc_forces(frame)
    np.testing.assert_allclose(forces, pin["forces_eV_A"], atol=1e-4, rtol=0)
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))
    assert method.last_scc_residual() < 2e-9
    assert method.last_energy() == pytest.approx(pin["energy_eV"], abs=1e-5, rel=0)
    assert frame.meta["energy"] == method.last_energy()
    np.testing.assert_allclose(method.last_charges(), pin["charges"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(frame["atoms"]["charge"], pin["charges"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(method.last_occupations(), pin["occupations"], atol=1e-6, rtol=0)
    assert method.last_electron_count() == pytest.approx(sum(pin["occupations"]), abs=1e-9, rel=0)


# xtb 6.8.0 (103e542), neutral singlets at 300 K. Each row gives the command and XYZ in Å.
# xtbout.json total energy in Eh, partial charges in e, orbital energies in eV and fractional
# occupation. Negate the gradient and convert with 27.211386245988 eV/Eh and 1.8897261245650618 Bohr/Å.
_GFN1_F_CL = [json.loads(line) for line in (Path(__file__).parent / "data/gfn1_f_cl.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("pin", _GFN1_F_CL, ids=lambda p: p["case"])
def test_gfn1_fluorine_chlorine(pin):
    electrons, orbitals = {"HF": (8, 6), "CH3Cl": (14, 19), "CH2FCl": (20, 21)}[pin["case"]]
    frame = _gfn_frame(pin["Z"], np.array(pin["xyz_A"]))
    method = atv.semiempirical.GFN1(0, 1, 300, device="cpu")
    method.set_convergence(2e-9)
    method.set_max_iter(500)
    result = method.calc_energy(frame)
    assert result.converged
    assert result.energy_ha * 27.211386245988 == pytest.approx(pin["energy_eV"], abs=1e-4, rel=0)
    assert frame.meta["energy"] == method.last_energy()
    np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())

    forces = method.calc_forces(frame)
    assert method.last_scc_residual() < 2e-9
    assert method.last_energy() == pytest.approx(pin["energy_eV"], abs=1e-4, rel=0)
    assert frame.meta["energy"] == method.last_energy()
    charges = method.last_charges()
    occupations = method.last_occupations()
    n = len(pin["Z"])
    for actual, key, shape, tolerance in (
        (forces, "forces_eV_A", (n, 3), 1e-3),
        (charges, "charges", (n,), 1e-4),
        (method.last_orbital_energies(), "orbital_energies_eV", (orbitals,), 1e-4),
        (occupations, "occupations", (orbitals,), 1e-6),
    ):
        assert actual.shape == shape
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, pin[key], atol=tolerance, rtol=0)
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))
    np.testing.assert_array_equal(frame["atoms"]["charge"], charges)
    assert charges.sum() == pytest.approx(0, abs=1e-9)
    assert occupations.sum() == pytest.approx(electrons, abs=1e-9, rel=0)
    assert method.last_electron_count() == pytest.approx(electrons, abs=1e-9, rel=0)


@pytest.mark.parametrize("z, distance", [(9, 0.96), (17, 1.28)], ids=["HF", "HCl"])
@pytest.mark.parametrize("model", [atv.semiempirical.ALPB, atv.semiempirical.GBSA])
def test_gfn1_halogen_solvent_retry(z, distance, model):
    frame = _gfn_frame([1, z], np.array([[0, 0, 0], [distance, 0, 0]]))
    method = atv.semiempirical.GFN1(electronic_temperature=300)
    method.set_solvation(model("water"))
    frame.meta["energy"] = 42.0
    for key in ("charge", "fx", "fy", "fz"):
        frame["atoms"][key] = np.array([1.0, -1.0])
    columns = {key: frame["atoms"][key].copy() for key in frame["atoms"]}
    with pytest.raises(ValueError, match="no solvent parameters for this element"):
        method.calc_forces(frame)
    _assert_gfn1_empty(method)
    assert np.isnan(method.last_solvation_energy())
    assert frame.meta["energy"] == 42.0
    for key, values in columns.items():
        np.testing.assert_array_equal(frame["atoms"][key], values)
    method.set_solvation(None)
    assert method.calc_energy(frame).converged
    assert method.last_solvation_energy() == 0.0


def test_gfn2_alpb():
    frame = _make_h2_frame(0.78)
    method = atv.semiempirical.GFN2()
    solvent = atv.semiempirical.ALPB("acetone")
    assert method.solvation is None
    method.set_solvation(solvent)
    assert method.solvation.solvent == "acetone"
    assert np.isnan(method.last_energy())
    assert method.calc_energy(frame).converged
    forces = method.calc_forces(frame)
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))
    np.testing.assert_array_equal(method.last_charges(), frame["atoms"]["charge"])
    assert np.isfinite(method.last_solvation_energy())
    method.set_solvation(None)
    assert np.isnan(method.last_solvation_energy())
    assert method.solvation is None
    lattice = atv.semiempirical.GFN2(boundary=atv.semiempirical.DftbBoundary.lattice)
    with pytest.raises(ValueError, match="cluster"):
        lattice.set_solvation(solvent)


def test_gfn1_bond_orders():
    method = atv.semiempirical.GFN1()
    assert method.last_bond_orders().shape == (0, 0)
    frame = _make_h2_frame(0.74)
    assert method.calc_energy(frame).converged
    saved = method.last_bond_orders()
    assert saved.shape == (2, 2) and saved.dtype == np.float64
    assert np.isfinite(saved).all()
    saved[0, 1] = np.nan
    assert np.isfinite(method.last_bond_orders()).all()
    method.set_solvation(atv.semiempirical.ALPB("water"))
    assert method.last_bond_orders().shape == (0, 0)
    method.calc_forces(frame)
    assert method.last_bond_orders().shape == (2, 2)
    assert np.isnan(saved[0, 1])


def test_gfn1_solvation_is_a_value():
    method = atv.semiempirical.GFN1()
    assert method.solvation is None
    method.set_solvation(atv.semiempirical.ALPB("water"))
    saved = method.solvation
    method.set_solvation(atv.semiempirical.ALPB("acetone"))
    assert saved.solvent == "water"
    method.set_solvation(None)
    assert method.solvation is None
    assert saved.solvent == "water"
    method.set_solvation(saved)
    assert method.solvation.solvent == "water"


def test_gbsa_rejects_wrong_parameter_form():
    with pytest.raises(ValueError, match="fitted"):
        atv.semiempirical.GFN2().set_solvation(atv.semiempirical.GBSA(78.4, {1: 1.2}, 0.002))
    with pytest.raises(ValueError, match="explicit"):
        atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio).set_solvation(atv.semiempirical.GBSA("water"))


def test_gfn2_gbsa():
    frame = _make_h2_frame(0.78)
    method = atv.semiempirical.GFN2()
    assert method.solvation is None
    method.set_solvation(atv.semiempirical.GBSA("water"))
    assert method.solvation.solvent == "water"
    forces = method.calc_forces(frame)
    assert forces.shape == (2, 3)
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))
    np.testing.assert_array_equal(method.last_charges(), frame["atoms"]["charge"])
    assert method.last_energy() == frame.meta["energy"]
    assert np.isfinite(method.last_solvation_energy())
    with pytest.raises(ValueError, match="solvent"):
        atv.semiempirical.GBSA("missing")
    method.set_solvation(atv.semiempirical.GBSA("acetone"))
    assert np.isnan(method.last_energy())
    assert method.calc_energy(frame).converged
    method.set_solvation(None)
    assert np.isnan(method.last_solvation_energy())
    assert method.calc_energy(frame).converged
    assert method.last_solvation_energy() == 0.0


def test_gfn1_gbsa():
    frame = _make_h2_frame(0.78)
    method = atv.semiempirical.GFN1()
    method.set_solvation(atv.semiempirical.GBSA("water"))
    assert method.solvation.solvent == "water"
    forces = method.calc_forces(frame)
    assert forces.shape == (2, 3)
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))
    np.testing.assert_array_equal(method.last_charges(), frame["atoms"]["charge"])
    assert method.last_energy() == frame.meta["energy"]
    assert np.isfinite(method.last_solvation_energy())
    with pytest.raises(ValueError, match="fitted"):
        method.set_solvation(atv.semiempirical.GBSA(78.4, {1: 1.2}, 0.002))
    with pytest.raises(ValueError, match="solvent"):
        method.set_solvation(atv.semiempirical.GBSA("dmf"))
    assert method.solvation.solvent == "water"
    saved = method.solvation
    method.set_solvation(atv.semiempirical.ALPB("water"))
    assert isinstance(method.solvation, atv.semiempirical.ALPB)
    assert saved.solvent == "water"
    assert np.isnan(method.last_energy())
    method.set_solvation(atv.semiempirical.GBSA("acetone"))
    assert method.calc_energy(frame).converged
    method.set_solvation(None)
    assert method.solvation is None
    assert np.isnan(method.last_solvation_energy())
    lattice = atv.semiempirical.GFN1(boundary=atv.semiempirical.DftbBoundary.lattice)
    with pytest.raises(ValueError, match="cluster"):
        lattice.set_solvation(atv.semiempirical.GBSA("water"))


def test_gfn1_alpb():
    frame = _make_h2_frame(0.78)
    method = atv.semiempirical.GFN1(electronic_temperature=300)
    assert method.solvation is None
    method.set_solvation(atv.semiempirical.ALPB("water"))
    assert method.solvation.solvent == "water"
    forces = method.calc_forces(frame)
    assert forces.shape == (2, 3)
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))
    np.testing.assert_array_equal(method.last_charges(), frame["atoms"]["charge"])
    assert np.isfinite(method.last_solvation_energy())
    with pytest.raises(ValueError, match="solvent"):
        atv.semiempirical.ALPB("missing")
    method.set_solvation(None)
    assert np.isnan(method.last_solvation_energy())
    assert np.isnan(method.last_energy())
    assert method.calc_energy(frame).converged


@needs("ATV_BUILD_MD")
def test_gfn1_alpb_md_keeps_basis_order():
    frame = _make_water_frame(np.array([[0, 0, -0.1], [0.96, 0, 0.1], [-0.24, 0.93, 0.1]]), 20.0)
    frame.meta["units_style"] = "metal"
    for axis in "xyz":
        frame["atoms"]["v" + axis] = np.zeros(3)
    method = atv.semiempirical.GFN1()
    method.set_solvation(atv.semiempirical.ALPB("water"))
    sim = atv.md.MD(units="metal")
    sim.set_integrator(atv.md.integrator.VelocityVerlet(0.0001))
    sim.set_neighbor(atv.neighbor.NeighborList(3.0, 0.5))
    sim.set_evaluator(method)
    sim.run(frame, 1)
    assert np.isfinite(method.last_solvation_energy())
    np.testing.assert_array_equal(frame["atoms"]["atomic_number"], [8, 1, 1])


def test_gfn1_unsupported_species():
    frame = _gfn_frame([15, 16, 35], np.arange(9, dtype=float).reshape(-1, 3))
    with pytest.raises(RuntimeError, match="unsupported element Z=35"):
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
    assert method.last_bond_orders().shape == (0, 0)
    assert method.last_orbital_energies().size == method.last_occupations().size == method.last_charges().size == 0
    assert np.isnan(method.last_homo_lumo_gap())
    assert np.isnan(method.last_energy()) and np.isnan(method.last_internal_energy())
    assert method.last_electron_count() == method.last_entropy() == 0
    assert method.last_scc_iterations() == method.last_scc_residual() == 0


def test_gfn1_electric_field():
    method = atv.semiempirical.GFN1()
    frame = _make_h2_frame(0.74)
    np.testing.assert_array_equal(method.electric_field, (0, 0, 0))
    field = (0.0, 0.0, 0.002)
    method.set_electric_field(field)
    forces = method.calc_forces(frame)
    assert forces.shape == (2, 3)
    for key, column in zip(("fx", "fy", "fz"), forces.T, strict=True):
        np.testing.assert_array_equal(frame["atoms"][key], column)
    np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
    energy = method.last_energy()
    assert frame.meta["energy"] == energy
    with pytest.raises(ValueError, match="finite"):
        method.set_electric_field((0, np.nan, 0))
    with pytest.raises(TypeError):
        method.set_electric_field((0, 0))
    np.testing.assert_array_equal(method.electric_field, field)
    method.set_electric_field(field)
    assert method.last_energy() == energy
    method.set_electric_field((0, 0, 0))
    _assert_gfn1_empty(method)
    method.calc_energy(frame)
    assert method.last_energy() != energy


def test_gfn1_orbital_retry():
    method = atv.semiempirical.GFN1(electronic_temperature=10000)
    _assert_gfn1_empty(method)
    frame = _make_ch4_frame()
    method.calc_forces(frame)
    saved = method.last_orbital_energies()
    energy = frame.meta["energy"]
    columns = {name: frame["atoms"][name].copy() for name in ("charge", "fx", "fy", "fz")}
    frame["atoms"]["atomic_number"] = np.array([35, 1, 1, 1, 1], dtype=np.uint32)
    with pytest.raises(RuntimeError, match="unsupported element Z=35"):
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


def test_gfn2_cpcmx():
    model = atv.semiempirical.CPCMX("water")
    assert model.solvent == "water"
    method = atv.semiempirical.GFN2()
    frame = _make_water_frame(_GFN2_WATER, _BOX_FORCE)
    method.set_solvation(model)
    assert isinstance(method.solvation, atv.semiempirical.CPCMX)
    result = method.calc_energy(frame)
    assert result.converged
    assert result.energy_ha * 27.211386245988 == pytest.approx(frame.meta["energy"])
    assert method.last_gas_energy() + method.last_solvation_energy() == pytest.approx(method.last_energy())
    assert math.isfinite(method.last_screened_energy())
    np.testing.assert_array_equal(method.last_charges(), frame["atoms"]["charge"])
    with pytest.raises(ValueError, match="CPCM-X"):
        method.calc_forces(frame)
    assert math.isnan(method.last_gas_energy())
    method.set_solvation(None)
    assert method.calc_forces(frame).shape == (3, 3)
    with pytest.raises(ValueError, match="solvent"):
        atv.semiempirical.CPCMX("unavailable")


def test_gfn2_switch_solvation_model():
    frame = _make_h2_frame(0.78)
    method = atv.semiempirical.GFN2()
    method.set_solvation(atv.semiempirical.CPCMX("water"))
    assert method.calc_energy(frame).converged
    method.set_solvation(atv.semiempirical.ALPB("water"))
    assert isinstance(method.solvation, atv.semiempirical.ALPB)
    assert math.isnan(method.last_solvation_energy())
    assert method.calc_forces(frame).shape == (2, 3)
    assert math.isnan(method.last_gas_energy())
    assert math.isnan(method.last_screened_energy())
    method.set_solvation(atv.semiempirical.CPCMX("water"))
    with pytest.raises(ValueError, match="CPCM-X"):
        method.calc_forces(frame)


@pytest.mark.parametrize("style, scale", [("electronic", 1.0), ("metal", 1.602176634e6)])
def test_gfn1_periodic_stress(style, scale):
    frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), 6.0)
    frame.meta["units_style"] = style
    method = atv.semiempirical.GFN1(boundary=atv.semiempirical.DftbBoundary.lattice)
    stress = np.asarray(method.calc_stress(frame))
    assert stress.shape == (6,)
    assert np.isfinite(stress).all()
    # 1 eV/Å³ = 1.602176634e6 bar. The Frame stores an extensive virial in eV.
    np.testing.assert_allclose(stress / scale, np.asarray(frame.meta["stress"]) / 6.0**3, atol=1e-12)
    assert method.last_energy() == frame.meta["energy"]
    np.testing.assert_array_equal(method.last_charges(), frame["atoms"]["charge"])
    with pytest.raises(ValueError, match="lattice"):
        atv.semiempirical.GFN1().calc_stress(frame)


def test_gfn1_periodic_frame():
    frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), 6.0)
    lattice = atv.semiempirical.DftbBoundary.lattice
    method = atv.semiempirical.GFN1(boundary=lattice)
    assert method.boundary == lattice
    forces = method.calc_forces(frame)
    assert forces.shape == (3, 3)
    assert np.isfinite(forces).all()
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"]))
    np.testing.assert_array_equal(method.last_charges(), frame["atoms"]["charge"])
    assert method.last_energy() == frame.meta["energy"]
    method.calc_energy(frame)
    assert np.isfinite(method.last_energy())
    with pytest.raises(ValueError, match="neutral"):
        atv.semiempirical.GFN1(charge=1, boundary=lattice)
    with pytest.raises(ValueError, match="lattice"):
        atv.semiempirical.GFN1(boundary=lattice, device="cuda")
    driver = atv.Evaluate(units="nano")
    driver.set_neighbor(atv.neighbor.NeighborList(2.7, 0.0)).set_evaluator(method)
    driver.run(frame)
    virial = np.array(frame.meta["stress"])
    stress = method.calc_stress(frame)
    np.testing.assert_allclose(virial / 6.0**3, stress, atol=1e-12)
    np.testing.assert_allclose(np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"]), forces, atol=1e-10)
    driver = atv.Evaluate(units="nano")
    driver.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3)).set_evaluator(method)
    with pytest.raises(RuntimeError, match=r"cutoff|50 Bohr"):
        driver.run(frame)
