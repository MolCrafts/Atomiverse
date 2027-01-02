"""GFN2-xTB single points and electronic results."""

from __future__ import annotations

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _semiempirical import _c2v_water_coords, _gfn_frame, _make_h2_frame, _make_water_frame
from _semiempirical import ch4_frame as ch4_frame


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


@pytest.mark.parametrize("scale", [0.0, 1.0])
def test_gfn2_spin_fermi(scale):
    method = atv.semiempirical.GFN2(charge=1, multiplicity=2, electronic_temperature=10000, spin_scale=scale)
    assert method.spin_scale == scale
    assert method.last_alpha_occupations().size == method.last_beta_occupations().size == 0
    assert method.calc_forces(_make_h2_frame(2.5)).shape == (2, 3)
    assert method.last_alpha_occupations().shape == method.last_beta_occupations().shape == (2,)
    with pytest.raises(ValueError, match="spin_scale"):
        method.set_spin_polarization(float("nan"))
    method.set_spin_polarization(1.0 - scale)
    assert method.last_alpha_occupations().size == method.last_beta_occupations().size == 0
    assert method.calc_forces(_make_h2_frame(2.5)).shape == (2, 3)
    assert method.last_internal_energy() > method.last_energy()
    assert method.last_entropy() > 0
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


def test_gfn2_periodic_thermal_results():
    frame = _make_h2_frame(2.5)
    frame.box = molpy.Box.cube(6.0)
    lattice = atv.semiempirical.DftbBoundary.lattice
    method = atv.semiempirical.GFN2(boundary=lattice, electronic_temperature=3000)
    assert method.electronic_temperature == 3000
    assert method.calc_forces(frame).shape == (2, 3)
    assert len(method.calc_stress(frame)) == 6
    assert method.last_occupations().shape == (2,)
    assert method.last_entropy() > 0
    assert method.last_internal_energy() > method.last_energy() == frame.meta["energy"]
    np.testing.assert_array_equal(method.last_charges(), frame["atoms"]["charge"])
    with pytest.raises(ValueError, match="neutral"):
        atv.semiempirical.GFN2(charge=1, boundary=lattice, electronic_temperature=3000)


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
    frame = _gfn_frame([35, 34], np.array([[0.0, 0.0, 0.0], [2.3, 0.0, 0.0]]))
    with pytest.raises(RuntimeError, match="unsupported element Z=34"):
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


@pytest.mark.parametrize("metal", [3, 11])
def test_gfn2_alkali_hydride(metal):
    frame = _gfn_frame([metal, 1], np.array([[0.0, 0.0, 0.0], [1.8, -0.18, 0.24]]))
    method = atv.semiempirical.GFN2()
    forces = method.calc_forces(frame)
    assert frame.meta["units_style"] == "electronic"
    assert frame.meta["energy"] == method.last_energy()
    np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))

    lattice = atv.semiempirical.GFN2(boundary=atv.semiempirical.DftbBoundary.lattice)
    with pytest.raises(ValueError, match="requires the cluster boundary"):
        lattice.calc_energy(frame)
    for solvent in (atv.semiempirical.ALPB, atv.semiempirical.GBSA, atv.semiempirical.CPCMX):
        method.set_solvation(solvent("water"))
        with pytest.raises(ValueError, match=r"parameters for this element|missing element parameters"):
            method.calc_energy(frame)


def test_gfn2_bromine_iodine_vacuum():
    frame = _gfn_frame([35, 53], np.array([[0.0, 0.0, 0.0], [2.48, 0.08, -0.05]]))
    method = atv.semiempirical.GFN2(electronic_temperature=300)
    forces = method.calc_forces(frame)
    assert method.electronic_temperature == 300
    assert frame.meta["units_style"] == "electronic"
    assert frame.meta["energy"] == method.last_energy()
    np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
    assert forces.shape == (2, 3)
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))
    method.set_solvation(atv.semiempirical.ALPB("water"))
    with pytest.raises(ValueError, match="no solvent parameters"):
        method.calc_forces(frame)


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
