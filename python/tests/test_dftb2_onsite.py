"""Molecular and Gamma-cell mio-1-1 on-site corrections through the public Python API."""

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv

se = atv.semiempirical
row = se.DftbOnsiteIntegral
TABLE = [
    row(1, [0], [0]),
    row(6, [0, 0.04973, 0.04973, -0.01203], [0, 0.10512, 0.10512, 0.02643]),
    row(8, [0, 0.08672, 0.08672, -0.00523], [0, 0.14969, 0.14969, 0.03834]),
]

WATER = ([8, 1, 1], [[0, 0, 0], [0.757, 0, 0.586], [-0.742, 0.062, 0.612]])


def molecule(z, xyz):
    atoms = dict(zip("xyz", np.array(xyz, dtype=float).T.copy(), strict=True))
    atoms["atomic_number"] = np.array(z, dtype=np.uint32)
    frame = molpy.Frame({"atoms": atoms})
    frame.box = molpy.Box.cube(20.0)
    frame.meta["units_style"] = "metal"
    return frame


@pytest.fixture
def method():
    model = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
    model.set_convergence(1e-11)
    model.set_max_iter(300)
    return model


def test_calc_forces_writes_frame_and_returns_ev_per_angstrom(method):
    # The same metal-unit water case is pinned in DFTB2.CalcForcesWithOnsiteCorrection.
    frame = molecule(*WATER)
    method.set_onsite_correction(TABLE)
    forces = method.calc_forces(frame)
    assert forces.shape == (3, 3)
    assert frame.meta["energy"] == pytest.approx(-110.21791755150102, abs=1e-5, rel=0)
    assert frame.meta["energy"] == method.last_energy()
    np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"][axis] for axis in ("fx", "fy", "fz")]))


def test_calc_energy_toggle_and_missing_row(method):
    frame = molecule(*WATER)
    method.set_onsite_correction(TABLE)
    assert method.calc_energy(frame).energy_ha * 27.211386245988 == pytest.approx(method.last_energy(), abs=1e-5, rel=0)
    method.set_onsite_correction([TABLE[0]])
    with pytest.raises(ValueError, match="missing on-site"):
        method.calc_energy(frame)
    method.set_onsite_correction(None)
    assert method.onsite_correction is None
    method.calc_energy(frame)
    assert method.last_energy() == pytest.approx(-110.95068912651008, abs=1e-5, rel=0)


def test_thermal_on_site_forces_and_toggle():
    frame = molecule(*WATER)
    d = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster, electronic_temperature=20000)
    d.set_convergence(1e-11)
    d.set_max_iter(300)
    energies = []
    for rows in (None, TABLE, None):
        d.set_onsite_correction(rows)
        forces = d.calc_forces(frame)
        assert d.last_scc_residual() <= d.tol
        assert frame.meta["energy"] == d.last_energy()
        assert d.last_internal_energy() > d.last_energy()
        assert d.last_entropy() > 0
        occupations = d.last_occupations()
        assert occupations.shape == (6,)
        assert np.all((occupations > 0) & (occupations < 2))
        np.testing.assert_array_equal(frame["atoms"]["charge"], d.last_charges())
        assert forces.shape == (3, 3) and np.isfinite(forces).all()
        np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"][a] for a in ("fx", "fy", "fz")]))
        energies.append(d.last_energy())
        result = d.calc_energy(frame)
        assert result.converged
        assert result.energy_ha * 27.211386245988 == pytest.approx(energies[-1], abs=1e-5, rel=0)
    off, on, restored = energies
    assert on != pytest.approx(off, abs=1e-5, rel=0)
    assert restored == pytest.approx(off, abs=1e-5, rel=0)


def test_set_onsite_correction_validates_before_replacement(method):
    method.set_onsite_correction(TABLE)
    with pytest.raises(ValueError, match="on-site"):
        method.set_onsite_correction([TABLE[0]] * 2)
    copy = method.onsite_correction
    copy.clear()
    assert method.onsite_correction[2].uu_ha == TABLE[2].uu_ha
    with pytest.raises(AttributeError):
        method.onsite_correction = None


def test_incompatible_options(method):
    u = [0.0] * 96
    u[8] = 1.0
    method.set_spin(u_eff=u)
    with pytest.raises(ValueError, match="u_eff"):
        method.set_onsite_correction(TABLE)
    method.set_spin()
    method.set_onsite_correction(TABLE)
    with pytest.raises(ValueError, match="u_eff"):
        method.set_spin(u_eff=u)
    with pytest.raises(ValueError, match="stress"):
        method.calc_stress(molecule(*WATER))
    with pytest.raises(ValueError, match="on-site"):
        method.td_casida(molecule(*WATER), 1)


def test_open_shell_onsite_requires_both_tables():
    frame = molecule([7, 8], [[0, 0, 0], [0.4, -0.8, 0.8]])
    model = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster, multiplicity=2)
    nitrogen = row(7, [0, 0.06816, 0.06816, -0.00879], [0, 0.12770, 0.12770, 0.03246])
    model.set_onsite_correction([nitrogen, TABLE[2]])
    with pytest.raises(ValueError, match="spin constants"):
        model.calc_energy(frame)
    model.set_spin(se.kDftbSpinConstantsPbeHa)
    model.set_onsite_correction([nitrogen])
    with pytest.raises(ValueError, match="missing on-site integrals for Z=8"):
        model.calc_forces(frame)
    model.set_onsite_correction([nitrogen, TABLE[2]])
    forces = model.calc_forces(frame)
    assert forces.shape == (2, 3) and np.isfinite(forces).all()
    assert frame.meta["energy"] == model.last_energy()
    assert len(model.last_mulliken_spin()) == 2
    np.testing.assert_array_equal(frame["atoms"]["charge"], model.last_charges())


def test_gamma_onsite_stress_and_mesh_exclusion():
    frame = molecule(*WATER)
    frame.box = molpy.Box.cube(5.1)
    frame.meta["units_style"] = "electronic"
    model = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.lattice)
    mesh = se.MonkhorstPack((3, 1, 1))
    model.set_onsite_correction(TABLE)
    assert model.calc_forces(frame).shape == (3, 3)
    assert frame.meta["energy"] == model.last_energy()
    np.testing.assert_array_equal(frame["atoms"]["charge"], model.last_charges())
    stress = np.asarray(model.calc_stress(frame))
    assert stress.shape == (6,) and np.isfinite(stress).all()
    np.testing.assert_allclose(frame.meta["stress"], stress * 5.1**3)
    with pytest.raises(ValueError, match="Gamma"):
        model.set_k_points(mesh)
    with pytest.raises(ValueError, match="on-site"):
        model.bands([[0, 0, 0]])
    model.set_onsite_correction(None)
    model.set_k_points(mesh)
    with pytest.raises(ValueError, match="Gamma"):
        model.set_onsite_correction(TABLE)


@needs("ATV_BUILD_POTENTIALS")
def test_gamma_onsite_driver_needs_full_image_rows():
    model = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.lattice)
    model.set_onsite_correction(TABLE)
    frame = molecule(*WATER)
    frame.box = molpy.Box.cube(5.1)
    with pytest.raises(RuntimeError, match=r"[Nn]eighbor"):
        atv.Evaluate(units="metal").set_evaluator(model).run(frame)
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(model.neighbor_cutoff, 0.3))
    driver.set_evaluator(model).run(frame)
    assert frame.meta["energy"] == model.last_energy()
    np.testing.assert_array_equal(frame["atoms"]["charge"], model.last_charges())
