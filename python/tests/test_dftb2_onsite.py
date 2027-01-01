"""Restricted mio-1-1 on-site correction through the public Python API."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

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
    # First two rows of Gfn1Filling.FillRestrictedOnsiteSpectra are water without and with the correction.
    pins = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/dftb2_onsite_fermi.npy")
    off, on = pins[:54].reshape(2, 27)
    frame = molecule(*WATER)
    d = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster, electronic_temperature=20000)
    d.set_convergence(1e-11)
    d.set_max_iter(300)
    for rows, pin in [(None, off), (TABLE, on), (None, off)]:
        d.set_onsite_correction(rows)
        forces = d.calc_forces(frame)
        assert d.last_scc_residual() <= d.tol
        assert frame.meta["energy"] == d.last_energy()
        np.testing.assert_allclose(
            [d.last_energy(), d.last_internal_energy(), d.last_entropy()], pin[:3], atol=1e-5, rtol=0
        )
        np.testing.assert_allclose(d.last_occupations(), pin[3:9], atol=1e-5, rtol=0)
        np.testing.assert_allclose(frame["atoms"]["charge"], pin[9:12], atol=1e-5, rtol=0)
        np.testing.assert_allclose(forces, pin[12:21].reshape(3, 3), atol=1e-4, rtol=0)
        np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"][a] for a in ("fx", "fy", "fz")]))
        assert d.calc_energy(frame).energy_ha * 27.211386245988 == pytest.approx(pin[0], abs=1e-5, rel=0)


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
