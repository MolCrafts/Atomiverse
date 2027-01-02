"""GFN1-xTB periodic frames and stress."""

from __future__ import annotations

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _semiempirical import _c2v_water_coords, _make_water_frame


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
