"""Molecular GBSA through the public SCC evaluator."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv

se = atv.semiempirical


def water():
    atoms = dict(zip("xyz", np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]).T.copy(), strict=True))
    atoms["atomic_number"] = np.array([8, 1, 1], dtype=np.uint32)
    frame = molpy.Frame({"atoms": atoms})
    frame.box = molpy.Box.cube(20.0)
    frame.meta["units_style"] = "metal"
    return frame


@pytest.mark.parametrize("parameters", [se.DftbSkSet.mio, se.DftbSkSet.threeob])
def test_molecular_gbsa(parameters):
    frame = water()
    method = se.DFTB2(parameters, boundary=se.DftbBoundary.cluster)
    method.set_solvation(se.GBSA(78.4, {1: 1.2, 8: 1.52}, surface_tension=0.002))
    assert method.solvation.radii[8] == 1.52
    forces = method.calc_forces(frame)
    assert forces.shape == (3, 3)
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")]))
    np.testing.assert_array_equal(method.last_charges(), frame["atoms"]["charge"])
    assert frame.meta["energy"] == method.last_energy()
    assert method.last_e_gb() < 0 < method.last_e_surface()
    method.set_solvation(None)
    assert method.solvation is None
    method.calc_energy(frame)
    assert method.last_e_surface() == method.last_e_gb() == 0


def test_invalid_cavity():
    method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
    method.set_solvation(se.GBSA(78.4, {8: 1.52}, 0))
    with pytest.raises(ValueError, match="dielectric"):
        method.set_solvation(se.GBSA(float("nan"), {1: 1.2}, 0))
    with pytest.raises(ValueError, match="missing radius"):
        method.calc_energy(water())
    with pytest.raises(ValueError, match="cluster"):
        se.DFTB2(se.DftbSkSet.mio).set_solvation(method.solvation)
