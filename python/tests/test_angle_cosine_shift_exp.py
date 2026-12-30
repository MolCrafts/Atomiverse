"""CosineShiftExp coefficient tables and public driver calls."""

import math

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv


@pytest.mark.parametrize("md", [False, pytest.param(True, marks=needs("ATV_BUILD_MD"))])
def test_run_periodic_bend(md):
    # Same three-atom bend as C++ LaunchMatchesSignedShapesAcrossMinimum, row 2.
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(10.0)
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    atoms.insert("x", np.array([9.125, 0.25, 0.125]))
    atoms.insert("y", np.array([0.25, 9.75, 1.0]))
    atoms.insert("z", np.array([1.25, 0.5, 9.875]))
    atoms.insert("mass", np.ones(3))
    atoms.insert("type_id", np.ones(3, dtype=np.uint64))
    frame["atoms"] = atoms
    angles = molpy.Block()
    for field, value in (("atomi", 0), ("atomj", 1), ("atomk", 2), ("type_id", 1)):
        angles.insert(field, np.array([value], dtype=np.uint64))
    frame["angles"] = angles

    driver = (atv.md.MD if md else atv.Evaluate)(device="cpu", units="lj")
    term = atv.potentials.angle.CosineShiftExp(Umin=[0, 5], theta0=[0, math.radians(107)], a=[0, 0.0009])
    driver.set_evaluator(term)
    if md:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(1e-5))
        driver.set_thermo(1, keywords=["pe", "press"])
        driver.run(frame, 0)
    else:
        driver.run(frame)
    forces = np.column_stack([frame["atoms"]["f" + key] for key in "xyz"])
    assert forces.shape == (3, 3)
    assert np.shape(frame.meta["stress"]) == (6,)
    np.testing.assert_allclose(frame.meta["energy_angle"], -4.757487287208062, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["energy"], frame.meta["energy_angle"], rtol=1e-8, atol=0)


def test_constructor_rejects_mismatched_tables():
    with pytest.raises(ValueError, match="equal length"):
        atv.potentials.angle.CosineShiftExp(Umin=[5], theta0=[1, 2], a=[0])


@pytest.mark.parametrize("name", ["Umin", "theta0", "a"])
def test_coefficient_tables_are_read_only(name):
    tables = {"Umin": [5, 3.25], "theta0": [1.8, 2.1], "a": [-4, 0.0]}
    term = atv.potentials.angle.CosineShiftExp(**tables)
    assert getattr(term, name) == tables[name]
    with pytest.raises(AttributeError):
        setattr(term, name, [0, 1])
