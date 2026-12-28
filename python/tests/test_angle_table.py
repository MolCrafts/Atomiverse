"""Public per-type table binding and repeated local driver calls."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse.driver import Evaluate
from atomiverse.md import MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.potentials.angle import Table


def test_constructor_checks_force_slopes():
    assert atv.potentials.angle.Table is Table
    with pytest.raises(ValueError, match="matching rows"):
        Table([[0, 180]], [[1, 2]], [[0, 0]], 5, fp=[None, None])
    with pytest.raises(ValueError, match="angle type 1 at 180 degrees"):
        Table([[0, 180]] * 2, [[1, 2]] * 2, [[0, 0]] * 2, 5, fp=[None, [0, 1e308]])
    with pytest.raises(ValueError, match="angle type 0 at 0 degrees"):
        Table([[0, 1e-12, 180]], [[1, 2, 3]], [[0, 1e300, 0]], 5)


@pytest.mark.parametrize("driver_type", [Evaluate, MD])
def test_run_reuses_mixed_tables(driver_type):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(20.0)
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    atoms.insert("x", np.array([2.0, 3.0, 3.0, 4.0]))
    atoms.insert("y", np.array([2.0, 2.0, 3.0, 3.0]))
    atoms.insert("z", np.zeros(4))
    atoms.insert("type_id", np.ones(4, dtype=np.uint64))
    atoms.insert("mass", np.ones(4))
    frame["atoms"] = atoms
    angles = molpy.Block()
    for i, key in enumerate(("atomi", "atomj", "atomk")):
        angles.insert(key, np.array([i, i + 1], dtype=np.uint64))
    angles.insert("type_id", np.array([0, 1], dtype=np.uint64))
    frame["angles"] = angles
    driver = driver_type(device="cpu", units="metal")
    driver.set_evaluator(
        Table(
            [[0, 90, 180], [0, 180]],
            [[2, 1, 3], [5, 5]],
            [[0, np.pi / 180, 0], [0, 0]],
            5,
            "spline",
            fp=[[0, 0], None],
        )
    )
    if driver_type is MD:
        driver.set_integrator(VelocityVerlet(0.001))
    for _ in range(2):
        if driver_type is MD:
            driver.run(frame, 0)
        else:
            driver.run(frame)
        assert frame.meta["energy_angle"] == pytest.approx(6)
        np.testing.assert_allclose(frame["atoms"]["fy"], [-1, 1, 0, 0])
