"""IPEA force preparation and full-step Frame continuation in MD."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs

pytestmark = needs("ATV_BUILD_MD", "ATV_BUILD_SEMIEMPIRICAL")


@pytest.fixture
def water():
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
    atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
    atoms.insert("x", np.array([5.0, 5.96, 4.76]))
    atoms.insert("y", np.array([5.0, 5.0, 5.93]))
    atoms.insert("z", np.full(3, 5.0))
    frame["atoms"] = atoms
    method = atv.semiempirical.IPEA()
    driver = atv.md.MD(units="metal")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(1e-4))
    driver.set_neighbor(atv.neighbor.NeighborList(3.0, 0.3))
    driver.set_evaluator(method)
    return frame, method, driver


def test_run_uses_ipea_force_and_full_step_velocity(water):
    frame, method, driver = water
    x = np.array(frame["atoms"]["x"])
    driver.run(frame, 0)
    np.testing.assert_array_equal(frame["atoms"]["x"], x)
    assert abs(frame["atoms"]["fx"][1]) > 0
    driver.run(frame, 1)
    v = np.array(frame["atoms"]["vx"])
    assert abs(v[1]) > 0
    driver.run(frame, 1)
    np.testing.assert_allclose(frame["atoms"]["x"], x + 2e-4 * v, atol=1e-12, rtol=0)
    assert 0 <= method.last_scc_residual() < method.tol


@pytest.mark.parametrize("completed", [0, 1])
def test_run_rejects_unconverged_ipea_force(water, completed):
    frame, method, driver = water
    if completed:
        driver.run(frame, completed)
    method.set_max_iter(1)
    with pytest.raises(RuntimeError, match="IPEA: SCC did not converge"):
        driver.run(frame, completed)
