"""Public DFTB2 force-slot and Frame continuation contracts."""

import molpy
import numpy as np
import pytest

from _domains import needs


@pytest.fixture
def water():
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
    atoms.insert("mass", np.array([15.9994, 1.00794, 1.00794]))
    atoms.insert("x", np.array([0.0, 0.96, -0.24]))
    atoms.insert("y", np.array([0.0, 0.0, 0.93]))
    atoms.insert("z", np.zeros(3))
    frame["atoms"] = atoms
    return frame


@needs("ATV_BUILD_MD", "ATV_BUILD_SEMIEMPIRICAL")
def test_run_continues_dftb2_from_full_velocity(water):
    import atomiverse as av

    method = av.DFTB2(av.DftbSkSet.mio).predictor(1)
    method.boundary = av.DftbBoundary.cluster
    dt = 1e-4
    driver = av.MD(units="metal")
    driver.set_integrator(av.VelocityVerlet(dt))
    driver.set_evaluator(method)
    initial = np.array(water["atoms"]["x"])
    driver.run(water, 1)
    v = np.array(water["atoms"]["vx"])
    assert abs(v[1]) > 0
    # Full velocity is the mean of the adjacent half-step velocities.
    expected = initial + 2 * dt * v
    driver.run(water, 1)
    np.testing.assert_allclose(water["atoms"]["x"], expected, atol=1e-10, rtol=0)
    assert 0 <= method.last_scc_residual() <= method.scc_tol


@needs("ATV_BUILD_MD", "ATV_BUILD_SEMIEMPIRICAL")
def test_run_rejects_unconverged_initial_dftb2_force(water):
    import atomiverse as av

    method = av.DFTB2(av.DftbSkSet.mio)
    method.boundary = av.DftbBoundary.cluster
    method.max_scc = 1
    driver = av.MD(units="metal")
    driver.set_integrator(av.VelocityVerlet(1e-4))
    driver.set_evaluator(method)
    with pytest.raises(RuntimeError, match="SCC"):
        driver.run(water, 0)
