"""Public DFTB2 force-slot and Frame continuation contracts."""

import atomiverse as atv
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
    method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio, boundary=atv.semiempirical.DftbBoundary.cluster)
    method.set_predictor(1)
    dt = 1e-4
    driver = atv.md.MD(units="metal")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(dt))
    driver.set_neighbor(atv.neighbor.NeighborList(2.0, 0.1))
    driver.set_evaluator(method)
    initial = np.array(water["atoms"]["x"])
    driver.run(water, 1)
    v = np.array(water["atoms"]["vx"])
    assert abs(v[1]) > 0
    # Full velocity is the mean of the adjacent half-step velocities.
    expected = initial + 2 * dt * v
    driver.run(water, 1)
    # Neighbor rebuilding wraps the hydrogen at negative x into the cell.
    unwrapped = water["atoms"]["x"] + water.box.lengths[0] * water["atoms"]["ix"]
    np.testing.assert_allclose(unwrapped, expected, atol=1e-10, rtol=0)
    assert 0 <= method.last_scc_residual() <= method.tol


@needs("ATV_BUILD_MD", "ATV_BUILD_SEMIEMPIRICAL")
def test_run_rejects_unconverged_initial_dftb2_force(water):
    method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio, boundary=atv.semiempirical.DftbBoundary.cluster)
    method.set_max_iter(1)
    driver = atv.md.MD(units="metal")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(1e-4))
    driver.set_neighbor(atv.neighbor.NeighborList(2.0, 0.1))
    driver.set_evaluator(method)
    with pytest.raises(RuntimeError, match="SCC"):
        driver.run(water, 0)


@needs("ATV_BUILD_MD", "ATV_BUILD_SEMIEMPIRICAL")
def test_dftb2_external_potential_keeps_input_order_at_neighbor_rebuild(water):
    # The initial spatial sort would put the last H before O.
    water.box = molpy.Box.cube(12.0)
    water["atoms"]["x"] = np.array([6.0, 6.757, 5.258])
    water["atoms"]["y"] = np.array([0.0, 0.0, 0.062])
    water["atoms"]["z"] = np.array([0.0, 0.586, 0.612])
    method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio, boundary=atv.semiempirical.DftbBoundary.cluster)
    method.set_shell_resolved_scc(True)
    method.set_external_potential([0.0, 0.1, -0.05], np.diag([0.1, -0.2, 0.3]))
    forces = method.calc_forces(water).copy()
    energy = method.last_energy()
    charges = method.last_charges().copy()

    driver = atv.md.MD(units="metal")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(1e-4))
    driver.set_neighbor(atv.neighbor.NeighborList(2.0, 0.1))
    driver.set_evaluator(method)
    driver.run(water, 0)

    assert water.meta["energy"] == pytest.approx(energy, abs=1e-10)
    np.testing.assert_allclose(method.last_charges(), charges, rtol=0, atol=1e-10)
    np.testing.assert_allclose(water["atoms"]["charge"], charges, rtol=0, atol=1e-10)
    actual = np.column_stack([water["atoms"]["f" + axis] for axis in "xyz"])
    np.testing.assert_allclose(actual, forces, rtol=0, atol=1e-10)
