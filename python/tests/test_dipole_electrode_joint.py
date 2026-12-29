"""Joint solver lifetime, charge writeback and moving electrodes."""

import gc
import math

import atomiverse as atv
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")
from test_md_electrode_charge import cell as charged_cell
from test_md_electrode_response import cell


def test_run_preserves_joint_diagnostics():
    frame = cell()
    solver = atv.md.DipoleElectrodeJoint(2, [0, 0, 0], 0.2, 32, 1e-18)
    solver.add_electrode(1, 0)
    solver.add_electrode(2, 1)
    sim = atv.md.MD(units="metal").set_integrator(atv.md.integrator.VelocityVerlet(0.001))
    sim.set_observer(solver)
    with pytest.raises(ValueError, match="already attached"):
        atv.md.MD(units="metal").set_observer(solver)
    with pytest.raises(ValueError, match="already has"):
        sim.set_observer(atv.md.ConstPotBO(1))
    sim.run(frame, 0)
    del sim
    gc.collect()
    q = np.asarray(frame["atoms"]["charge"])
    assert q[0] < 0 < q[1]
    assert solver.last_joint_converged
    assert solver.total_charge(1) == q[1]
    assert solver.charging_work == pytest.approx(-q[1])
    assert frame.meta["energy"] == pytest.approx(-q[1] / 2)
    assert solver.neutrality_residual <= 1e-12
    assert not any(solver.last_mu)


def test_set_rebuild_matrix_every_step():
    joint = atv.md.DipoleElectrodeJoint(1.0, [0, 0, 0, 1.0])
    assert joint.rebuild_matrix_every_step is False
    joint.set_rebuild_matrix_every_step(rebuild=True)
    assert joint.rebuild_matrix_every_step is True
    with pytest.raises(AttributeError):
        joint.rebuild_matrix_every_step = False
    joint.set_rebuild_matrix_every_step(False)
    assert joint.rebuild_matrix_every_step is False


def _moving_walls(offset, rebuild=True):
    frame = charged_cell([1, 2, 3], np.zeros(3))
    atoms = frame["atoms"]
    atoms.insert("tag", np.arange(1, 4, dtype=np.int32))
    atoms.insert("z", np.array([18.0, 22.0, 20.0]))
    atoms.insert("vx", np.zeros(3))
    atoms.insert("vy", np.zeros(3))
    atoms.insert("vz", np.array([-1.0, 1.0, 0.0]))

    joint = atv.md.DipoleElectrodeJoint(1.0, [0, 0, 0, 1.0])
    joint.add_electrode(1, offset - 0.5)
    joint.add_electrode(2, offset + 0.5)
    joint.set_convergence(1e-14)
    joint.set_max_iter(100)
    joint.set_electroneutrality(True)
    joint.set_xy_image_range(0)
    joint.set_rebuild_matrix_every_step(rebuild)
    sim = atv.md.MD(units="metal")
    sim.set_integrator(atv.md.integrator.VelocityVerlet(0.25))
    sim.set_neighbor(atv.neighbor.NeighborList(8.0, 0.5))
    sim.set_evaluator(atv.md.FixEfield(0, 0, 0))
    sim.set_observer(joint)
    return frame, sim, joint


@pytest.mark.parametrize("offset", [0.0, 0.5])
def test_run_rebuilds_elastance_for_moving_walls(offset):
    frame, sim, joint = _moving_walls(offset)
    # Neutral Gaussian electrodes at ±r about an isotropic site, eta = alpha = 1.
    # The central field gives mu_z = -2 g q. Substitute into the half-difference
    # of electrode potentials (a - b) q + k g mu_z = 0.5 V (Schur complement).
    k = 14.399645478487882  # eV Å/e²
    a = k * math.sqrt(2 / math.pi)
    for chunk, step in ((0, 0), (1, 1), (1, 2), (2, 4)):
        sim.run(frame, chunk)
        r = 2 + 0.25 * step
        b = k * math.erf(2 * r / math.sqrt(2)) / (2 * r)
        g = 1 / r**2
        schur = a - b - 2 * k * g**2
        assert schur > 0
        q = 0.5 / schur
        atoms = frame["atoms"]
        order = np.argsort(atoms["tag"])
        for axis in "xy":
            np.testing.assert_allclose(np.asarray(atoms[axis])[order], 20, rtol=1e-8, atol=0)
        np.testing.assert_allclose(np.asarray(atoms["z"])[order], [20 - r, 20 + r, 20], rtol=1e-8, atol=0)
        lo, hi, center = np.asarray(atoms["charge"])[order]
        assert [lo, hi] == pytest.approx([-q, q], rel=1e-8, abs=0)
        assert center == pytest.approx(0, abs=1e-12)
        assert [joint.total_charge(i) for i in range(2)] == pytest.approx([-q, q], rel=1e-8, abs=0)
        mu = joint.last_mu
        assert mu[:-1] == pytest.approx([0.0] * 8, abs=1e-12)
        assert mu[-1] == pytest.approx(-2 * g * q, rel=1e-8, abs=0)
        assert joint.last_joint_converged
        assert joint.neutrality_residual == pytest.approx(0, abs=1e-12)
        assert joint.charge_residual == pytest.approx(offset, rel=1e-8, abs=0 if offset else 1e-12)
        assert joint.dipole_residual == pytest.approx(0, abs=1e-12)
        assert abs((a - b) * (hi - lo) / 2 + k * g * mu[-1] - 0.5) < 1e-12
        assert abs(mu[-1] + g * (hi - lo)) < 1e-12

    fresh, uninterrupted, other = _moving_walls(offset)
    uninterrupted.run(fresh, 4)
    for name in ("x", "y", "z", "charge"):
        np.testing.assert_array_equal(fresh["atoms"][name], frame["atoms"][name])
    np.testing.assert_array_equal(other.last_mu, joint.last_mu)


def test_run_frozen_matrix_misses_moving_wall_charge():
    frame, sim, joint = _moving_walls(0.0, rebuild=False)
    sim.run(frame, 1)
    # Same closed form as above at d = 4.5 Å.
    assert joint.total_charge(1) != pytest.approx(0.06977732236832729, rel=1e-8, abs=0)
