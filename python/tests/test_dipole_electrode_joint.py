"""Joint solver lifetime, charge writeback and moving electrodes."""

import gc
import math

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")
from test_md_electrode_charge import cell as charged_cell
from test_md_electrode_response import cell


def test_boundary_reports_the_solver_mode_and_is_read_only():
    joint = atv.md.DipoleElectrodeJoint
    assert joint(1.5, []).boundary is None
    assert joint(1.5, [], 1.4, 5.0, 1e-20).boundary == joint.Boundary.conducting
    slab = joint(1.5, [], 1.4, 5.0, 1e-20, boundary=joint.Boundary.slab)
    assert slab.boundary == joint.Boundary.slab
    with pytest.raises(AttributeError):
        slab.boundary = joint.Boundary.conducting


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


# D. E. Parry, Surf. Sci. 49 (1975) 433 and 54 (1976) 195. Unsplit
# 2π/A [−|z| + Σ exp(−g|z|)cos(G·ρ)/g], subtract erfc(γr)/r for
# plate pairs (γ=η/√2) and plate-ion pairs (γ=η). Square self value
# Z(1/2), Hessian Z(3/2) diag(1/2,1/2,−1), Z(s)=4ζ(s)L(s,χ₄)/12^(2s).
# mpmath 1.4.1, SciPy 1.18.1 and NumPy 2.5.5, planar indices ±64,
# real shifts ±4. Solve the full neutrality KKT system, then differentiate
# its stationary energy by complex step (1e-20 Å). Metal units, no damping.
# Ω, −Ψ·Q, rows of (q, μx, μy, μz), and forces in tag order.
_PIN = (
    -0.2198052921605781,
    -0.04744458917650558,
    [
        [-0.11309956755421637, 0, 0, 0],
        [0.013099567554216426, 0, 0, 0],
        [0.3, 0.002149347083431297, -0.0016182217027727284, 0.0035897983945341865],
        [-0.2, 0.002592604790676654, -0.0019516737490027575, 0.009820629887879673],
    ],
    [
        [-0.00027938737741027607, 0.00021271265916725866, 0.02558433538648525],
        [0.00046899219456809276, -0.00035316722655559274, -0.0009328706094641464],
        [0.011600565962350783, -0.008733043361680395, 0.019904360838471857],
        [-0.0117901707795086, 0.008873497929068733, -0.04455582561549296],
    ],
)


def _slab(*, height=24.0, shift=0.0, reverse=False, beta=1.4, cutoff=5.0, reach=5.0):
    xyz = np.array([[6.0, 6.0, 2.0], [6.0, 6.0, 14.0], [6.0, 6.0, 6.0], [7.2, 5.1, 10.0]])
    n = len(xyz)
    xyz[:, 2] += shift
    images, xyz[:, 2] = np.divmod(xyz[:, 2], height)
    order = np.arange(n)[::-1] if reverse else np.arange(n)
    frame = molpy.Frame()
    atoms = molpy.Block()
    for k, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(k, values[order])
    atoms.insert("tag", (order + 1).astype(np.int32))
    atoms.insert("type_id", (order + 1).astype(np.uint32))
    atoms.insert("mass", np.ones(n))
    atoms.insert("charge", np.array([0.0, 0.0, 0.3, -0.2])[order])
    for k in "xyz":
        atoms.insert("i" + k, images[order].astype(np.int32) if k == "z" else np.zeros(n, dtype=np.int32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.ortho([12.0, 12.0, height])
    atv.units.annotate(frame, "metal")
    joint = atv.md.DipoleElectrodeJoint(
        1.5,
        [0.0, 0.0, 0.0, 0.8, 0.65],
        beta,
        cutoff,
        1e-20,
        boundary=atv.md.DipoleElectrodeJoint.Boundary.slab,
    )
    joint.add_electrode(1, -0.35)
    joint.add_electrode(2, 0.6)
    joint.set_thole(0.0)
    sim = atv.md.MD(units="metal").set_integrator(atv.md.integrator.VelocityVerlet(0.001))
    if reach is not None:
        sim.set_neighbor(atv.neighbor.NeighborList(reach, 0.3))
    sim.set_observer(joint)
    sim.run(frame, 0)
    return frame, joint


@pytest.mark.parametrize(
    "options",
    [
        {"height": 15.0, "shift": 3.0, "reverse": True},
        {"beta": 0.35, "cutoff": 20.0, "reach": 20.0},
    ],
)
def test_run_slab_matches_open_green_function(options):
    energy, work, sites, forces = _PIN
    frame, joint = _slab(**options)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    q = np.asarray(atoms["charge"])[order]
    mu = np.reshape(joint.last_mu, (-1, 3))
    force = np.column_stack([atoms["f" + axis] for axis in "xyz"])[order]
    actual = np.r_[
        frame.meta["energy"],
        joint.charging_work,
        joint.total_charge(0),
        joint.total_charge(1),
        np.column_stack((q, mu)).ravel(),
        force.ravel(),
    ]
    expected = np.r_[energy, work, sites[0][0], sites[1][0], np.ravel(sites), np.ravel(forces)]
    nz = expected != 0
    np.testing.assert_allclose(actual[nz], expected[nz], rtol=1e-8, atol=0)
    np.testing.assert_allclose(actual[~nz], 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(force.sum(axis=0), 0, rtol=0, atol=1e-12)
    assert joint.last_joint_converged and joint.last_joint_iters == 1
    assert joint.neutrality_residual <= 1e-12
    assert joint.charge_residual <= 1e-12
    assert joint.dipole_residual <= 1e-12


def test_run_slab_virial_matches_open_green_function():
    # Same Parry sum and inputs as the pin above. Complex step
    # L -> L (1 + i 1e-20) at fixed planar fractions gives -dΩ/dln L.
    # The three open-axis derivatives are moments of the pinned forces.
    frame, _ = _slab()
    xx, yy, zz, _, xz, yz = frame.meta["stress"]
    assert xx + yy == pytest.approx(-0.000137605484208865, rel=1e-8, abs=0)
    moment = np.array([2.0, 14.0, 6.0, 10.0]) @ _PIN[3]
    np.testing.assert_allclose([xz, yz, zz], moment, rtol=1e-8, atol=0)


@pytest.mark.parametrize("reach", [None, 4.9])
def test_run_slab_requires_list_coverage(reach):
    with pytest.raises(RuntimeError, match=r"(?i)neighbor"):
        _slab(reach=reach)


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


def test_run_rebuilds_elastance_for_moving_walls():
    offset = 0.5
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
        assert joint.charge_residual == pytest.approx(offset, rel=1e-8, abs=0)
        assert joint.dipole_residual == pytest.approx(0, abs=1e-12)
        assert abs((a - b) * (hi - lo) / 2 + k * g * mu[-1] - 0.5) < 1e-12
        assert abs(mu[-1] + g * (hi - lo)) < 1e-12


def test_run_frozen_matrix_misses_moving_wall_charge():
    frame, sim, joint = _moving_walls(0.0, rebuild=False)
    sim.run(frame, 1)
    # Same closed form as above at d = 4.5 Å.
    assert joint.total_charge(1) != pytest.approx(0.06977732236832729, rel=1e-8, abs=0)
