"""Molecular dynamics: systems, calls and rows."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import atomiverse as atv
import numpy as np
from model import (
    _FF,
    _PAIRS,
    FORCE,
    SIZE,
    STRESS,
    SYMMETRY,
    Method,
    _exchange_slot,
    _hremd_system,
    _start,
    alchemical_argon,
    classical,
    energy_only,
)
from systems import (
    System,
    argon,
    argon_crystal,
    charged_chain,
    electrode_plates,
    polar_water,
    salt,
    three_atoms,
)


def pressure_series(frame, want):
    """Recover the extensive virial from the initial, stationary argon sample."""
    epsilon = 0.0104
    sim = atv.md.MD(units="metal", device="cpu", dt=0.001)
    sim.set_neighbor(atv.neighbor.NeighborList(8.5, 0.3))
    sim.set_evaluator(atv.potentials.pair.LJCut(epsilon, 3.4, 8.5))
    with TemporaryDirectory() as directory:
        path = Path(directory) / "pressure"
        sim.set_pressure_series(path, 1, epsilon, 0)
        sim.run(frame, 0)
        row = np.loadtxt(path)
    assert row.shape == (14,) and row[0] == 0
    virial = -epsilon * np.prod(row[8:11]) * row[[2, 3, 4, 7, 6, 5]]
    np.testing.assert_allclose(virial, frame.meta["stress"], rtol=1e-12, atol=1e-12)


def _shielded_qeq(frame):
    model = atv.md.QEq(10.0)
    model.set_type(0, 8.5, 17.9978, 1.0503)
    model.set_type(1, 5.32, 14.8732, 1.0206)
    model.run(frame, units="metal")
    return model.qeq_energy


def _abf(frame, want):
    driver = atv.md.MD(units="metal")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
    bias = atv.bias.ABF(atv.bias.DistanceCV(2, 3), 0, 3, 1, 300, 4)
    driver.set_evaluator(bias)
    driver.run(frame, 4)
    assert bias.counts() == [4] and bias.last_bias_force() < 0


def _recenter(frame, want):
    driver = atv.md.MD(units="metal")
    driver.enable_profiling("off")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
    driver.set_neighbor(atv.neighbor.NeighborList(8.5, 1.0))
    driver.set_evaluator(atv.potentials.pair.LJCut(0.0104, 3.4, 8.5))
    driver.set_observer(atv.md.FixRecenter((10.0, 11.0, 12.0)))
    driver.run(frame, 1)


def _charged_slab():
    return System(
        np.array([6, 6, 6, 6, 11, 17]),
        np.array([[1, 2, 2], [4, 2, 2], [1, 2, 6], [4, 2, 6], [1.6, 3.1, 3], [3.2, 1.1, 5]]),
        np.diag([6.0, 6.0, 18.0]),
        "metal",
        types=np.array([1, 1, 2, 2, 3, 3]),
        columns={"charge": [0.0, 0.0, 0.0, 0.0, 0.45, -0.15]},
    )


def _electrode_slab_cg(frame, want, order=0):
    bo = atv.md.ConstPotBO(1.4, 0.5, 10, 1e-20)
    bo.set_solver("cg")
    bo.set_convergence(1e-13)
    bo.add_electrode(1, -0.35)
    bo.add_electrode(2, 0.6, 1.9)
    bo.set_predictor(order)
    _start(frame, atv.md.ChargingWork([1, 2], [-0.35, 0.6]), observers=(bo,), steps=order + 2 if order else 0)
    assert bo.last_used_predictor is (order > 0)


def _spring_self_ramp(frame, want):
    # Keep both the reference positions and the midpoint stiffness fixed under perturbations.
    atoms = frame["atoms"]
    requested = np.column_stack([atoms[axis] for axis in "xyz"])
    for axis, origin in zip("xyz", argon().xyz.T, strict=True):
        atoms[axis][:] = origin + 0.125
        atoms["v" + axis][:] = 0.0
    frame["atoms"] = atoms
    driver = atv.md.MD(units="metal")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
    driver.set_evaluator(atv.md.FixSpringSelf(4.0, ramp=(0.0, 0, 2)))
    driver.run(frame, 1)
    atoms = frame["atoms"]
    for axis, column in zip("xyz", requested.T, strict=True):
        atoms[axis][:] = column
    frame["atoms"] = atoms
    driver.run(frame, 0)


def _smd_couple(frame, want):
    # Numeric components keep the target fixed across all displaced setups.
    _start(frame, atv.md.FixSMD(2.5, 0.4, group_mask=1, couple_mask=2, direction=(2, -0.5, None), r0=0.125))


def _spring_couple(frame, want):
    tags = frame["atoms"]["tag"]
    frame["atoms"].insert("group_mask", (1 + tags % 3).astype(np.uint64))
    _start(frame, atv.md.FixSpringCouple(2.5, 1, 2, (2.0, None, -1.0), r0=0.5))


def _respa_inner_fixes(frame, want):
    sim = atv.md.MD(units="metal")
    sim.set_respa([2, 3], {"bond": 1, "efield": 2})
    sim.set_integrator(atv.md.integrator.VelocityVerlet(0.002))
    sim.set_evaluator(atv.potentials.bond.Harmonic([0.0, 10.0], [1.0, 1.1]))
    sim.set_evaluator(atv.md.FixEfield(0.31, -0.13, 0.23))
    sim.run(frame, 0)


def _spring_tether(frame, want):
    tags = frame["atoms"]["tag"]
    frame["atoms"].insert("group_mask", np.where(tags % 3 == 0, 3, 1).astype(np.uint64))
    _start(frame, atv.md.FixSpringTether(2.0, (1.0, None, 2.0), r0=0.75, group_mask=2))


def _electrode_cg(frame, want, order=0):
    bo = atv.md.ConstPotBO(1.0)
    bo.add_electrode(1, 0)
    bo.add_electrode(2, 1)
    bo.set_solver("cg")
    bo.set_predictor(order)
    _start(frame, atv.md.ChargingWork([1, 2], [0, 1]), observers=(bo,), steps=order + 2 if order else 0)
    assert bo.last_used_predictor is (order > 0)


def _electrode_xy_images(frame, want):
    bo = atv.md.ConstPotBO(0.35)
    bo.set_xy_image_range(2)
    bo.add_electrode(1, -0.5)
    bo.add_electrode(2, 0.5, 0.65)
    _start(frame, atv.md.ChargingWork([1, 2], [-0.5, 0.5]), observers=(bo,))


def _wiggle(axis):
    """Re-evaluate the peak because the MD force sample precedes the remap."""
    cutoff = 8.0  # Between the 7.50 and 8.38 Å shells throughout the cycle.

    def pair():
        return atv.potentials.pair.LJCut(0.0104, 3.4, cutoff)

    def solve(frame, want):
        peak = np.array(frame.box.matrix)
        column = 0 if axis == 0 else 1
        amplitude = 0.01 * peak[column, column]
        peak[0, column] += amplitude
        sim = atv.md.MD(dt=0.001, units="metal")
        sim.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3))
        sim.set_evaluator(pair())
        sim.set_deform("wiggle", axis=axis, amplitude=amplitude, period=0.016)
        sim.run(frame, 4)
        np.testing.assert_allclose(frame.box.matrix, peak, rtol=1e-12, atol=1e-12)
        classical(cutoff, pair)(frame, want)

    return solve


def _fix_move(frame, _want):
    """Driving supplies external work. Only the separated-copy identity applies."""
    velocity = np.array([0.4, -0.2, 0.1])
    dt = 0.005
    atoms = frame["atoms"]
    driven = np.asarray(atoms["type_id"]) == 1
    origin = np.column_stack([atoms[k] for k in "xyz"])[driven]
    cell = np.asarray(frame.box.matrix)
    sim = atv.md.MD(units="lj")
    sim.set_integrator(atv.md.integrator.VelocityVerlet(dt))
    sim.set_neighbor(atv.neighbor.NeighborList(3, 0.001))
    sim.set_evaluator(atv.potentials.pair.LJCut(0.8, 1, 3, energy_shift=True))
    sim.set_observer(atv.md.FixMove(*velocity, type_id=1))
    elapsed = 0
    for count in (1, 3):
        sim.run(frame, count)
        elapsed += count
        atoms = frame["atoms"]
        x, image, v, f = [np.column_stack([atoms[p + k] for k in "xyz"])[driven] for p in ("", "i", "v", "f")]
        np.testing.assert_allclose(x + image @ cell.T, origin + velocity * (elapsed * dt), rtol=0, atol=1e-12)
        np.testing.assert_array_equal(v, np.broadcast_to(velocity, v.shape))
        np.testing.assert_array_equal(f, 0)


# fmt: off
METHODS = [
    Method("remd-slot", _hremd_system, lambda f, w: _exchange_slot(f, w, hamiltonian=False), frozenset({FORCE}), ("ATV_BUILD_MD", "ATV_BUILD_PATH")),
    Method("pressure-series", argon, pressure_series, frozenset({STRESS}), ("ATV_BUILD_MD", *_PAIRS)),
    Method("addforce-virial", lambda: System(
        np.array([18, 18, 18]), np.array([[5., 6., 15.99], [11., 8., 3.], [9., 12., 7.]]),
        cell=np.array([[20., 3., -2.], [0., 18., 1.5], [0., 0., 16.]]), units="metal", types=np.array([1, 1, 2]),
        columns={"ix": np.array([-1, 2, -1], dtype=np.int32), "iy": np.array([2, -1, -2], dtype=np.int32),
                 "iz": np.array([-1, 2, 1], dtype=np.int32)},
    ), classical(None, lambda: atv.md.FixAddForce(0.5, -0.25, 0.125, 1, virial=True)), frozenset({FORCE, STRESS}), ("ATV_BUILD_MD",)),
    Method("recenter", argon, _recenter, frozenset({SYMMETRY}), ("ATV_BUILD_MD", *_PAIRS)),
    Method("qeq-shielded", polar_water, energy_only(_shielded_qeq), frozenset({SYMMETRY, SIZE}), ("ATV_BUILD_MD",)),
    Method("wall-harmonic", argon, classical(None, lambda: atv.md.FixWallHarmonic(0, -1, 0.0, 0.5, 3.0)), frozenset({FORCE, STRESS}), ("ATV_BUILD_MD",), strain="axes"),
    Method("abf", polar_water, _abf, frozenset({SYMMETRY}), ("ATV_BUILD_MD", "ATV_BUILD_PATH")),
    Method("deform-wiggle-edge", argon_crystal, _wiggle(0), frozenset({STRESS}), ("ATV_BUILD_MD", *_PAIRS), strain="axes"),
    Method("deform-wiggle-shear", argon_crystal, _wiggle(5), frozenset({STRESS}), ("ATV_BUILD_MD", *_PAIRS), strain="volume"),
    Method("electrode-slab-aspc", _charged_slab, lambda frame, want: _electrode_slab_cg(frame, want, 2), frozenset({SYMMETRY}), ("ATV_BUILD_MD",)),
    Method("electrode-slab-cg", _charged_slab, _electrode_slab_cg, frozenset({FORCE, SYMMETRY}), ("ATV_BUILD_MD",)),
    Method("spring-couple", salt, _spring_couple, frozenset({FORCE}), ("ATV_BUILD_MD", _FF)),
    Method("spring-self-ramp", argon, _spring_self_ramp, frozenset({FORCE}), ("ATV_BUILD_MD", _FF)),
    Method("smd-couple", alchemical_argon, _smd_couple, frozenset({FORCE}), ("ATV_BUILD_MD",)),
    Method("respa-inner-fixes", lambda: replace(charged_chain(), types=np.array([1, 2, 1, 2, 1])), _respa_inner_fixes, frozenset({FORCE}), ("ATV_BUILD_MD", _FF)),
    Method("spring-tether", salt, _spring_tether, frozenset({FORCE}), ("ATV_BUILD_MD", _FF)),
    Method("fix-move", lambda: replace(three_atoms(), types=np.array([1, 2, 2])), _fix_move, frozenset({SIZE}), ("ATV_BUILD_MD", *_PAIRS)),
    # Outside cutoff at rest, the first drift preserves the displaced coordinates.
    Method("wall-lj93-moving", three_atoms, lambda frame, want: _start(
        frame, atv.md.FixWallLJ93(0, -1, 0, 1, 1, 2.5, ramp=(3, 0, 1)), units="lj", steps=1,
    ), frozenset({FORCE}), ("ATV_BUILD_MD",)),
    Method("wall-region", three_atoms, lambda frame, want: _start(
        frame, atv.md.FixWallRegion((6, 5, 5), 2.5, "in", 1, 1.5),
        atv.md.FixWallRegion((6, 3, 5), 1, "out", 1, 1.5, axis=2), units="lj",
    ), frozenset({FORCE}), ("ATV_BUILD_MD",)),
    Method("electrode-aspc", electrode_plates, lambda frame, want: _electrode_cg(frame, want, 2), frozenset({SYMMETRY}), ("ATV_BUILD_MD",)),
    Method("electrode-cg", electrode_plates, _electrode_cg, frozenset({SYMMETRY}), ("ATV_BUILD_MD",)),
    Method("electrode-xy-images", electrode_plates, _electrode_xy_images, frozenset({SYMMETRY}), ("ATV_BUILD_MD",)),
]
# fmt: on
