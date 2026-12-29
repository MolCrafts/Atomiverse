"""Isolated dynamics conserve energy and momentum. Rigid rotation preserves geometry.

One row for each kind of dynamics. Whether the forces of a method fit its
energy is the business of ``test_force.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import atomiverse as atv
import molpy
import numpy as np
from catalog import ROTATIONS, Case, UnrestrictedImpulse, cases, dftb2
from systems import argon, rigid_waters, three_atoms, water

KB = 8.617333262e-5  # [eV/K]


def _with_velocities(system, temperature):
    """A Maxwell draw without net momentum [Å/ps]."""
    frame = replace(system, units="metal").frame()
    atoms = frame["atoms"]
    mass = np.asarray(atoms["mass"])[:, None]
    speed = np.sqrt(KB * temperature / (mass * 1.0364269e-4))  # amu Å²/ps² in eV
    v = np.random.default_rng(11).normal(size=(len(mass), 3)) * speed
    v -= (mass * v).sum(axis=0) / mass.sum()
    for k, column in zip("xyz", v.T, strict=True):
        atoms.insert("v" + k, column.copy())
    return frame


def _md(dt, *terms, cutoff=None):
    driver = atv.md.MD(units="metal")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(dt))
    driver.enable_profiling("off")
    if cutoff:
        driver.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.5))
    for term in terms:
        driver.set_evaluator(term)
    return driver


def _classical(dt):
    return _md(dt, atv.potentials.pair.LJCut(0.0104, 3.4, 8.5), cutoff=8.5)


def _adaptive(dt):
    return _classical(dt).set_adaptive_timestep(5.0 * dt, tmax=dt)


def _electronic(dt):
    return _md(dt, dftb2("cluster"))


def _constrained(dt):
    oxygen = atv.potentials.pair.LJCut(
        [atv.potentials.pair.LJTypeCoeff(8, 8, 0.0066, 3.15)], 6.0
    )  # hydrogen has no site
    driver = _md(dt, oxygen, cutoff=6.0)
    rigid = atv.md.FixRattle(dt, tolerance=1e-12)
    rigid.constrain_bond(1, 0.9572)
    rigid.constrain_angle(1, np.deg2rad(104.52))
    driver.set_observer(rigid)
    return driver


def _multiple_steps(dt):
    """Four steps of the bonds and the angles in one of the pairs."""
    oxygen = atv.potentials.pair.LJCut([atv.potentials.pair.LJTypeCoeff(8, 8, 0.0066, 3.15)], 6.0)
    bond, angle = (
        atv.potentials.bond.Harmonic([0.0, 22.965], [0.0, 0.9572]),
        atv.potentials.angle.Harmonic([0.0, 1.476], [0.0, 1.8242]),
    )
    return _md(dt, oxygen, bond, angle, cutoff=6.0).set_respa([4], {"bond": 1, "angle": 1, "pair": 2})


@dataclass(frozen=True)
class Dynamics(Case):
    name: str
    frame: Callable[[], molpy.Frame]
    driver: Callable[[float], atv.md.MD]
    dt: float  # [ps]
    steps: int
    bound: float  # energy error per atom at dt [eV]
    needs: tuple[str, ...] = ("ATV_BUILD_MD",)


@dataclass(frozen=True)
class Bath(Case):
    name: str
    thermostat: Callable[[], object]
    needs: tuple[str, ...] = ("ATV_BUILD_MD", "ATV_BUILD_POTENTIALS", "ATV_BUILD_NEIGHBOR")


ROWS = [
    Dynamics("adaptive-timestep", lambda: _with_velocities(argon(), 94.4), _adaptive, 0.010, 400, 1e-4),
    Bath("berendsen", lambda: atv.md.thermostat.Berendsen(2.0, 0.02, 0.002, T_stop=0.25)),
    Bath("temp-rescale", lambda: atv.md.thermostat.TempRescale(2, 2.0, 0.25, 0.01, 0.5)),
    Dynamics("force-field", lambda: _with_velocities(argon(), 94.4), _classical, 0.010, 400, 1e-4),
    Dynamics(
        "electronic-structure",
        lambda: _with_velocities(water(), 300),
        _electronic,
        0.0004,
        400,
        1e-3,
        ("ATV_BUILD_MD", "ATV_BUILD_SEMIEMPIRICAL"),
    ),
    Dynamics("multiple-steps", lambda: _with_velocities(rigid_waters(), 300), _multiple_steps, 0.002, 500, 5e-4),
    Dynamics("constraints", lambda: _with_velocities(rigid_waters(), 300), _constrained, 0.002, 500, 1e-4),
]


def _run(row, dt, steps, samples=20):
    frame, driver = row.frame(), row.driver(dt)
    energies, momenta, intervals = [], [], []
    for count in [0] + [steps // samples] * samples:
        driver.run(frame, count)
        if row.driver is _adaptive:
            intervals.append(driver.timestep)
        atoms = frame["atoms"]
        mass = np.asarray(atoms["mass"])
        v = np.column_stack([atoms["v" + k] for k in "xyz"])
        energies.append(frame.meta["energy"] + 0.5 * 1.0364269e-4 * np.sum(mass[:, None] * v**2))
        momenta.append(abs(mass @ v).max() / np.sum(mass[:, None] * abs(v)))
    if row.driver is _adaptive:
        assert 0 < min(intervals) < max(intervals) <= dt
    return np.array(energies) - energies[0], max(momenta)


@cases("row", (row for row in ROWS if isinstance(row, Dynamics)))
def test_energy_and_momentum_are_conserved(row, check):
    coarse, momentum = _run(row, row.dt, row.steps)
    fine, _ = _run(row, row.dt / 2, 2 * row.steps)
    n = len(row.frame()["atoms"]["mass"])
    check("momentum", momentum, 1e-9, "1")
    check("energy_per_atom", abs(coarse) / n, row.bound, "eV")
    # Velocity Verlet is of second order: half the step, a quarter of the error.
    check("error_at_half_the_step", abs(fine).max() / abs(coarse).max(), 0.4, "1")
    # and symplectic: the error swings, it does not grow.
    check("error_growth", abs(coarse[11:]).max() / abs(coarse[1:11]).max(), 3, "1")


@cases("row", (row for row in ROWS if isinstance(row, Bath)))
def test_constrained_bath_work(row, check):
    """Translation of a rigid pair and a free atom exchanges only heat with the bath."""
    system = replace(
        three_atoms(),
        xyz=np.array([[2.0, 2.0, 2.0], [3.0, 2.0, 2.0], [8.0, 2.0, 2.0]]),
        topology={"bonds": np.array([[0, 1]])},
    )
    frame = system.frame()
    frame["atoms"].insert("vy", np.array([0.1, 0.1, -0.2]))
    dt = 0.002
    driver = atv.md.MD(units="lj")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(dt))
    driver.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    driver.set_evaluator(atv.potentials.pair.LJCut(0.0, 1.0, 2.5))
    constraint = atv.md.FixRattle(dt, tolerance=1e-12)
    constraint.constrain_bond(1, 1.0)
    driver.set_observer(constraint)
    driver.set_thermostat(row.thermostat())
    driver.set_run_span(0, 24)
    totals, heat, published, bonds, momentum = [], [], [], [], []
    for count in (0, 1, 4, 7, 3, 9):
        driver.run(frame, count)
        atoms = frame["atoms"]
        order = np.argsort(atoms["tag"])
        xyz = np.column_stack([atoms[k] for k in "xyz"])[order]
        v = np.column_stack([atoms["v" + k] for k in "xyz"])
        mass = np.asarray(atoms["mass"])
        heat.append(frame.meta["thermostat_energy"])
        totals.append(0.5 * np.sum(mass[:, None] * v**2) + heat[-1])
        published.append(frame.meta["conserved"])
        bonds.append(np.linalg.norm(xyz[1] - xyz[0]))
        momentum.append(mass @ v)
    check("bond_length_error", abs(np.array(bonds) - 1), 1e-12, "sigma")
    check("momentum", np.abs(momentum), 1e-12, "lj")
    check("missing_heat_exchange", float(np.ptp(heat) == 0), 0, "1")
    check("relative_energy_drift", abs(np.array(totals) - totals[0]) / totals[0], 1e-13, "1")
    check("published_energy_error", abs(np.array(published) - totals) / totals[0], 1e-13, "1")


@cases("row", ROTATIONS)
def test_rotation_preserves_rigid_geometry(row, check):
    """A driven rotor preserves distances and axial projections through a turn."""
    system = replace(
        three_atoms(),
        cell=10 * np.eye(3),
        xyz=np.array([[9.8, 5, 6.2], [0.3, 6.3, 5], [0.5, 5, 4.9]]),
        types=np.ones(3, dtype=np.uint64),
        columns={key: np.array([-int(key == "ix"), 0, 0], dtype=np.int32) for key in ("ix", "iy", "iz")},
    )
    dt = row.period / 80
    axis = row.axis / np.linalg.norm(row.axis)
    omega = 2 * np.pi * axis / row.period
    initial = system.xyz + system.columns["ix"][:, None] * system.cell[:, 0] - row.point
    distances = np.linalg.norm(initial - np.roll(initial, 1, axis=0), axis=1)
    endpoints = []
    for chunks in ((1, 16, 37, 26), (80,)):
        frame = system.frame()
        driver = atv.md.MD(units="lj")
        driver.set_integrator(atv.md.integrator.VelocityVerlet(dt))
        driver.set_neighbor(atv.neighbor.NeighborList(2.5, 0.1))
        driver.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5))
        driver.set_observer(atv.md.FixMove(row.point, row.axis, row.period, 1, dt))
        for steps in chunks:
            driver.run(frame, steps)
            atoms = frame["atoms"]
            order = np.argsort(atoms["tag"])
            xyz, images, v = (np.column_stack([atoms[prefix + k] for k in "xyz"])[order] for prefix in ("", "i", "v"))
            r = xyz + images @ system.cell.T - row.point
            current = np.linalg.norm(r - np.roll(r, 1, axis=0), axis=1)
            check("rigid_distances", abs(current - distances), 1e-12, "sigma")
            check("axis_projection", abs((r - initial) @ axis), 1e-12, "sigma")
            check("tangential_velocity", abs(v - np.cross(omega, r)), 1e-12, "lj")
        check("full_turn", abs(r - initial), 1e-12, "sigma")
        endpoints.append((r, v))
    check("split_position", abs(endpoints[0][0] - endpoints[1][0]), 1e-12, "sigma")
    check("split_velocity", abs(endpoints[0][1] - endpoints[1][1]), 1e-12, "lj")


@cases("row", [UnrestrictedImpulse()])
def test_spin_populations_are_conserved(row, check):
    samples = row.samples()
    populations = np.array([s.spin_electrons for s in samples])
    check("spin_populations", abs(populations - populations[0]), 1e-9, "electrons")
    check("spin_projectors", [s.idempotency for s in samples], 1e-9, "1")
    check("hermiticity", [s.hermiticity for s in samples], 1e-11, "1")
