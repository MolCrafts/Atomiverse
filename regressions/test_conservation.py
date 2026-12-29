"""An isolated system keeps its energy and its momentum.

One row for each kind of dynamics. Whether the forces of a method fit its
energy is the business of ``test_force.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import atomiverse as atv
import molpy
import numpy as np
from catalog import AdiabaticPath, Case, cases, dftb2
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
    AdiabaticPath(),
    Dynamics("adaptive-timestep", lambda: _with_velocities(argon(), 94.4), _adaptive, 0.010, 400, 1e-4),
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


@cases("row", (row for row in ROWS if isinstance(row, AdiabaticPath)))
def test_adiabatic_norm_and_reversibility(row, check):
    densities = []
    for steps in (64, 128, 256):
        c = row.propagate(steps)
        check(f"norm_error_{steps}", abs(np.sum(abs(c) ** 2, axis=1) - 1), 1e-10, "1")
        densities.append(np.outer(c[-1], c[-1].conj()))
    reverse = row.propagate(256, reverse=c[-1])
    check("time_reversal", abs(reverse - c[::-1].conj()), 1e-10, "1")
    coarse, fine = np.linalg.norm(np.diff(densities, axis=0), axis=(1, 2))
    check("second_order", abs(coarse / fine - 4), 0.2, "1")
