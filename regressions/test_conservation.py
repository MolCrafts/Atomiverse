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
import pytest
from catalog import BATHS, dftb2, needs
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
class Dynamics:
    name: str
    frame: Callable[[], molpy.Frame]
    driver: Callable[[float], atv.md.MD]
    dt: float  # [ps]
    steps: int
    bound: float  # energy error per atom at dt [eV]
    needs: tuple[str, ...] = ()


ROWS = [
    Dynamics("force-field", lambda: _with_velocities(argon(), 94.4), _classical, 0.010, 400, 1e-4),
    Dynamics(
        "electronic-structure",
        lambda: _with_velocities(water(), 300),
        _electronic,
        0.0004,
        400,
        1e-3,
        ("ATV_BUILD_SEMIEMPIRICAL",),
    ),
    Dynamics("multiple-steps", lambda: _with_velocities(rigid_waters(), 300), _multiple_steps, 0.002, 500, 5e-4),
    Dynamics("constraints", lambda: _with_velocities(rigid_waters(), 300), _constrained, 0.002, 500, 1e-4),
]


def _run(row, dt, steps, samples=20):
    frame, driver = row.frame(), row.driver(dt)
    energies, momenta = [], []
    for count in [0] + [steps // samples] * samples:
        driver.run(frame, count)
        atoms = frame["atoms"]
        mass = np.asarray(atoms["mass"])
        v = np.column_stack([atoms["v" + k] for k in "xyz"])
        energies.append(frame.meta["energy"] + 0.5 * 1.0364269e-4 * np.sum(mass[:, None] * v**2))
        momenta.append(abs(mass @ v).max() / np.sum(mass[:, None] * abs(v)))
    return np.array(energies) - energies[0], max(momenta)


@pytest.mark.parametrize("row", [pytest.param(r, id=r.name, marks=needs("ATV_BUILD_MD", *r.needs)) for r in ROWS])
def test_energy_and_momentum_are_conserved(row):
    coarse, momentum = _run(row, row.dt, row.steps)
    fine, _ = _run(row, row.dt / 2, 2 * row.steps)
    n = len(row.frame()["atoms"]["mass"])
    print(row.name, "error per atom [eV]", abs(coarse).max() / n, abs(fine).max() / n, "momentum", momentum)
    assert momentum < 1e-9
    assert abs(coarse).max() / n < row.bound
    # Velocity Verlet is of second order: half the step, a quarter of the error.
    assert abs(fine).max() < 0.4 * abs(coarse).max()
    # and symplectic: the error swings, it does not grow.
    assert abs(coarse[11:]).max() < 3 * abs(coarse[1:11]).max()


@pytest.mark.parametrize("bath", [pytest.param(bath, id=name, marks=needs("ATV_BUILD_MD")) for name, bath in BATHS])
def test_constrained_bath_work(bath):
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
    driver.set_thermostat(bath())
    driver.set_run_span(0, 24)
    totals, heat = [], []
    for count in (0, 1, 4, 7, 3, 9):
        driver.run(frame, count)
        atoms = frame["atoms"]
        order = np.argsort(atoms["tag"])
        xyz = np.column_stack([atoms[k] for k in "xyz"])[order]
        v = np.column_stack([atoms["v" + k] for k in "xyz"])
        mass = np.asarray(atoms["mass"])
        heat.append(frame.meta["thermostat_energy"])
        totals.append(0.5 * np.sum(mass[:, None] * v**2) + heat[-1])
        assert np.linalg.norm(xyz[1] - xyz[0]) == pytest.approx(1.0, abs=1e-12)
        np.testing.assert_allclose(mass @ v, 0.0, atol=1e-12)
    assert np.ptp(heat) > 0
    np.testing.assert_allclose(totals, totals[0], rtol=1e-13, atol=0)
