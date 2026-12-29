"""Isolated dynamics conserves energy and momentum. Density partitions conserve electron count.

One row for each kind of dynamics. Whether the forces of a method fit its
energy is the business of ``test_force.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import atomiverse as atv
import molpy
import numpy as np
from catalog import Case, Hirshfeld, cases, dftb2
from systems import argon, rigid_waters, water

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
class Dynamics(Case):
    name: str
    frame: Callable[[], molpy.Frame]
    driver: Callable[[float], atv.md.MD]
    dt: float  # [ps]
    steps: int
    bound: float  # energy error per atom at dt [eV]
    needs: tuple[str, ...] = ("ATV_BUILD_MD",)


ROWS = [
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
    energies, momenta = [], []
    for count in [0] + [steps // samples] * samples:
        driver.run(frame, count)
        atoms = frame["atoms"]
        mass = np.asarray(atoms["mass"])
        v = np.column_stack([atoms["v" + k] for k in "xyz"])
        energies.append(frame.meta["energy"] + 0.5 * 1.0364269e-4 * np.sum(mass[:, None] * v**2))
        momenta.append(abs(mass @ v).max() / np.sum(mass[:, None] * abs(v)))
    return np.array(energies) - energies[0], max(momenta)


@cases("row", ROWS)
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


@cases("row", [Hirshfeld()])
def test_partition_preserves_sampled_electron_count(row, check):
    molecule = water()
    bohr = 1 / 1.8897261245650618  # Å
    lengths = np.array([4.0, 5.0, 6.0])  # bohr
    rho = np.arange(60, dtype=np.float64).reshape(3, 4, 5) / 400
    q = atv.scf.hirshfeld_charge(molecule.frame(), rho, -0.5 * lengths * bohr, lengths * bohr, row.beta)
    sampled = rho.sum() * np.prod(lengths / rho.shape)
    check("electron_count", abs(molecule.numbers.sum() - q.sum() - sampled), 1e-10, "e")
