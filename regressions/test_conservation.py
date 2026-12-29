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
from catalog import Case, cases, dftb2
from systems import System, argon, rigid_waters, three_atoms, water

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


@dataclass(frozen=True)
class Bath(Case):
    name: str
    thermostat: Callable[[], object]
    needs: tuple[str, ...] = ("ATV_BUILD_MD", "ATV_BUILD_POTENTIALS", "ATV_BUILD_NEIGHBOR")


@dataclass(frozen=True)
class Contact(Case):
    name: str
    dt: float
    needs: tuple[str, ...] = ("ATV_BUILD_MD", "ATV_BUILD_FEM", "ATV_BUILD_POTENTIALS")


ROWS = [
    Contact("continuum-contact", 0.001),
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
    energies, momenta = [], []
    for count in [0] + [steps // samples] * samples:
        driver.run(frame, count)
        atoms = frame["atoms"]
        mass = np.asarray(atoms["mass"])
        v = np.column_stack([atoms["v" + k] for k in "xyz"])
        energies.append(frame.meta["energy"] + 0.5 * 1.0364269e-4 * np.sum(mass[:, None] * v**2))
        momenta.append(abs(mass @ v).max() / np.sum(mass[:, None] * abs(v)))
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


@cases("row", (row for row in ROWS if isinstance(row, Contact)))
def test_atom_and_free_solid_conserve_momentum(row, check):
    """An atom crosses a face seam and leaves the moving pyramid over four MD calls."""
    frame = System(
        np.array([18]),
        np.array([[6.125, 6.0, 9.875]]),
        np.eye(3) * 20,
        "lj",
        columns={"mass": [1.0], "vx": [-1.0], "vz": [0.125]},
    ).frame()
    vertices = np.array([[4, 4, 10], [8, 4, 10], [8, 8, 10], [4, 8, 10], [6, 6, 6]], dtype=float)
    nodes, elements = molpy.Block(), molpy.Block()
    for axis, column in zip("xyz", vertices.T, strict=True):
        nodes[axis] = column.copy()
        nodes["v" + axis] = np.full(5, 0.125 if axis == "z" else 0.0)
        nodes["u" + axis] = np.zeros(5)
        nodes["u" + axis + "_load"] = np.zeros(5)
        nodes["u" + axis + "_held"] = np.zeros(5, dtype=np.int32)
    elements["nodes"] = np.array([[0, 2, 1, 4], [0, 3, 2, 4]], dtype=np.uint64)
    frame["nodes"], frame["elements"] = nodes, elements
    solid = atv.multiscale.ElasticSolid(density=3 / 8)
    solid.set_element(atv.finite_element.LinearTetrahedron())
    solid.set_weak_form(atv.finite_element.Elasticity(2.0, 0.25))
    contact = atv.multiscale.ContinuumContact(stiffness=8.0)
    driver = atv.md.MD(units="lj")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(row.dt))
    driver.set_neighbor(atv.neighbor.NeighborList(2.5, 0.5))
    driver.set_evaluator(atv.potentials.pair.LJCut(0.0, 1.0, 2.5))
    driver.set_observer(solid)
    driver.set_observer(contact)

    # Each tetrahedron contributes (3/8)*(32/3)/4 = 1 to each corner.
    masses = np.array([2, 1, 2, 1, 2])
    for steps in (0, 1, 199, 500):
        driver.run(frame, steps)
        atoms, nodes = frame["atoms"], frame["nodes"]
        momentum = np.array([atoms["v" + k][0] + masses @ nodes["v" + k] for k in "xyz"])
        check(f"momentum_segment_{steps}", abs(momentum - [-1, 0, 9 / 8]), 1e-13, "lj")
        if steps <= 1:
            check(f"wrong_initial_face_{steps}", not (nodes["fz"][1] < 0 and nodes["fz"][3] == 0), 0, "1")
        elif steps == 199:
            check("missed_seam_crossing", not (nodes["fz"][1] == 0 and nodes["fz"][3] < 0), 0, "1")
        else:
            check("release_energy", abs(contact.last_energy), 0, "lj")
            check("release_force", np.abs([nodes["f" + k] for k in "xyz"]), 0, "lj")
