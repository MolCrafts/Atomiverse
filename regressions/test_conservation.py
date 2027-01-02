"""Isolated dynamics conserve energy and momentum. Atomic populations conserve charge and spin.

Rigid rotation preserves geometry.

One row for each kind of dynamics. Whether the forces of a method fit its
energy is the business of ``test_force.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import atomiverse as atv
import molpy
import numpy as np
from catalog import ROTATIONS, SLLOD_CONTINUATIONS, AdiabaticPath, HeatFlux, UnrestrictedImpulse, cases
from methods.dftb2 import dftb2
from methods.dftb3 import Dftb3ElectronCount
from methods.nddo import DENSITIES, Am1Spin, NddoElectronCount
from model import Case
from systems import System, argon, hydrogen_cell, rigid_waters, three_atoms, water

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


def _nph(dt):
    driver = atv.md.MD(units="metal")
    driver.set_integrator(atv.md.integrator.NoseHooverNH(0, 0, 1.0, 1.0, dt))
    driver.set_neighbor(atv.neighbor.NeighborList(8.5, 0.5))
    # Keep the force continuous across cutoff crossings for the timestep-order check.
    driver.set_evaluator(atv.potentials.pair.LJSmooth(0.0104, 3.4, 6.8, 8.5, energy_shift=True))
    driver.enable_profiling("off")
    return driver


def _adaptive(dt):
    return _classical(dt).set_adaptive_timestep(5.0 * dt, tmax=dt)


def _electronic(dt):
    return _md(dt, dftb2("cluster"), cutoff=3.0)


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


class Dftb2ElectronCount(Case):
    name = "dftb2-electron-count"
    needs = ("ATV_BUILD_SEMIEMPIRICAL",)


class LowdinEcp(Case):
    name = "lowdin-ecp"
    needs = ("ATV_BUILD_HF",)


class ProjectedSolid(Case):
    name = "mass-projection"
    needs = ("ATV_BUILD_MD", "ATV_BUILD_FEM", "ATV_BUILD_POTENTIALS")


class VoronoiTessellation(Case):
    name = "voronoi-volume"
    needs = ("ATV_BUILD_MD",)


class DrivenNph(Case):
    name = "nph-bath"
    needs = ("ATV_BUILD_MD", "ATV_BUILD_POTENTIALS", "ATV_BUILD_NEIGHBOR")


ROWS = [
    AdiabaticPath(),
    Dftb2ElectronCount(),
    Dftb3ElectronCount(),
    LowdinEcp(),
    NddoElectronCount("am1-orbitals", "AM1"),
    NddoElectronCount("am1-doublet-orbitals", "AM1", 1, 2),
    NddoElectronCount("am1-triplet-orbitals", "AM1", 0, 3),
    NddoElectronCount("mndo-orbitals", "MNDO"),
    NddoElectronCount("pm3-orbitals", "PM3"),
    NddoElectronCount("rm1-orbitals", "RM1"),
    HeatFlux(),
    Contact("continuum-contact", 0.001),
    ProjectedSolid(),
    VoronoiTessellation(),
    Dynamics("adaptive-timestep", lambda: _with_velocities(argon(), 94.4), _adaptive, 0.010, 400, 1e-4),
    Bath("berendsen", lambda: atv.md.thermostat.Berendsen(2.0, 0.02, 0.002, T_stop=0.25)),
    Bath("temp-rescale", lambda: atv.md.thermostat.TempRescale(2, 2.0, 0.25, 0.01, 0.5)),
    DrivenNph(),
    Dynamics("nph", lambda: _with_velocities(argon(), 94.4), _nph, 0.002, 200, 1e-5),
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
        if row.driver is _nph:
            energies.append(frame.meta["conserved"])
        else:
            energies.append(frame.meta["energy"] + 0.5 * 1.0364269e-4 * np.sum(mass[:, None] * v**2))
        momenta.append(abs(mass @ v).max() / np.sum(mass[:, None] * abs(v)))
    if row.driver is _adaptive:
        assert 0 < min(intervals) < max(intervals) <= dt
    return np.array(energies) - energies[0], max(momenta)


@cases("row", (row for row in ROWS if isinstance(row, Dftb2ElectronCount)))
def test_sampling_preserves_electrons_per_cell(row, check):
    frame = hydrogen_cell().frame()
    method = dftb2("lattice")
    method.calc_energy(frame)
    gamma = method.last_occupations().sum()
    method.set_k_points(atv.semiempirical.MonkhorstPack((3, 1, 1)))
    method.calc_energy(frame)
    check("electrons_per_cell", abs(method.last_electron_count() - gamma), 1e-10, "e")


@cases("row", (row for row in ROWS if isinstance(row, LowdinEcp)))
def test_lowdin_conserves_charge_and_spin_with_replaced_core(row, check):
    frame = System(np.array([79, 1]), np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.524]])).frame()
    method = atv.scf.RHF("def2-SVP", tol=1e-12, max_iter=200)
    method.set_ecp("def2-ECP")
    method.calc_energy(frame)
    assert method.converged()
    method.set_ecp("")
    # Au contributes 19 electrons and H contributes one. Orthogonalization
    # preserves the trace to roundoff and the two spin densities coincide.
    check("valence_electrons", abs(method.electron_count - 20), 0, "electrons")
    check("net_charge", abs(method.lowdin_charge(frame).sum()), 1e-10, "e")
    check("restricted_spin", abs(method.lowdin_spin(frame)), 0, "electrons")


@cases("row", (row for row in ROWS if isinstance(row, Dftb3ElectronCount)))
def test_dftb3_boundary_preserves_valence_electrons(row, check):
    cluster, gamma, weighted = row.counts()
    check("gamma", abs(gamma - cluster), 1e-9, "e")
    check("weighted_mesh", abs(weighted - cluster), 1e-9, "e")


@cases("row", DENSITIES)
def test_nddo_density_conserves_valence_electrons_and_spin(row, check):
    method = getattr(atv.semiempirical, row.method)(charge=row.charge, multiplicity=row.multiplicity)
    method.calc_forces(water().frame())
    result = method.last_result()
    total = result.density_matrix
    electrons = 8 - row.charge
    check("valence_electrons", abs(total.trace() - electrons), 1e-8, "e")
    check("symmetry", abs(total - total.T).max(), 1e-8, "e")
    if row.multiplicity > 1:
        alpha, beta = result.alpha_density_matrix, result.beta_density_matrix
        check("spin_sum", abs(total - (alpha + beta)).max(), 1e-8, "e")
        check("spin_excess", abs(alpha.trace() - beta.trace() - (row.multiplicity - 1)), 1e-8, "e")
        check("alpha_symmetry", abs(alpha - alpha.T).max(), 1e-8, "e")
        check("beta_symmetry", abs(beta - beta.T).max(), 1e-8, "e")


@cases("row", (row for row in ROWS if isinstance(row, LowdinEcp)))
def test_lowdin_conserves_charge_and_spin_with_replaced_core(row, check):
    frame = System(np.array([79, 1]), np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.524]])).frame()
    method = atv.scf.RHF("def2-SVP", tol=1e-12, max_iter=200)
    method.set_ecp("def2-ECP")
    method.calc_energy(frame)
    assert method.converged()
    method.set_ecp("")
    # Au contributes 19 electrons and H contributes one. Orthogonalization
    # preserves the trace to roundoff and the two spin densities coincide.
    check("valence_electrons", abs(method.electron_count - 20), 0, "electrons")
    check("net_charge", abs(method.lowdin_charge(frame).sum()), 1e-10, "e")
    check("restricted_spin", abs(method.lowdin_spin(frame)), 0, "electrons")


@cases("row", (row for row in ROWS if isinstance(row, NddoElectronCount)))
def test_nddo_occupations_conserve_valence_electrons_and_spin(row, check):
    method = getattr(atv.semiempirical, row.method)(charge=row.charge, multiplicity=row.multiplicity)
    result = method.calc_energy(water().frame())
    if row.multiplicity == 1:
        electrons = result.occupations.sum()
    else:
        alpha, beta = result.alpha_occupations.sum(), result.beta_occupations.sum()
        check("spin_excess", abs(alpha - beta - (row.multiplicity - 1)), 1e-10, "e")
        electrons = alpha + beta
    check("valence_electrons", abs(electrons - (6 + 2 - row.charge)), 1e-10, "e")


@cases("row", (row for row in ROWS if isinstance(row, VoronoiTessellation)))
def test_periodic_cells_conserve_box_volume(row, check):
    system = argon(side=5)
    volumes = atv.md.VoronoiVolume().volumes(system.frame())
    check("relative volume error", abs(sum(volumes) / system.volume - 1), 1e-10, "1")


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


@cases("row", (row for row in ROWS if isinstance(row, DrivenNph)))
def test_nph_bath_energy_balance(row, check):
    """In a force-free gas, only the isotropic box and the bath change K."""
    frame = replace(three_atoms(), columns={"mass": np.ones(3), "vx": [0.5, -0.25, -0.25]}).frame()
    dt, tau, target = 0.002, 0.04, 0.8
    driver = atv.md.MD(units="lj")
    driver.set_integrator(atv.md.integrator.NoseHooverNH(0, 0, 0.0001, 0.5, dt))
    driver.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    driver.set_evaluator(atv.potentials.pair.LJCut(0, 1, 2.5))
    driver.set_thermostat(atv.md.thermostat.Berendsen(target, tau, dt))
    driver.run(frame, 0)
    n = len(frame["atoms"]["mass"])
    kinetic, volume = frame.meta["kinetic"], frame.box.volume()
    errors, momentum = [], []
    for _ in range(24):
        driver.run(frame, 1)
        # Two half-scales of velocity give (V_old / V_new)^((1+1/N)/3).
        pre = kinetic * (volume / frame.box.volume()) ** (2 * (1 + 1 / n) / 3)
        expected = pre + dt / tau * (1.5 * (n - 1) * target - pre)
        atoms = frame["atoms"]
        v = np.column_stack([atoms["v" + k] for k in "xyz"])
        kinetic, volume = 0.5 * np.sum(v**2), frame.box.volume()
        errors.append(abs(kinetic - expected))
        momentum.append(v.sum(axis=0))
    check("kinetic_balance", errors, 1e-12, "lj")
    check("momentum", np.abs(momentum), 1e-12, "lj")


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


@cases("row", (row for row in ROWS if isinstance(row, HeatFlux)))
def test_steady_heat_balance(row, check):
    incoming, outgoing = row.powers()
    check("relative_power_imbalance", abs(incoming - outgoing) / abs(incoming), 1e-8, "1")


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


@cases("row", (row for row in ROWS if isinstance(row, ProjectedSolid)))
def test_projected_solid_exchanges_no_net_work(row, check):
    """Four unequal-mass sites on a loaded tetrahedron share three face modes."""
    vertices = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [0, 0, -4]], dtype=float) + 10
    h = np.array([[6, 1, 1], [4, 3, 1], [2, 3, 3], [4, 1, 3]]) / 8
    xyz = np.vstack((h @ vertices[:3], [10.5, 10.5, 11]))
    mass = np.array([1, 2, 1, 1, 0.5])[:, None]
    initial = np.zeros((5, 3))
    initial[0], initial[4] = [0.01, -0.02, 0.03], [0.04, 0.05, -0.08]
    bonds = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [0, 4]])
    system = System(
        np.full(5, 18),
        xyz,
        30 * np.eye(3),
        "lj",
        columns={"mass": mass[:, 0], **{"v" + k: v for k, v in zip("xyz", initial.T, strict=True)}},
        topology={"bonds": bonds},
    )
    drift = []
    for dt, stride in ((0.02, 5), (0.01, 10)):
        frame = system.frame()
        nodes, elements = molpy.Block(), molpy.Block()
        load = np.zeros((4, 3))
        load[1, 2] = 0.04
        for k, axis in enumerate("xyz"):
            nodes[axis] = vertices[:, k].copy()
            nodes["u" + axis] = np.zeros(4)
            nodes["u" + axis + "_load"] = load[:, k].copy()
            nodes["u" + axis + "_held"] = np.array([0, 0, 0, 1], dtype=np.int32)
        elements["nodes"] = np.array([[0, 2, 1, 3]], dtype=np.uint64)
        frame["nodes"], frame["elements"] = nodes, elements
        atv.multiscale.add_surface_ties(frame, [[0, 1, 2]], [4, 1, 3, 2], xyz[[3, 0, 2, 1]])
        solid = atv.multiscale.ElasticSolid(density=1.0, coupling=atv.multiscale.SolidCoupling.MassProjection)
        solid.set_element(atv.finite_element.LinearTetrahedron())
        solid.set_weak_form(atv.finite_element.Elasticity(2.5, 0.25))
        driver = atv.md.MD(units="lj")
        driver.set_integrator(atv.md.integrator.VelocityVerlet(dt))
        driver.enable_profiling("off")
        driver.set_evaluator(atv.potentials.bond.Harmonic([0.0, 0.5], [0.0, 1.0]))
        driver.set_observer(solid)

        energies, gaps, rates, reactions, powers = [], [], [], [], []
        for steps in [0] + [stride] * 10:
            driver.run(frame, steps)
            atoms, nodes = frame["atoms"], frame["nodes"]
            order = np.argsort(atoms["tag"])
            x, v, f = (np.column_stack([atoms[p + k] for k in "xyz"])[order] for p in ("", "v", "f"))
            u, w, g = (np.column_stack([nodes[p + k] for k in "xyz"])[:3] for p in ("u", "v", "f"))
            mismatch = v[:4] - h @ w
            if steps == 0:
                # The unresolved mode has squared mass norm 7/2.
                mode = np.array([1, -0.5, 1, -1])[:, None]
                check("unresolved_mode", abs(mismatch - mode * initial[0] / 3.5), 1e-13, "lj")
                # Initially the bonds and solid are unstrained, each corner has mass V / 4.
                acceleration = (g + load[:3]) / (8 / 3)
                check("initial_acceleration", abs(h.T @ (f[:4] - mass[:4] * (h @ acceleration))), 1e-13, "lj")
            gaps.append(h.T @ (mass[:4] * (x[:4] - xyz[:4] - h @ u)))
            rates.append(h.T @ (mass[:4] * mismatch))
            reactions.append(f.sum(axis=0) + g.sum(axis=0))
            # Internal bond forces sum to zero. Remove their power by adding dV_bond/dt.
            i, j = bonds.T
            r = x[i] - x[j]
            stretch = 1 - 1 / np.linalg.norm(r, axis=1)
            powers.append(np.sum(f * v) + np.sum(g * w) + stretch @ np.sum(r * (v[i] - v[j]), axis=1))
            energies.append(frame.meta["energy"] + 0.5 * np.sum(mass * v**2) + solid.last_kinetic_energy)
        check("position_moment", np.abs(gaps), 1e-12, "lj")
        check("velocity_moment", np.abs(rates), 1e-12, "lj")
        check("reaction_balance", np.abs(reactions), 1e-12, "lj")
        check("interface_power", np.abs(powers), 1e-12, "lj")
        drift.append(np.max(abs(np.array(energies) - energies[0])) / energies[0])
        check("relative_energy_drift", drift[-1], 2 * dt**2, "1")
    check("error_at_half_the_step", drift[1] / drift[0], 0.4, "1")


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


@cases("row", SLLOD_CONTINUATIONS)
def test_sllod_preserves_peculiar_velocity_and_split_state(row, check):
    """Compare split and continuous extension and shear, including shear flips."""
    free = System(
        np.array([1]),
        np.array([[6.0, 2.0, 4.0]]),
        8 * np.eye(3),
        "lj",
        types=np.ones(1, dtype=np.uint32),
        columns={"vx": np.zeros(1), **{"i" + k: np.zeros(1, dtype=np.int32) for k in "xyz"}},
    )
    flows = [(free, direction, 0.5, 0.002, (1, 6)) for direction in (0, 5)]
    dt = 1 / 512
    for rate in (-1, 1):
        tilt = rate * (5 - 16 * dt)
        cell = np.array([[10, tilt, 0], [0, 8, 0], [0, 0, 8]])
        for n in (1, 3):
            xyz = np.array([[4.0, 2, 3], [5.2, 2.1, 3.1], [6, 5, 6]])[:n]
            system = System(
                np.ones(n, dtype=int),
                xyz,
                cell,
                "lj",
                types=np.ones(n, dtype=np.uint32),
                columns={
                    "vx": np.full(n, 0.25),
                    "iy": np.ones(n, dtype=np.int32),
                    "ix": np.zeros(n, dtype=np.int32),
                    "iz": np.zeros(n, dtype=np.int32),
                },
            )
            flows.append((system, 5, rate, dt, (2, 1, 0, 1, 3)))

    for system, direction, rate, dt, split in flows:
        endpoints = []
        for chunks in (split, (7,)):
            frame = system.frame()
            sim = atv.md.MD(device="cpu", units="lj")
            sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
            sim.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5, energy_shift=True))
            sim.set_integrator(atv.md.integrator.NvtSllod(1, 0.1, dt, rate, direction, 3, psllod=row.psllod))
            step = 0
            for count in chunks:
                sim.run(frame, count)
                step += count
                h = np.asarray(frame.box.matrix)
                atoms = frame["atoms"]
                order = np.argsort(atoms["tag"])
                r, v, image, force = (
                    np.column_stack([atoms[p + k] for k in "xyz"])[order] for p in ("", "v", "i", "f")
                )
                unwrapped = r + image @ h.T
                if direction == 5:
                    tilt = system.cell[0, 1]
                    expected = tilt + 8 * rate * dt * step
                    if tilt and step >= 4:
                        expected -= 10 * rate
                    check("engineering_tilt", abs(h[0, 1] - expected), 1e-12, "sigma")
                    if len(r) == 1:
                        cx = system.columns["vx"][0]
                        initial = system.xyz[0] + system.columns["iy"][0] * system.cell[:, 1]
                        trajectory = initial[0] + dt * step * (cx + rate * initial[1])
                        check("free_drift", abs(unwrapped[0, 0] - trajectory), 1e-12, "sigma")
                        check("peculiar_velocity", abs(v[0, 0] - rate * r[0, 1] - cx), 1e-12, "lj")
            state = np.r_[h.ravel(), r.ravel(), unwrapped.ravel(), v.ravel(), image.ravel(), force.ravel()]
            endpoints.append(np.r_[state, frame.meta["energy"]])
        check("split_state", abs(endpoints[0] - endpoints[1]), 1e-12, "lj")


@cases("row", [Am1Spin()])
def test_atomic_spin_sums_to_the_occupation_imbalance(row, check):
    result = row.result()
    assert result.n_alpha + result.n_beta == 7
    excess = result.n_alpha - result.n_beta
    assert excess == 1
    check("spin_excess", abs(result.spin_populations.sum() - excess), 1e-9, "e")
    # The squared overlap of the occupied spaces lies between zero and N_beta.
    spin = excess / 2
    contamination = result.spin_squared - spin * (spin + 1)
    check("spin_bounds", max(-contamination, contamination - result.n_beta, 0.0), 1e-9, "ℏ²")
