"""Every method that the regressions check, one row each, and what a row is.

A test file states one principle and loops over the rows that claim it. To put
a new method under test, add a row to ``METHODS`` and its name to ``suite.csv``;
no test file changes.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import atomiverse as atv
import molpy
import numpy as np
import pytest
from atomiverse._binding import DOMAINS, _cpp, extension_available, has_domain
from systems import (
    System,
    argon,
    argon_crystal,
    branched_chain,
    chain,
    charged_chain,
    displaced_water_chain,
    electrode_plates,
    hydrogen,
    hydrogen_cell,
    methanoate,
    oxygen_cage,
    phosphine_sulfide,
    point_dipoles,
    polar_water,
    rigid_waters,
    salt,
    salt_film,
    silicon,
    silicon_cell,
    sparse_salt,
    three_atoms,
    tip4p_pair,
    water,
    water_box,
    water_pair,
    water_trimer,
)

FORCE, STRESS, SYMMETRY, SIZE = "force", "stress", "symmetry", "size"
HARTREE = 27.211386245988  # [eV]
_DOMAIN = {flag: module for module, (flag, _) in DOMAINS.items()}
_AREA = {"ATV_BUILD_HF": "scf", "ATV_BUILD_MC": "montecarlo"}  # where the Python module has another name
CASES: set[str] = set()  # every case that a test file registered


class Case:
    """What all rows share: a ``name`` and the ``ATV_BUILD_*`` flags it ``needs``."""

    name: str
    needs: tuple[str, ...]

    @property
    def id(self) -> str:
        """AREA.NAME, where the area is the Python module that the first flag builds."""
        flag = self.needs[0]
        return f"{_AREA.get(flag, flag.removeprefix('ATV_BUILD_').lower())}.{self.name}"


class GpwBerry(Case):
    """The polarization of a translated neutral cell."""

    name = "berry"
    needs = ("ATV_BUILD_GPW",)

    def polarization(self, system):
        frame = system.frame()
        method = _gpw()
        method.build(frame)
        berry = atv.gpw.BerryPolarization()
        berry.set_strings(1, 2)
        berry.set_directions([False, False, True])
        return berry.compute(method, frame)


class Gfn2Multipoles(Case):
    """Molecular moments about the Cartesian origin of a water cation."""

    name = "gfn2-multipoles"
    needs = ("ATV_BUILD_SEMIEMPIRICAL",)

    def moments(self, system):
        method = atv.semiempirical.GFN2(charge=1, multiplicity=2)
        method.set_convergence(2e-9)
        method.calc_energy(system.frame())
        packed = method.last_quadrupole()
        return method.last_dipole(), packed[[[0, 1, 3], [1, 2, 4], [3, 4, 5]]]


class Gfn2Wiberg(Case):
    """Dimensionless bond orders in the two atom indices of the input Frame."""

    name = "gfn2-wiberg"
    needs = ("ATV_BUILD_SEMIEMPIRICAL",)

    def orders(self, system):
        method = atv.semiempirical.GFN2()
        method.set_convergence(2e-9)
        method.calc_energy(system.frame())
        return method.last_bond_orders()


class OrbitalTransfer(Case):
    """Occupied neutral water orbitals in two different AO spaces."""

    name = "ao-cross-overlap"
    needs = ("ATV_BUILD_HF",)
    source = "6-31G"
    target = "def2-SVP"


class Gfn1Wiberg(Case):
    """Thermal bond orders in Frame atom order."""

    name = "gfn1-wiberg"
    needs = ("ATV_BUILD_SEMIEMPIRICAL",)

    def orders(self, system):
        method = atv.semiempirical.GFN1(electronic_temperature=10000)
        method.set_convergence(2e-9)
        method.calc_energy(system.frame())
        return method.last_bond_orders()


class AdiabaticPath(Case):
    """Tully simple avoided crossing at a prescribed speed of 0.02 Bohr per atomic time."""

    name = "adiabatic-propagation"
    needs = ("ATV_BUILD_HF",)
    bohr = 0.529177210903
    atomic_time = 0.6582119569509065 / HARTREE

    def model(self, frame):
        atoms = frame["atoms"]
        x = atoms["x"][0] / self.bohr
        v = atoms["vx"][0] / self.bohr
        a = -0.01 * np.sign(x) * np.expm1(-1.6 * abs(x))
        b = 0.005 * np.exp(-(x**2))
        da, db = 0.016 * np.exp(-1.6 * abs(x)), -2 * x * b
        theta = 0.5 * np.arctan2(b, a)
        s, c = np.sin(theta), np.cos(theta)
        g = v * (a * db - b * da) / (2 * (a**2 + b**2))
        e = HARTREE * np.hypot(a, b)
        return [-e, e], [[0.0, g], [-g, 0.0]], [[-s, c], [c, s]]

    def propagate(self, steps, reverse=None):
        x = np.linspace(-2.0, 2.0, steps + 1)
        speed = 0.02 * self.bohr / self.atomic_time
        initial = [1.0, 0.0]
        if reverse is not None:
            x, speed, initial = x[::-1], -speed, reverse.conj()
        frames = [
            System(np.array([1]), np.array([[r * self.bohr, 0.0, 0.0]]), columns={"vx": [speed]}).frame() for r in x
        ]
        times = np.linspace(0.0, 200 * self.atomic_time, steps + 1)
        return atv.scf.AdiabaticPropagation(self.model, initial).run(frames, times)


class HeatFlux(Case):
    """Power entering a tilted slab and leaving its fixed-temperature end."""

    name = "heat-flux"
    needs = ("ATV_BUILD_FEM",)

    def powers(self):
        fem = atv.finite_element
        frame = molpy.Frame()
        element = fem.LinearHexahedron()
        fem.add_brick_mesh(frame, element, (4, 1, 1), (0, 0, 0), (2, 3, 2))
        nodes = frame["nodes"]
        xyz = np.column_stack([nodes[d] for d in "xyz"])
        axial = xyz[:, 0]
        sink = axial == 0
        tilted = xyz @ np.array([[2, 2, 1], [-2, 1, 2], [1, -2, 2]]) / 3
        for d, values in zip("xyz", tilted.T, strict=True):
            nodes[d] = values.copy()
        nodes["temperature"] = np.where(sink, 300.0, 0.0)
        nodes["temperature_load"] = np.zeros(len(axial))
        nodes["temperature_held"] = sink.astype(np.int32)
        boundary = molpy.Block()
        q, k, area = 12.0, 4.0, 6.0
        boundary["element_row"] = np.array([3], dtype=np.int32)
        boundary["face"] = np.array([1], dtype=np.int32)
        boundary["flux"] = np.array([q])
        frame["heat_flux"] = boundary
        problem = fem.StaticProblem(tol=1e-10)
        problem.set_element(element)
        problem.set_weak_form(fem.Conduction(k))
        problem.set_linear_solver(fem.BandCholesky())
        problem.run(frame)
        temperature = np.asarray(frame["nodes"]["temperature"])
        # The bilinear normal derivative on the sink integrates to the
        # mean of its four corner values times the cross section.
        gradient = (temperature[axial == 0.5].mean() - temperature[sink].mean()) / 0.5
        return q * area, k * area * gradient


class ElasticVibration(Case):
    """Rigid motions of a free elastic mesh."""

    name = "elastic-modes"
    needs = ("ATV_BUILD_FEM",)

    def translation_residual(self):
        fem = atv.finite_element
        element = fem.LinearHexahedron()
        xyz = element.nodes()
        nodes = molpy.Block()
        for axis, coordinate in zip("xyz", xyz.T, strict=True):
            nodes[axis] = coordinate.copy()
            nodes[f"u{axis}"] = np.zeros(len(xyz))
            nodes[f"u{axis}_load"] = np.zeros(len(xyz))
            nodes[f"u{axis}_held"] = np.zeros(len(xyz), dtype=np.int32)
        elements = molpy.Block()
        elements["nodes"] = np.arange(len(xyz), dtype=np.uint64).reshape(1, -1)
        frame = molpy.Frame()
        frame["nodes"] = nodes
        frame["elements"] = elements
        # Density 8 on the unit cube gives unit nodal masses.
        problem = fem.ElasticModes(8)
        problem.set_element(element)
        problem.set_weak_form(fem.Elasticity(10, 0.25))
        omega, modes = problem.run(frame)
        rigid = modes[omega == 0]
        # Unit nodal masses make the rigid modes Euclidean orthonormal.
        shifts = np.tile(np.eye(3), (len(xyz), 1)) / np.sqrt(len(xyz))
        leakage = shifts - rigid.T @ (rigid @ shifts)
        return np.linalg.norm(leakage, axis=0), 1e-10, "1"


class UnrestrictedImpulse(Case):
    """Fixed-nuclei water cation with separate alpha and beta projectors."""

    name = "rt-tdhf-uhf"
    needs = ("ATV_BUILD_HF",)

    def samples(self):
        hf = atv.scf.UHF("STO-3G", 5, 4, charge=1, tol=1e-11, max_iter=500)
        hf.set_init_guess("minao")
        pulse = atv.scf.RTTDHF(hf, 0.02, 400, [0.003, -0.002, 0.004], stride=37)
        return pulse.run(water().frame()).samples


@dataclass(frozen=True)
class Rotation(Case):
    name: str
    point: tuple[float, float, float]
    axis: tuple[float, float, float]
    period: float
    needs: tuple[str, ...] = ("ATV_BUILD_MD", "ATV_BUILD_POTENTIALS", "ATV_BUILD_NEIGHBOR")


ROTATIONS = [Rotation("fix-move-rotate", (0.1, 5, 5), (1, 2, 2), 0.64)]


@dataclass(frozen=True)
class SllodContinuation(Case):
    name: str
    psllod: bool
    needs: tuple[str, ...] = ("ATV_BUILD_MD", "ATV_BUILD_POTENTIALS", "ATV_BUILD_NEIGHBOR")


SLLOD_CONTINUATIONS = [
    SllodContinuation("sllod-continuation", psllod=False),
    SllodContinuation("sllod-psllod", psllod=True),
]


class ConfigTemperatureEquilibrium(Case):
    """Independent canonical trajectories of a smooth Born fluid in reduced units."""

    name = "config-temperature-equilibrium"
    needs = ("ATV_BUILD_MD", "ATV_BUILD_POTENTIALS", "ATV_BUILD_NEIGHBOR")

    def samples(self, seed):
        side, dt = 6, 0.002
        n = side**3
        rng = np.random.default_rng(seed)
        xyz = (np.indices((side,) * 3).reshape(3, -1).T + 0.5) / np.cbrt(0.8)
        xyz += rng.uniform(-0.02, 0.02, (n, 3))
        v = rng.normal(size=(n, 3))
        v -= v.mean(axis=0)
        frame = System(
            np.full(n, 18),
            xyz,
            np.eye(3) * side / np.cbrt(0.8),
            "lj",
            types=np.ones(n),
            columns={"mass": np.ones(n), "vx": v[:, 0], "vy": v[:, 1], "vz": v[:, 2]},
        ).frame()
        r = 2.5
        observer = atv.md.ConfigurationalTemperature(every=10)
        driver = atv.md.MD(units="lj")
        driver.set_integrator(atv.md.integrator.VelocityVerlet(dt))
        driver.set_neighbor(atv.neighbor.NeighborList(r, 0.3))
        # Both radial derivatives vanish at the cutoff, so the trace has no surface term.
        driver.set_evaluator(atv.potentials.pair.Born([1], [1], [2 / (3 * r**6)], [r / 6], [r], [1.0], [r**2 / 4], r))
        driver.set_thermostat(atv.md.thermostat.CSVR(1.0, 0.1, dt, seed + 10000))
        driver.set_observer(observer)
        driver.enable_profiling("off")
        # Equilibrate for 12 thermostat relaxation times plus one step to align
        # each subsequent velocity with the observer's sample at the end of the call.
        driver.run(frame, 601)
        for _ in range(80):
            driver.run(frame, 10)
            assert observer.samples == 1
            assert 0 < observer.laplacian < np.inf
            yield frame, observer


@dataclass(frozen=True)
class State:
    """What a method publishes on the Frame: [eV], [eV/Å], [eV]."""

    energy: float
    forces: np.ndarray | None
    virial: np.ndarray | None  # -dE/d(strain), 3 x 3


@dataclass(frozen=True)
class Method(Case):
    name: str
    system: Callable[[], System]
    solve: Callable[[object, set], tuple[np.ndarray, np.ndarray] | None]  # Centers [Å] and spreads [Å²].
    claims: frozenset
    needs: tuple[str, ...]  # ATV_BUILD_* flags
    noise: float = 1e-9  # reproducibility of the energy under a small change [eV]
    grid: float = 0.0  # what a real-space grid, fixed in space, adds to the errors [eV/Å and eV]
    # Strains that the stress is tested with: "any"; "axes" for a method that accepts orthorhombic cells only;
    # "volume" where only a uniform strain leaves the basis as it is.
    strain: str = "any"
    separation: float = 400.0  # distance between isolated copies in the size check [Å]

    def __call__(self, system: System, *want: str) -> State:
        frame = system.frame()
        self.solve(frame, set(want))
        atoms = frame["atoms"]
        wants_forces = FORCE in want and not isinstance(self.solve, energy_only)
        forces = np.column_stack([atoms["f" + k] for k in "xyz"]) if wants_forces else None
        virial = None
        if STRESS in want:
            xx, yy, zz, xy, xz, yz = frame.meta["stress"]
            virial = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        return State(frame.meta["energy"], forces, virial)


def alchemical_argon() -> System:
    system = argon()
    rows = np.arange(len(system.numbers))
    return replace(
        system,
        columns={
            "group_mask": np.where(rows % 4 < 2, 1, 2).astype(np.uint64),
            "charge": np.where(rows % 2 == 0, 0.1, -0.1),
        },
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


def _relax_free_axes(frame, want):
    # At the free minimum the envelope derivative with respect to a locked
    # coordinate equals its partial derivative. Free starting values drop out.
    frame["atoms"].insert("fixed", np.array([1, 0, 0, 0, 1], dtype=np.int32))
    axes = molpy.Block()
    for key, values in {"tag": [2, 4], "fixed_x": [0, 0], "fixed_y": [1, 0], "fixed_z": [0, 1]}.items():
        axes.insert(key, np.array(values, dtype=np.int32))
    frame["fixed_axes"] = axes
    opt = atv.minimizer.Minimize(device="cpu", units="metal")
    opt.set_optimizer(atv.minimizer.LBFGS(max_ls=40))
    opt.set_evaluator(atv.potentials.bond.Harmonic([0.0, 0.5], [0.0, 0.0]))
    opt.add_criterion(atv.minimizer.ForceConverged(1e-10, 1e-10, 1e-10, 1e-10, 1e-12))
    assert opt.run(frame, 1000).converged


def classical(cutoff: float | None, *terms: Callable[[], object]):
    """Terms of a force field in one ``Evaluate``. ``None``: terms of a molecule in open space, without a pair list."""

    def solve(frame, want):
        driver = atv.Evaluate(units="metal")
        if cutoff is not None:
            driver.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3))
        for term in terms:
            driver.set_evaluator(term())
        driver.run(frame)

    return solve


def _obc(term):
    def solve(frame, want):
        # NoCutoff includes the distant copy in the size-consistency test.
        extent = [np.ptp(frame["atoms"][axis]) for axis in "xyz"]
        classical(float(np.linalg.norm(extent)) + 1.0, term)(frame, want)

    return solve


def _solvation_pair():
    system = polar_water().doubled([2.6, 1.4, 1.9])
    masks = np.repeat(np.array([1, 2], dtype=np.uint64), 3)
    return replace(system, columns={**system.columns, "group_mask": masks})


def _solvation_windows(frame, want):
    (result,) = atv.sampling.solvation_windows(
        atv.neighbor.NeighborList(8, 0.3),
        [[], [(0, frame)], [], []],
        charge_grid=(1, 0.4, 0),
        lj_grid=(1, 0),
        epsilon=0.01,
        sigma=0.8,
        sigma_c=1.2,
        cutoff=8,
        temperature=300,
        units="metal",
    )
    frame.meta["energy"] = result["solvation"]["energy"][1]
    if FORCE in want:
        frame["atoms"] = result["atoms"]


def _martini3_beads():
    system = charged_chain()
    return replace(
        system,
        xyz=(system.xyz * 2.8 - 1.0) % 32,
        cell=np.eye(3) * 32,
        topology={key: system.topology[key] for key in ("bonds", "angles")},
    )


def _martini3(frame, want):
    model = atv.forcefield.compile_martini3(
        frame, pairs={(0, 0): (0.47, 3.39)}, bonds={1: (0.47, 3800)}, angles={1: (139.1, 31.2)}, units="metal"
    )
    driver = atv.Evaluate(units=model.units)
    driver.set_neighbor(atv.neighbor.NeighborList(model.cutoff, 2.75))
    for term in model.evaluators:
        driver.set_evaluator(term)
    driver.run(model.frame)
    frame.meta["energy"] = model.frame.meta["energy"]
    frame["atoms"] = model.frame["atoms"]


def _mbar_reduced(frame, want):
    frame.meta["trajectory_id"] = "chain"
    source, target = (
        atv.Evaluate(units="metal").set_evaluator(atv.potentials.bond.Harmonic([0.0, k], [0.0, 1.53]))
        for k in (10.0, 15.0)
    )
    states = [("a", source, 300), ("b", target, 350)]
    record = next(atv.sampling.reduced_potentials(states, [("a", 0, frame)]))
    if FORCE in want:
        target.run(frame)
    frame.meta["energy"] = record.reduced_potentials[1] * atv.units.from_style("metal").thermal_energy(350)


def _open_salt(frame, want):
    frame.box = molpy.Box(frame.box.matrix, pbc=[False] * 3)
    classical(6.0, lambda: atv.longrange.MultilevelSummation(6.0, (8, 8, 8), order=6))(frame, want)


def _ti_window(frame, want):
    term = atv.potentials.pair.CoulSoft(8, 3, p=2, lambda_=0.68)
    windows = [("water", term.lambda_, 300, [(0, frame)])]
    record = next(atv.sampling.ti_windows(term, atv.neighbor.NeighborList(8, 0.3), windows, units="metal"))
    if FORCE in want:
        classical(8, lambda: term)(frame, want)
    frame.meta["energy"] = record.energy


def _constrained_angle(frame, want):
    driver = atv.minimizer.Minimize(device="cpu", units="metal")
    driver.set_optimizer(atv.minimizer.ProjectedGradient(angle_targets={1: np.pi / 2}))
    driver.add_criterion(atv.minimizer.DistanceConverged(force=1e-10))
    driver.set_evaluator(atv.potentials.bond.Harmonic([0, 2], [0, 1.53]))
    driver.set_evaluator(atv.potentials.angle.Harmonic([0, 1], [0, np.pi / 2 - 0.25]))
    assert driver.run(frame, 500).converged


def minimize(optimizer: Callable[[], object]):
    """Two steps on the open harmonic chain keep the final forces nonzero."""

    def solve(frame, want):
        driver = atv.minimizer.Minimize(device="cpu", units="metal")
        driver.set_optimizer(optimizer())
        driver.set_evaluator(atv.potentials.bond.Harmonic([0.0, 15.0], [0.0, 1.53]))
        result = driver.run(frame, 2)
        assert result.iterations == 2 and not result.converged and "failed" not in result.stop_reason

    return solve


def evaluator(make: Callable[[], object]):
    """A method with its own ``calc_energy``, ``calc_forces`` and ``calc_stress``."""

    def solve(frame, want):
        method = make()
        if hasattr(method, "build"):
            method.build(frame)
        if not want:
            method.calc_energy(frame)
        if FORCE in want:
            method.calc_forces(frame)
        if STRESS in want:
            method.calc_stress(frame)

    return solve


def _embedded_link():
    return System(
        np.ones(3, dtype=int),
        np.array([[4.0, 4.0, 4.0], [5.45, 4.08, 4.0], [8.45, 4.0, 4.0]]),
        units="metal",
        types=np.ones(3, dtype=int),
        columns={"qm": np.array([1, 0, 0], np.uint64), "charge": [0.0, -0.2, 0.25]},
        topology={"bonds": [(0, 1)]},
    )


def _qmmm_opt_electrostatic(frame, _want):
    term = atv.scf.QmmmElectrostatic([], 6, 6)
    term.set_link_scale(0.5)
    term.set_evaluator(rhf_sto3g())
    opt = atv.minimizer.Minimize(units="metal")
    opt.set_optimizer(atv.minimizer.LBFGS())
    opt.set_neighbor(atv.neighbor.NeighborList(6, 0.3))
    opt.set_evaluator(term)
    opt.run(frame, 0)


def rhf_sto3g():
    method = atv.scf.RHF("STO-3G", tol=1e-11, max_iter=200)
    method.set_convergence(1e-11, residual=1e-8)
    method.set_init_guess("hcore")
    return method


def dftb3_d3(method):
    periodic = method.boundary == atv.semiempirical.DftbBoundary.lattice
    method.set_dispersion(atv.semiempirical.DftbD3(periodic=periodic, three_body=True, cutoff=8.0))
    return method


def dftb3_stress():
    se = atv.semiempirical
    method = se.DFTB3(se.DftbSkSet.threeob, boundary=se.DftbBoundary.lattice)
    method.set_hubbard_derivatives(se.k3obHubbardDerivsHa)
    method.set_convergence(1e-10)
    method.set_max_iter(200)
    return method


def dftb3_diagonal():
    method = dftb3()
    method.set_third_order(atv.semiempirical.DftbThirdOrder.diagonal)
    return method


def dftb3_k_stress():
    method = dftb3_stress()
    method.set_k_points(atv.semiempirical.MonkhorstPack((2, 2, 2)))
    return method


def dftb3_kmesh():
    se = atv.semiempirical
    method = se.DFTB3(se.DftbSkSet.threeob, boundary=se.DftbBoundary.lattice)
    method.set_hubbard_derivatives(se.k3obHubbardDerivsHa)
    method.set_k_points(se.MonkhorstPack((3, 1, 1)))
    method.set_convergence(1e-11)
    method.set_max_iter(200)
    return method


def gfn1_field():
    method = atv.semiempirical.GFN1()
    method.set_electric_field((0.001, -0.001, 0.0005))
    return method


def gfn2_alpb():
    # The doublet water cation exercises the net-charge shape derivative.
    # With aqueous parameters the 0.005 A stencil crosses cavity switch endpoints.
    method = atv.semiempirical.GFN2(charge=1, multiplicity=2)
    method.set_solvation(atv.semiempirical.ALPB("acetone"))
    return method


def gfn2_cpcmx(frame):
    method = atv.semiempirical.GFN2()
    method.set_solvation(atv.semiempirical.CPCMX("water"))
    method.calc_energy(frame)
    return method.last_energy()


def gfn2_gbsa():
    method = atv.semiempirical.GFN2()
    method.set_solvation(atv.semiempirical.GBSA("water"))
    return method


def gfn2_field():
    method = atv.semiempirical.GFN2()
    method.set_electric_field((0.001, -0.001, 0.0005))
    return method


def gfn2_spin_doublet():
    method = atv.semiempirical.GFN2(charge=1, multiplicity=2)
    method.set_spin_polarization(1.0)
    return method


def gfn2_lattice():
    method = atv.semiempirical.GFN2(boundary=atv.semiempirical.DftbBoundary.lattice)
    method.set_convergence(1e-10)
    method.set_max_iter(250)
    return method


def dftb3_spin():
    se = atv.semiempirical
    method = se.DFTB3(se.DftbSkSet.threeob, multiplicity=3)
    method.set_spin(se.kDftbSpinConstantsPbeHa, shell_resolved=True)
    method.set_convergence(1e-10)
    method.set_max_iter(300)
    return method


def dftb3(exponent=4.0):
    method = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob)
    method.set_hubbard_derivatives(atv.semiempirical.k3obHubbardDerivsHa)
    method.set_hydrogen_damping(exponent)
    method.set_convergence(1e-11)
    return method


def ionic(reciprocal: Callable[[], object], repulsion=lambda: atv.potentials.pair.Buck(1000.0, 0.3, 0.0, 5.0)):
    """A salt with the reciprocal part of the Coulomb sum from ``reciprocal``."""
    return classical(5.0, repulsion, lambda: atv.longrange.CoulLong(0.7, 5.0), reciprocal)


def _tip4p_film():
    return replace(
        tip4p_pair().moved([6, 6, 8]),
        cell=np.eye(3) * 20,
        topology={"bonds": [[0, 1], [0, 2], [3, 4], [3, 5]]},
    )


def _pppm_tip4p_slab(frame, want):
    frame.box = molpy.Box.cube(20, pbc=[True, True, False])
    pair = atv.potentials.pair.LJCutTip4pLong(
        0,
        1,
        0.15,
        0.9572,
        np.deg2rad(104.52),
        0.0067,
        3.154,
        8.0,
        8.0,
        0.4,
        lj_weights=(0, 0, 0),
        coul_weights=(0, 0, 0),
    )
    # Keep the 0.33 Å spacing through the vacuum. As in bulk PPPM, translating
    # the film changes the interpolation error on the fixed ik mesh.
    mesh = atv.longrange.KSpacePPPMTip4p(pair, [60, 60, 180], order=7, slab_factor=3)
    classical(pair.neighbor_cutoff(), lambda: pair, lambda: mesh)(frame, want)


def _pppm_absolute(frame, want):
    # Select on the unperturbed salt so every difference uses the same split.
    p = atv.longrange.KSpacePPPM.from_accuracy(salt().frame(), cutoff=5.0, absolute_force=1e-8, order=7, units="metal")
    classical(5.0, lambda: atv.longrange.CoulLong(p.alpha, 5.0), lambda: p)(frame, want)


def _ewald_per_atom(frame, want):
    """The neutral salt has no pairs within the short cutoff, even under strain."""
    sim = atv.Evaluate(units="metal")
    sim.set_neighbor(atv.neighbor.NeighborList(1.5, 0.2))
    sim.set_evaluator(atv.longrange.CoulLong(0.7, 1.5))
    sim.set_evaluator(atv.longrange.KSpaceEwald(0.7, 1e-13), per_atom=True)
    sim.run(frame)
    atoms = frame["atoms"]
    frame.meta["energy"] = float(np.sum(atoms["ewald_energy"]))
    if STRESS in want:
        frame.meta["stress"] = [float(np.sum(atoms["ewald_virial_" + d])) for d in ("xx", "yy", "zz", "xy", "xz", "yz")]


def _ewald_direct_slab(frame, want):
    frame.box = molpy.Box(frame.box.matrix, pbc=[True, True, False])
    ionic(lambda: atv.longrange.KSpaceEwald(0.7, 1e-10, slab_factor=3.0))(frame, want)


def _ewald_group_group(frame, want):
    """Cation–anion interaction. Each singleton sees the opposite species."""
    sim = atv.Evaluate(units="metal")
    sim.set_neighbor(atv.neighbor.NeighborList(5.0, 0.3))
    sim.set_observer(atv.longrange.EwaldGroupGroup(0.7, 5.0, 1e-10))
    positive = np.asarray(frame["atoms"]["charge"]) > 0
    frame["atoms"].insert("group_mask", np.where(positive, 1, 2).astype(np.uint64))
    sim.run(frame)
    energy = frame.meta["ewald_group_energy"]
    if FORCE in want:
        forces = np.empty((len(positive), 3))
        for i, sign in enumerate(positive):
            mask = np.where(positive != sign, 2, 0).astype(np.uint64)
            mask[i] = 1
            frame["atoms"]["group_mask"] = mask
            sim.run(frame)
            forces[i] = frame.meta["ewald_group_force"]
        for axis, values in zip("xyz", forces.T, strict=True):
            frame["atoms"]["f" + axis] = values.copy()
    frame.meta["energy"] = energy


@dataclass(frozen=True)
class energy_only:
    """A method without forces: ``energy(frame)`` [eV]. Its state has none, and a test compares energies alone."""

    energy: Callable[[object], float]

    def __call__(self, frame, want):
        frame.meta["energy"] = self.energy(frame)


def differenced(energy: Callable[[object], float], *, step: float = 0.005):
    """The forces of ``energy(frame)`` [eV] by fourth-order central differences with step in Å, to hold a Hessian against."""

    def solve(frame, want):
        for k in "xyz":
            x, slope = np.array(frame["atoms"][k]), np.zeros(len(frame["atoms"][k]))
            for i in range(len(x)):
                for shift, weight in ((-2, 1), (-1, -8), (1, 8), (2, -1)):
                    frame["atoms"][k] = x + shift * step * (np.arange(len(x)) == i)
                    slope[i] += weight * energy(frame) / (12 * step)
            frame["atoms"][k] = x
            frame["atoms"].insert("f" + k, -slope)
        frame.meta["energy"] = energy(frame)

    return solve


def _shielded_qeq(frame):
    model = atv.md.QEq(10.0)
    model.set_type(0, 8.5, 17.9978, 1.0503)
    model.set_type(1, 5.32, 14.8732, 1.0206)
    model.run(frame, units="metal")
    return model.qeq_energy


def _phonon_free_energy(frame):
    """Fold a four-site vector spring ring into a one- or two-site cell."""
    n = len(frame["atoms"]["x"])
    row = [4.0, -2.0, 0.0, -2.0]
    ifcs = np.kron([np.roll(row, i) for i in range(4)], np.eye(3))
    modes = atv.vibration.Phonon(na=4 // n, acoustic_sum_rule=True).run_from_cartesian(frame, ifcs)
    qx, weights = ((0, 0.25, 0.5), (1, 2, 1)) if n == 1 else ((0, 0.5), (1, 1))
    mesh = atv.vibration.PhononDispersion()
    mesh.set_qfrac([[x, 0, 0] for x in qx])
    bands = mesh.compute(modes, frame)
    free, _ = atv.vibration.phonon_thermodynamics(
        bands.frequencies_cm, bands.qfrac, weights, [300], gamma_tolerance_cm=1e-3
    )
    return float(free[0])


def _widom_insertion(frame):
    """One deterministic site, with reduced length 1 Å and energy 1 eV."""
    atoms = frame["atoms"]
    types = np.asarray(atoms["type_id"])
    host, sites = molpy.Frame(), molpy.Frame()
    for target, select in ((host, types != 9), (sites, types == 9)):
        target.box = frame.box
        target.meta["units_style"] = "lj"
        block = molpy.Block()
        for key in ("x", "y", "z", "type_id"):
            block.insert(key, np.asarray(atoms[key])[select])
        target["atoms"] = block
    row = atv.potentials.pair.LJTypeCoeff
    probe = atv.montecarlo.Widom(1.25, 9, [row(9, 0, 0.5, 0.75), row(9, 3, 1, 0.875)], 2.5)
    probe.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    probe.sample(host, sites)
    return probe.trial_energies[0]


def dftb2(boundary: str):
    method = atv.semiempirical.DFTB2(
        atv.semiempirical.DftbSkSet.mio, boundary=getattr(atv.semiempirical.DftbBoundary, boundary)
    )
    method.set_convergence(1e-11)
    method.set_max_iter(200)
    return method


def rhf_x2c():
    method = atv.scf.RHF("6-31G", max_iter=200, x2c=True)
    method.set_convergence(1e-11, 1e-8)
    return method


def _dftb2_sk_import():
    directory = Path(__file__).resolve().parents[1] / "tests/data/skf/a"
    se = atv.semiempirical
    method = se.DFTB2(sk_set=se.SlaterKosterSet(directory), boundary=se.DftbBoundary.cluster)
    method.set_convergence(1e-11)
    return method


def _dftb2_hubbard():
    method = dftb2("lattice")
    u = [0.0] * 96
    u[1], u[8] = 1.0, 4.0
    method.set_spin(u_eff=u)
    return method


def _dftb2_field():
    method = dftb2("cluster")
    method.set_electric_field((0.04, -0.08, 0.08))
    return method


def _dftb2_u_kmesh():
    method = dftb2("lattice")
    method.set_k_points(atv.semiempirical.MonkhorstPack((3, 1, 1)))
    u = [0.0] * 96
    u[8] = 2.0
    method.set_spin(u_eff=u)
    return method


def _dftb2_spin_fermi():
    se = atv.semiempirical
    method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster, multiplicity=3, electronic_temperature=20000)
    method.set_spin(se.kDftbSpinConstantsPbeHa)
    method.set_convergence(1e-11)
    return method


def _dftb2_fermi_periodic():
    method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio, electronic_temperature=30000)
    method.set_convergence(1e-11)
    method.set_k_points(atv.semiempirical.MonkhorstPack((3, 1, 1)))
    return method


def _cvs_ip_adc2x(frame):
    rhf = atv.scf.RHF("STO-3G", tol=1e-12)
    rhf.set_convergence(rhf.tol, residual=1e-12)
    rhf.calc_energy(frame)
    return atv.scf.ADC(rhf).cvs_ip_adc2x(1).energy_ev[0]


def _uhf_x2c():
    method = atv.scf.UHF("6-31G*", 5, 4, charge=1, max_iter=200, x2c=True)
    method.set_init_guess("minao")
    method.set_damping(0.0)
    method.set_diis(8, 1)
    method.set_convergence(1e-11, residual=1e-8)
    return method


def dftb2_3ob_spin():
    se = atv.semiempirical
    method = se.DFTB2(se.DftbSkSet.threeob, boundary=se.DftbBoundary.cluster, multiplicity=3)
    method.set_spin(se.kDftbSpinConstantsPbeHa, shell_resolved=True)
    method.set_convergence(1e-10)
    method.set_max_iter(300)
    return method


def dftb2_3ob_charge():
    se = atv.semiempirical
    method = se.DFTB2(se.DftbSkSet.threeob, boundary=se.DftbBoundary.cluster, charge=-1)
    method.set_convergence(1e-11)
    method.set_max_iter(300)
    return method


def _dhf(frame):
    method = atv.scf.DHF("6-31G", tol=1e-11, residual=1e-8, nuclear_exponents={1: 2e9}, with_ssss=False)
    return method.calc_energy(frame).energy_ha * HARTREE


def _dhf_gaunt(frame):
    method = atv.scf.DHF("STO-3G", tol=1e-11, residual=1e-8, max_iter=200, with_ssss=False)
    method.set_gaunt(True)
    return method.calc_energy(frame).energy_ha * HARTREE


def _dftb2_d4():
    method = dftb2_3ob_charge()
    method.set_dispersion(atv.semiempirical.DftbD4(three_body=True))
    return method


def _dftb_d3(three_body: bool):
    method = dftb2("lattice")
    # Keep the finite differences between the image shells at 8.106 and 8.197 Å.
    method.set_dispersion(atv.semiempirical.DftbD3(periodic=True, three_body=three_body, cutoff=8.15))
    return method


def _skew_water():
    return water_box().strained(np.array([[0, 0.12, -0.06], [0, 0, 0.08], [0, 0, 0]]))


def _ri_jk(cation: bool):
    method = atv.scf.UHF("def2-SVP", 5, 4, charge=1) if cation else atv.scf.RHF("def2-SVP")
    method.set_init_guess("minao")
    method.set_density_fitting("JK")
    method.set_convergence(1e-11, residual=1e-8)
    return method


def _embedded_water_ion() -> System:
    return replace(
        water_pair(),
        columns={
            "qm": np.array([1, 1, 1, 0, 0, 0], dtype=np.uint64),
            "charge": [0.0, 0.0, 0.0, -0.834, 0.417, 0.417],
        },
    )


def _embedded_ion(engine):
    engine.set_init_guess("minao")
    engine.set_convergence(1e-11, 1e-8)
    term = atv.scf.QmmmElectrostatic([], 5.0, 5.0)
    term.set_evaluator(engine)
    return term


def dftb2_gbsa():
    method = dftb2("cluster")
    method.set_solvation(atv.semiempirical.GBSA(78.4, {1: 1.2, 8: 1.52}, 0.002))
    return method


def dftb2_shell_scc():
    method = dftb2("cluster")
    method.set_shell_resolved_scc(True)
    return method


def dftb2_u_shell():
    method = dftb2("cluster")
    method.set_hubbard_correction({8: ("sp", 2.0), 1: ("s", 1.0)})
    return method


def dftb2_onsite():
    method = dftb2("cluster")
    row = atv.semiempirical.DftbOnsiteIntegral
    method.set_onsite_correction(
        [row(1, [0], [0]), row(8, [0, 0.08672, 0.08672, -0.00523], [0, 0.14969, 0.14969, 0.03834])]
    )
    return method


def dftb2_3ob_kmesh():
    method = dftb2_3ob_periodic()
    method.set_k_points(atv.semiempirical.MonkhorstPack((3, 1, 1)))
    return method


def dftb2_3ob_periodic():
    se = atv.semiempirical
    method = se.DFTB2(se.DftbSkSet.threeob, boundary=se.DftbBoundary.lattice)
    method.set_convergence(1e-11)
    method.set_max_iter(200)
    method.set_ewald(12.0, 1e-12)
    return method


def _gfn1_alpb():
    method = atv.semiempirical.GFN1(electronic_temperature=300)
    method.set_solvation(atv.semiempirical.ALPB("water"))
    return method


def _gfn1_gbsa():
    method = atv.semiempirical.GFN1(electronic_temperature=300)
    method.set_solvation(atv.semiempirical.GBSA("water"))
    return method


def _gfn1_gap(frame):
    method = atv.semiempirical.GFN1(electronic_temperature=10000)
    method.set_convergence(1e-11)
    method.calc_energy(frame)
    return method.last_homo_lumo_gap()


def _gfn2_gap(frame):
    method = atv.semiempirical.GFN2(electronic_temperature=10000)
    method.set_convergence(1e-11)
    method.calc_energy(frame)
    return method.last_homo_lumo_gap()


def _dftb2_direct_gap(frame):
    method = dftb2("lattice")
    method.set_k_points(atv.semiempirical.MonkhorstPack((3, 1, 1)))
    method.calc_energy(frame)
    valence, conduction = method.bands([[0.17, 0.23, -0.31]])[0]
    return conduction - valence


def _lc_dftb_forces():
    method = dftb2("cluster")
    method.set_range_separation(0.3)
    return method


def _lc_dftb(frame):
    method = dftb2("cluster")
    method.set_range_separation(0.3)
    method.calc_energy(frame)
    return method.last_energy()


def _td_dftb_mesh(frame):
    method = dftb2("lattice")
    method.set_k_points(atv.semiempirical.MonkhorstPack((3, 1, 1)))
    return method.td_casida(frame, 1).energy_ev[0]


def _rhf_symmetry(frame, want):
    method = atv.scf.RHF("6-31G", tol=1e-11, max_iter=200)
    method.set_convergence(1e-11, residual=1e-8)
    method.set_symmetry("C2v", {"A1": 8, "B1": 0})
    result = method.calc_energy(frame)
    assert result.converged
    if FORCE in want:
        method.calc_forces(frame)
    assert method.converged()
    assert method.irrep_populations == {"A1": 8, "B1": 0, "B2": 2}


def _dmet_dimer():
    return replace(hydrogen(), columns={"group_mask": np.array([1, 2], dtype=np.uint64)}, topology={"bonds": [[0, 1]]})


def _hubbard_dmet(frame):
    return atv.scf.HubbardDMET(t=1.0, u=4.0).calc_energy(frame).e_tot * HARTREE


def _dmet(frame):
    return atv.scf.DMET(atv.scf.RHF("STO-3G", tol=1e-12)).calc_energy(frame).e_tot * HARTREE


def _ghf_cfmm(frame, want):
    method = atv.scf.GHF("6-31G", len(frame["atoms"]["atomic_number"]), spin_rotation=np.pi / 3)
    method.set_coulomb("cfmm")
    method.set_diis(8, start=0)
    method.set_damping(0.0)
    method.set_convergence(1e-11, residual=1e-8)
    method.calc_energy(frame)
    assert method.converged()
    energy = frame.meta["energy"]
    if FORCE in want:
        method.calc_forces(frame)
        assert method.converged()
        assert abs(frame.meta["energy"] - energy) < 1e-8


def _rhf_cdiis(frame, want):
    method = atv.scf.RHF("STO-3G", tol=1e-12, max_iter=200)
    method.set_init_guess("minao")
    method.set_diis(8, start=1)
    method.set_damping(0.0)
    method.set_level_shift(0.0)
    method.set_convergence(method.tol, residual=1e-10)
    if FORCE in want:
        method.calc_forces(frame)
    else:
        method.calc_energy(frame)
    assert method.converged() and 0 <= method.diis_error < method.residual_tol


def _rhf_guess(frame, want, guess):
    method = atv.scf.RHF("6-31G", max_iter=200)
    method.set_init_guess(guess)
    method.set_diis(8, start=1)
    method.set_damping(0.0)
    method.set_convergence(1e-11, residual=1e-8)
    if FORCE in want:
        method.calc_forces(frame)
    else:
        method.calc_energy(frame)
    assert method.converged()


def _ccsd_density(frame):
    method = atv.scf.CCSD(atv.scf.RHF("STO-3G", tol=1e-12))
    return method.calc_density(frame).e_tot * HARTREE


def _ccsd_t_gradient(frame, want):
    reference = atv.scf.RHF("STO-3G", tol=1e-12, max_iter=200)
    reference.set_convergence(1e-12, residual=1e-10)
    method = atv.scf.CCSD(reference)
    method.set_convergence(1e-11)
    if FORCE in want:
        method.calc_forces(frame, triples=True)
    else:
        method.ccsd_t(frame)


def _counterpoise(frame):
    method = atv.scf.RHF("STO-3G", tol=1e-11, max_iter=200)
    method.set_convergence(method.tol, residual=1e-8)
    method.set_diis(8, 1)
    return atv.scf.Counterpoise().run(frame, method, charges=(1, -1)).e_int_cp * HARTREE


def _methylene():
    return System(np.array([6, 1, 1]), np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.4], [-1.0, 0.0, 0.4]]))


def _tilted_methylene():
    return System(np.array([6, 1, 1]), np.array([[0.0, 0.0, 0.0], [1.08, 0.08, -0.02], [-0.63, 0.94, 0.11]]))


def _spin_flip(frame, solver, count, populations=(5, 3), memory_mb=None):
    mf = atv.scf.UHF("STO-3G", *populations, max_iter=200)
    if memory_mb is not None:
        mf.set_max_memory_mb(memory_mb)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, residual=1e-10)
    mf.calc_energy(frame)
    # Follow the same isolated root. Only TDA counts the multiplet partner.
    return solver(mf).solve(count).energy_ev[-1]


def _rohf_stability(frame):
    """Minimum internal curvature as a scalar in eV for the symmetry checks."""
    mf = atv.scf.ROHF("STO-3G", 9, 7)
    mf.set_init_guess("minao")
    mf.set_diis(12, start=1)
    mf.set_damping(0.0)
    mf.set_convergence(1e-13, residual=1e-11)
    mf.calc_energy(frame)
    return atv.scf.Stability(mf).run().internal_eigenvalue * HARTREE


def _uhf_stability(frame):
    """Internal curvature [eV]. Its differences test scalar symmetry and give no molecular forces."""
    mf = atv.scf.UHF("STO-3G", 5, 4, charge=1, max_iter=200)
    mf.set_convergence(1e-13, 1e-11)
    mf.calc_energy(frame)
    return atv.scf.UHFStability(mf).run().internal_eigenvalue * HARTREE


def _mp2(frame):
    return atv.scf.MP2(atv.scf.RHF("6-31G*", tol=1e-12)).calc_energy(frame).e_tot * HARTREE


def _m06_2x():
    method = atv.scf.RKS("6-31G*", "M06-2X", tol=1e-11)
    # The high-order kinetic density fit needs dense angular quadrature
    # to resolve the torque under a general rotation.
    method.set_grid(100, 770)
    method.set_convergence(1e-11, residual=1e-8)
    return method


def _ip_adc2_density(frame):
    mf = atv.scf.RHF("STO-3G", max_iter=200)
    mf.set_convergence(1e-11, 1e-10)
    mf.calc_energy(frame)
    state = atv.scf.ADC(mf).ip_adc2_density()
    dm = state.density_mo[0]
    np.testing.assert_allclose(dm, dm.T, atol=1e-10, rtol=0)
    np.testing.assert_allclose(dm.trace(), 9, atol=1e-10, rtol=0)
    return state.spectrum.energy_ev[0]


def _gmp2(frame):
    mf = atv.scf.GHF("STO-3G", 3, max_iter=2500, spin_rotation=2 * np.pi / 3)
    mf.set_damping(0.0)
    # A longer history follows rounding near the solution: some orientations then stall or end in a higher state.
    mf.set_diis(4, start=0)
    mf.set_convergence(1e-12, residual=1e-10)
    result = atv.scf.MP2(mf).calc_energy(frame)
    z = mf.spin_density_block("alpha", "alpha") - mf.spin_density_block("beta", "beta")
    moments = np.stack([2 * mf.spin_density_block().diagonal(), z.diagonal()])
    assert np.linalg.svd(moments, compute_uv=False)[1] > 1e-3
    return result.e_tot * HARTREE


def _mp4(frame):
    return atv.scf.MP4(atv.scf.RHF("STO-3G", tol=1e-12)).calc_energy(frame).e_tot * HARTREE


def _eom_ee_ccsd(frame):
    # Converge the orbitals tightly before differencing excited-state totals.
    rhf = atv.scf.RHF("STO-3G", tol=1e-12, max_iter=200)
    rhf.set_convergence(1e-12, residual=1e-10)
    cc = atv.scf.CCSD(rhf)
    cc.set_convergence(1e-12)
    result = cc.eom_ee_ccsd(frame)
    return result.e_ccsd_ha * HARTREE + result.energy_ev[0]


def _vertical_cpcm(frame):
    reference = atv.scf.CPCM("STO-3G")
    target = atv.scf.CPCM("6-31G")
    for method in (reference, target):
        method.set_convergence(1e-10, residual=1e-8)
    assert reference.calc_energy(frame).converged
    target.set_nonequilibrium(reference, 1.78)
    assert target.calc_energy(frame).converged
    return target.energy() * HARTREE


def _f12_pairs(frame):
    """Occupied trace of the bare Yukawa and kinetic terms at zeta = 1/Bohr."""
    rhf = atv.scf.RHF("def2-SVP", tol=1e-12, max_iter=200)
    rhf.set_convergence(1e-12, residual=1e-10)
    rhf.calc_energy(frame)
    y = atv.scf.F12Pairs(rhf, 1.0).run().yukawa
    r = atv.scf.F12Pairs(rhf, 2.0).run().slater
    v = -(5 * np.einsum("iijj", y) - np.einsum("ijji", y)) / 4
    b = (7 * np.einsum("iijj", r) + np.einsum("ijji", r)) / 32
    return (v + b) * HARTREE


def _ueom_ea_ccsd(frame):
    """Lowest signed vertical attachment to the water cation."""
    mf = atv.scf.UHF("STO-3G", 5, 4, charge=1, tol=1e-12, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(mf.tol, residual=1e-10)
    return atv.scf.UCCSD(mf).eom_ea_ccsd(frame).energy_ev[0]


def ump2():
    """All-electron doublet water cation for energy and curvature."""
    ref = atv.scf.UHF("STO-3G", 5, 4, charge=1, tol=1e-12, max_iter=200)
    ref.set_init_guess("minao")
    ref.set_convergence(1e-12, residual=1e-11)
    ref.set_diis(3, start=1)
    ref.set_damping(0)
    return atv.scf.MP2(ref)


def _ri_ump2(frame):
    uhf = atv.scf.UHF("def2-SVP", 5, 4, charge=1, max_iter=200)
    uhf.set_init_guess("minao")
    uhf.set_convergence(1e-12, 1e-10)
    uhf.set_density_fitting("JK")
    return atv.scf.UMP2(uhf).calc_energy(frame).e_tot * HARTREE


def _td_amplitudes(frame):
    # The finite differences amplify orbital errors in the excitation energy.
    reference = atv.scf.RHF("STO-3G", tol=1e-12, max_iter=200)
    reference.set_convergence(reference.tol, residual=1e-12)
    reference.calc_energy(frame)
    assert reference.converged()
    roots = atv.scf.TDHF(reference).solve(1)
    metric = sum(np.sum(x**2 - y**2) for x, y in zip(roots.x, roots.y, strict=True))
    np.testing.assert_allclose(metric, 1, rtol=0, atol=1e-9)
    return reference.energy() * HARTREE + roots.energy_ev[0]


def _qd_nevpt2(frame):
    rhf = atv.scf.RHF("6-31G", tol=1e-12)
    return atv.scf.QDNEVPT2(rhf, 2, 2, [0.5, 0.0, 0.5]).calc_energy(frame).energies[0] * HARTREE


def _gf2_gap(frame):
    rhf = atv.scf.RHF("STO-3G", tol=1e-11)
    rhf.set_convergence(1e-11, residual=1e-9)
    rhf.calc_energy(frame)
    return atv.scf.GF2(rhf).solve().gap_ev


def _contour_gap(frame):
    rhf = atv.scf.RHF("STO-3G", max_iter=200)
    rhf.set_convergence(1e-11, 1e-9)
    rhf.calc_energy(frame)
    assert rhf.converged()
    homo, lumo = atv.scf.G0W0(rhf).solve_cd([4, 5])
    return (lumo - homo) * HARTREE


def _ea_adc3(frame):
    mf = atv.scf.RHF("STO-3G", max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, 1e-9)
    mf.calc_energy(frame)
    return atv.scf.ADC(mf).ea_adc3().energy_ev[0]


def _uadc3(frame):
    mf = atv.scf.UHF("STO-3G", 5, 4, charge=1, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, 1e-10)
    mf.calc_energy(frame)
    return atv.scf.UADC3(mf).solve(1).energy_ev[0]


def _xc_provider(a, b, aa, ab, bb):
    """Slater exchange plus a bounded function of the total density gradient."""
    va = -np.cbrt((6 / np.pi) * a)
    vb = -np.cbrt((6 / np.pi) * b)
    sigma = aa + 2 * ab + bb
    f = 0.75 * (a * va + b * vb) + 0.002 * sigma / (1 + sigma)
    derivative = 0.002 / (1 + sigma) ** 2
    return f, va, vb, derivative, 2 * derivative, derivative


def _pbe0_exchange():
    method = atv.scf.RKS("STO-3G", "PBE0", max_iter=200)
    method.set_grid("Fine")
    method.set_convergence(1e-11, residual=1e-8)
    method.set_exact_exchange(0.40)
    return method


def _ks_d4(charge):
    if charge:
        method = atv.scf.UKS("STO-3G", 5, 4, "PBE", charge=charge, max_iter=200)
    else:
        method = atv.scf.RKS("STO-3G", "PBE", max_iter=200)
    method.set_grid("Fine")
    method.set_convergence(1e-11, residual=1e-9)
    d4 = atv.scf.D4()
    d4.set_charge(charge)
    d4.set_three_body(1)
    method.set_dispersion(d4)
    return method


def _provider_ks(open_shell):
    xc = atv.scf.XcFunctional(_xc_provider, ingredients="rho_sigma")
    if open_shell:
        return atv.scf.UKS("STO-3G", 5, 4, xc, charge=1, tol=1e-11)
    return atv.scf.RKS("STO-3G", xc, tol=1e-11)


def _mp2_density(frame):
    result = atv.scf.MP2(atv.scf.RHF("STO-3G", tol=1e-12)).calc_density(frame, order=2)
    one, pair = result.rdm1, result.rdm2
    assert np.isfinite(one).all() and np.isfinite(pair).all()
    np.testing.assert_allclose(one, one.T, atol=1e-12, rtol=0)
    np.testing.assert_allclose(pair, pair.transpose(2, 3, 0, 1), atol=1e-12, rtol=0)
    np.testing.assert_allclose(pair, pair.transpose(1, 0, 3, 2), atol=1e-12, rtol=0)
    return frame.meta["energy"]


def _linearized_gap(frame):
    rhf = atv.scf.RHF("STO-3G", max_iter=200)
    rhf.set_convergence(1e-11, 1e-9)
    rhf.calc_energy(frame)
    assert rhf.converged()
    spectrum = atv.scf.G0W0(rhf, linearized=True).run()
    assert spectrum.converged
    return spectrum.gap_ev


def _oxygen():
    return System(np.array([8, 8]), np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.2075]]))


def uks_lsda():
    ks = atv.scf.UKS("STO-3G", 9, 7, "LSDA", max_iter=200)
    ks.set_init_guess("minao")
    ks.set_convergence(1e-11, 1e-9)
    return ks


def _df_uccsd(frame):
    mf = atv.scf.UHF("def2-SVP", 9, 7, tol=1e-12, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(mf.tol, residual=1e-9)
    mf.set_damping(0.0)
    mf.set_diis(8, 1)
    mf.set_density_fitting("JK")
    cc = atv.scf.UCCSD(mf)
    cc.set_max_iter(200)
    return cc.calc_energy(frame).e_tot * HARTREE


def _casci_gradient(frame, want):
    ref = atv.scf.RHF("STO-3G", max_iter=200)
    ref.set_convergence(1e-12, 1e-10)
    method = atv.scf.CASCI(ref)
    if FORCE in want:
        method.calc_forces(frame, 2, 2)
    else:
        # calc_energy leaves the RHF total in the Frame.
        frame.meta["energy"] = method.calc_energy(frame, 2, 2).e_casci * HARTREE


def _open_casscf(frame):
    ref = atv.scf.ROHF("STO-3G", 9, 7)
    ref.set_init_guess("minao")
    ref.set_convergence(1e-12, 1e-8)
    method = atv.scf.CASSCF(ref, 6, 8)
    method.set_max_iter(200)
    return method.calc_energy(frame).e_casscf * HARTREE


def _romp2(frame):
    mf = atv.scf.ROHF("6-31G", 9, 7, tol=1e-12, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_damping(0.0)
    mf.set_diis(12, start=1)
    mf.set_convergence(mf.tol, residual=1e-10)
    method = atv.scf.ROMP2(mf)
    method.set_semicanonical(True)
    return method.calc_energy(frame).e_tot * HARTREE


def _romp2_gradient():
    mf = atv.scf.ROHF("6-31G", 5, 4, charge=1, tol=1e-12, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_damping(0.0)
    mf.set_diis(12, start=1)
    mf.set_convergence(mf.tol, residual=1e-10)
    return atv.scf.ROMP2(mf)


def _wb97m_triplet(frame, want):
    """Neutral triplet methylene avoids the 1/R repulsion of two water cations."""
    copies = int(np.count_nonzero(frame["atoms"]["atomic_number"] == 6))
    method = atv.scf.UKS("6-31G*", 5 * copies, 3 * copies, "WB97M", tol=1e-11)
    method.set_init_guess("minao")
    if FORCE in want:
        method.calc_forces(frame)
    else:
        method.calc_energy(frame)
    assert method.converged()


def _wb97x():
    # Resolve the angular variation of the B97 gradient enhancements for the torque check.
    method = atv.scf.RKS("6-31G*", "WB97X", tol=1e-11)
    method.set_grid(99, 1454)
    return method


def _local_cc(frame):
    rhf = atv.scf.RHF("STO-3G")
    rhf.set_convergence(1e-12, 1e-10)
    method = atv.scf.CCSD(rhf)
    # Stable ranks across the finite-difference stencil (173 of 220 retained).
    method.set_pno_threshold(1e-10)
    return method.calc_energy(frame).e_tot * HARTREE


def _casci_root(frame):
    return (
        atv.scf.CASCI(atv.scf.RHF("STO-3G", tol=1e-12)).calc_energy(frame, 2, 2, n_states=2).root_energies[1] * HARTREE
    )


def _df_casci(frame):
    rhf = atv.scf.RHF("STO-3G", tol=1e-12)
    rhf.set_density_fitting("JK")
    return atv.scf.CASCI(rhf).calc_energy(frame, 4, 4).e_casci * HARTREE


def _fci_root(frame):
    return atv.scf.FCI(atv.scf.RHF("STO-3G", tol=1e-12)).calc_energy(frame, n_states=2).root_energies[1] * HARTREE


def _rks_ts(frame, want):
    frame.box = None
    ks = atv.scf.RKS("STO-3G", "PBE", tol=1e-11, max_iter=150)
    ks.set_convergence(1e-11, residual=1e-10)
    ts = atv.scf.TkatchenkoScheffler(ks, 0.94, 20.0)
    if FORCE in want:
        ts.calc_forces(frame)
    else:
        ts.calc_energy(frame)


def _vv10(frame):
    method = atv.scf.RKS("STO-3G", "WB97M", tol=1e-12)
    method.set_grid("SG1")
    method.set_vv10(True)
    method.calc_energy(frame)
    return method.energy() * HARTREE


def _uadc3_ip(frame):
    """Lowest signed ionization energy of the water cation in eV."""
    mf = atv.scf.UHF("STO-3G", 5, 4, charge=1, tol=1e-11, max_iter=300)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, 1e-11)
    mf.calc_energy(frame)
    return atv.scf.UADC(mf).ip_adc3().energy_ev[0]


def _uadc_cvs_ip(frame):
    """Lowest core ionization of the water cation in eV."""
    mf = atv.scf.UHF("STO-3G", 5, 4, charge=1, tol=1e-11, max_iter=300)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, 1e-10)
    mf.calc_energy(frame)
    return atv.scf.UADC(mf).cvs_ip_adc2(1).energy_ev[0]


def _ueom_ip_ccsd(frame):
    """First vertical ionization of the water cation in eV."""
    mf = atv.scf.UHF("STO-3G", 5, 4, charge=1, tol=1e-11, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, residual=1e-8)
    return atv.scf.UCCSD(mf).eom_ip_ccsd(frame).energy_ev[0]


def _bse(frame):
    """Recover the first bright transition energy [eV] from the length-gauge strength."""
    mf = atv.scf.RHF("STO-3G", tol=1e-11, max_iter=200)
    mf.set_convergence(1e-11, 1e-9)
    mf.calc_energy(frame)
    result = atv.scf.BSE(mf).solve()
    mu = result.transition_dipole_au[0]
    norm2 = mu @ mu
    assert norm2 > 1e-12
    energy = 1.5 * result.oscillator_strength[0] * HARTREE / norm2
    assert abs(energy - result.energy_ev[0]) <= 1e-12
    return energy


def _ubse(frame):
    """First spin-conserving excited total energy of the water cation in eV."""
    mf = atv.scf.UHF("STO-3G", 5, 4, charge=1, tol=1e-11, max_iter=300)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, 1e-11)
    mf.calc_energy(frame)
    return mf.energy() * HARTREE + atv.scf.UBSE(mf).solve(1).energy_ev[0]


def _cis(state: int):
    """The energy and the forces of an excited singlet."""

    def solve(frame, want):
        reference = atv.scf.RHF("6-31G", tol=1e-12)
        reference.calc_energy(frame)
        excited = atv.scf.TDA(reference)
        energy = frame.meta["energy"] + excited.solve(state + 1).energy_ev[state]
        if FORCE in want:
            for k, column in zip("xyz", excited.calc_forces(frame, state=state).T, strict=True):
                frame["atoms"].insert("f" + k, column.copy())
        frame.meta["energy"] = energy

    return solve


def _uks_beta_imom(frame):
    """Vertical beta gap of the water cation in eV."""
    method = atv.scf.UKS("STO-3G", 5, 4, "LSDA", charge=1, max_iter=200)
    method.set_convergence(1e-11, 1e-8)
    method.set_init_guess("minao")
    method.set_damping(0.0)
    method.set_diis(8)
    method.set_grid(99, 1454)
    return method.delta_scf(frame, 3, 4, spin="beta").delta_e_ev


def _water_cation_response(frame):
    """Spin-conserving LSDA response of the water cation."""
    reference = atv.scf.UKS("STO-3G", 5, 4, "LSDA", charge=1, max_iter=200)
    reference.set_convergence(1e-11, 1e-9)
    reference.set_init_guess("minao")
    reference.set_grid(99, 770)
    reference.calc_energy(frame)
    assert reference.converged()
    return atv.scf.TDDFT(reference)


def uks_selection(kind):
    """Nested principal submatrices of the same positive Casida operator."""
    td = _water_cation_response(water().frame())
    if kind == "cvs":
        for count in (1, 2):
            yield f"{count} core per spin", td.cvs(1, count).energy_ev[0]
    else:
        for lower in (200, 25):
            yield f"{lower}-800 eV", td.rew(1, lower, 800).energy_ev[0]
    yield "all", td.solve(1).energy_ev[0]


def _uks_tddft(frame, want):
    """Lowest spin-conserving excitation of the water cation."""
    excited = _water_cation_response(frame)
    frame.meta["energy"] += excited.solve(1).energy_ev[0]
    if FORCE in want:
        for k, column in zip("xyz", excited.calc_forces(frame).T, strict=True):
            frame["atoms"].insert("f" + k, column.copy())


def _mbd(frame):
    frame.box = None
    return atv.scf.MBD().calc_energy(frame) * HARTREE


def _mbd_forces(frame, _want):
    frame.box = None
    atv.scf.MBD(rhf_sto3g()).calc_forces(frame)


def _mol_ts(frame, _want):
    # Even the displaced energy reads use the joint energy and force solve.
    frame.box = None
    atv.scf.TkatchenkoScheffler(rhf_sto3g(), 0.94, 20).calc_forces(frame)


def _xdm(frame):
    reference = atv.scf.RKS("STO-3G", "PBE", tol=1e-12)
    reference.calc_energy(frame)
    return atv.scf.XDM("STO-3G", 0.754, 1.102).calc_energy(frame, reference) * HARTREE


def _xdm_fixed_forces(frame, want):
    reference = atv.scf.RKS("STO-3G", "PBE", tol=1e-12)
    reference.calc_energy(frame)
    model = atv.scf.XDM(reference, 0.754, 1.102)
    frame.meta["energy"] = model.calc_energy(frame) * HARTREE
    if FORCE in want:
        for axis, column in zip("xyz", model.fixed_forces.T, strict=True):
            frame["atoms"].insert("f" + axis, column * HARTREE * 1.8897261245650618)


def _d4(frame, want):
    method = atv.scf.D4()
    if FORCE in want:
        for k, column in zip("xyz", method.calc_forces(frame).T, strict=True):  # [Ha/Bohr]
            frame["atoms"].insert("f" + k, column * HARTREE / 0.529177210903)
    frame.meta["energy"] = method.calc_energy(frame) * HARTREE


def _periodic_hill(frame, want):
    """Keep the deposition geometry fixed across all finite differences."""
    target = [frame["atoms"][axis][:4].copy() for axis in "xyz"]
    for axis, column in zip("xyz", ([5, 5, 6, 6], [6, 5, 5, 4], [5, 5, 5, 4.75]), strict=True):
        frame["atoms"][axis][:4] = column
    md = atv.md.MD(dt=0.0, units="metal")
    md.set_evaluator(atv.bias.Metadynamics1D(atv.bias.DihedralCV(1, 2, 3, 4), 0.1, 0.75, 300, pace=1, periodic=True))
    md.run(frame, 2)
    for axis, column in zip("xyz", target, strict=True):
        frame["atoms"][axis][:4] = column
    md.run(frame, 0)


def _neb_dimer():
    return System(
        np.ones(2, dtype=int),
        np.array([[9.5, 10.0, 10.0], [10.5, 10.0, 10.0]]),
        np.eye(3) * 20,
        "metal",
        topology={"bonds": np.array([[0, 1]])},
    )


def _neb_evaluators(frame, _want):
    # Every translated copy follows the same local path. The spring lengths
    # scale as sqrt(N) and each copy's tangent block as 1/sqrt(N).
    centers = frame["atoms"]["x"] + 1.0
    y0 = frame["atoms"]["y"] - 0.25

    def well(f):
        atoms = f["atoms"]
        x = atoms["x"] - centers
        f.meta["energy"] = float(np.sum((x**2 - 1) ** 2))
        atoms["fx"] = 4 * x * (1 - x**2)
        atoms["fy"] = atoms["fz"] = np.zeros_like(x)

    def confinement(f):
        atoms = f["atoms"]
        y = atoms["y"] - y0
        f.meta["energy"] = float(np.sum(y**2))
        atoms["fy"] = -2 * y
        atoms["fx"] = atoms["fz"] = np.zeros_like(y)

    tail = []
    for x in (-0.5, 0.125, 0.75, 1.0):
        image = frame.copy()
        image["atoms"]["x"] = centers + x
        tail.append(image)
    band = atv.path.NEB(tail[-1], tail[:-1], 2.0, climb_after=0)
    band.set_evaluator(well)
    band.set_evaluator(confinement)
    band.run(frame, 1)
    peak = band.images[band.climbing_image]
    frame.meta["energy"] = peak.meta["energy"]
    for key in ("fx", "fy", "fz"):
        frame["atoms"][key] = peak["atoms"][key].copy()


def _neb_initial_band(frame, want):
    # Each copy follows the same path about its own center. Doubling the
    # system scales distances by sqrt(2) and each tangent block by 1/sqrt(2).
    xyz = np.column_stack([frame["atoms"][k] for k in "xyz"])
    centers = xyz.reshape(-1, 2, 3).mean(axis=1)
    tail = []
    for dx, dy in [(1.0, 0.75), (1.875, 1.0), (2.0, 1.5), (2.875, 0.0)]:
        image = frame.copy()
        offset = np.outer([-0.5, 0.5], [dx, dy, 0.0])
        positions = (centers[:, None, :] + offset).reshape(-1, 3)
        for key, column in zip("xyz", positions.T, strict=True):
            image["atoms"].insert(key, column.copy())
        tail.append(image)
    band = atv.path.NEB(tail[-1], tail[:-1], 2.0, climbing=False)
    bond = atv.potentials.bond
    band.set_evaluator(bond.Class2([bond.Class2Coeff(1, 2.0, -2.0, 0.0, 1.0)]))
    band.run(frame, 1)
    peak = band.images[2]
    frame.meta["energy"] = peak.meta["energy"]
    for key in ("fx", "fy", "fz"):
        frame["atoms"].insert(key, peak["atoms"][key].copy())


def _hybrid_bonded(frame, want):
    """Recompile the perturbed geometry, retaining the two source types per block."""
    ff = molpy.ff.forcefield.ForceField(units="metal")
    a = ff.def_style("atom", "full").def_type("0", mass=12.0)
    ff.def_style("bond", "harmonic").def_type("one", a, a, k=42.0, r0=1.19, lammps_type_id=1)
    ff.def_style("bond", "class2").def_type("two", a, a, r0=1.34, k2=32.0, k3=-2.0, k4=1.5, lammps_type_id=2)
    ff.def_style("angle", "harmonic").def_type("one", a, a, a, k=8.0, theta0=106.0, lammps_type_id=1)
    ff.def_style("angle", "class2").def_type(
        "two",
        a,
        a,
        a,
        theta0=111.0,
        k2=11.0,
        k3=-1.0,
        k4=0.7,
        bb_m=1.2,
        bb_r1=1.21,
        bb_r2=1.38,
        ba_n1=0.8,
        ba_n2=-0.35,
        ba_r1=1.24,
        ba_r2=1.32,
        lammps_type_id=2,
    )
    ff.def_style("dihedral", "multi/harmonic").def_type(
        "one", a, a, a, a, a1=0.3, a2=-0.8, a3=0.25, a4=0.5, a5=-0.11, lammps_type_id=1
    )
    ff.def_style("dihedral", "charmm").def_type(
        "two", a, a, a, a, k=0.72, periodicity=3, phase=37.0, w=0.0, lammps_type_id=2
    )
    ff.def_style("improper", "harmonic").def_type("one", a, a, a, a, k=0.83, chi0=0.0, lammps_type_id=1)
    ff.def_style("improper", "cvff").def_type("two", a, a, a, a, k=0.41, sign=-1, periodicity=2, lammps_type_id=2)
    for block in ("bonds", "angles", "dihedrals", "impropers"):
        frame[block].insert("type_id", 1 + np.arange(frame[block].n_rows, dtype=np.uint64) % 2)
    system = atv.forcefield.compile(ff, frame, units="metal")
    driver = atv.Evaluate(units="metal")
    for term in system.evaluators:
        driver.set_evaluator(term)
    driver.run(system.frame)
    for key in ("energy", "stress"):
        frame.meta[key] = system.frame.meta[key]
    for key in ("fx", "fy", "fz"):
        frame["atoms"].insert(key, system.frame["atoms"][key].copy())


def _class2():
    """Every term of the class II force field, cross terms included."""
    bond = atv.potentials.bond.Class2Coeff(1, 1.53, 13.0, -20.0, 30.0)
    angle = atv.potentials.angle.Class2Coeff(1, 1.95, 2.0, -0.5, 0.3, 0.4, 1.5, 1.52, 0.5, 0.6, 1.5, 1.52)
    # fmt: off
    dihedral = atv.potentials.dihedral.Class2Coeff(
        1, [0.03, 0.02, 0.05], [0.0, 0.1, 0.2], [0.1, 0.05, 0.02], 1.52, [0.06, 0.04, 0.03], [0.05, 0.02, 0.01],
        1.5, 1.54, [0.07, 0.03, 0.02], [0.04, 0.05, 0.01], 1.95, 1.9, 0.2, 1.95, 1.9, 0.3, 1.5, 1.54,
    )
    # fmt: on
    improper = atv.potentials.improper.Class2Coeff(1, 0.5, 0.1, 0.2, 0.3, 0.1, 1.9, 2.0, 2.1)
    return bond, angle, dihedral, improper


def _start(frame, *evaluators, units="metal", observers=(), steps=0):
    """Evaluate terms that only ``MD`` takes, optionally advancing the trajectory."""
    driver = atv.md.MD(units=units)
    driver.enable_profiling("off")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
    driver.set_neighbor(atv.neighbor.NeighborList(5.0, 0.3))
    for term in evaluators:
        driver.set_evaluator(term)
    for observer in observers:
        driver.set_observer(observer)
    driver.run(frame, steps)


def _moving_electrodes():
    return replace(
        three_atoms(),
        units="metal",
        types=np.array([1, 3, 2]),
        columns={"charge": np.zeros(3), "vx": [-1.0, 0.0, 1.0]},
    )


def _joint_electrodes(frame, want):
    joint = atv.md.DipoleElectrodeJoint(1.0, [0.0, 0.0, 0.0, 0.1])
    joint.add_electrode(1, -0.5)
    joint.add_electrode(2, 0.5)
    joint.set_rebuild_matrix_every_step(True)
    _start(frame, atv.potentials.pair.CoulCut(5.0), observers=(joint,), steps=1)


def _metad_history(frame, want):
    """Hold the history fixed while probing the slope away from the hill center."""
    system = argon()
    displacement = np.zeros_like(system.xyz)
    displacement[1] = 0.05 * (system.xyz[1] - system.xyz[0])
    cv = atv.bias.DistanceCV(1, 2)
    seed = atv.bias.Metadynamics1D(cv, 0.1, 0.2, 300, pace=3)
    _start(system.moved(displacement).frame(), seed, steps=4)
    restored = atv.bias.Metadynamics1D(cv, 0.1, 0.2, 300, pace=3)
    restored.set_history(seed.history())
    _start(frame, restored)


def _metad_multi(frame, want):
    """Probe the same joint distance-angle hill under each displacement and strain."""
    driver = atv.md.MD(units="lj")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
    bias = atv.bias.Metadynamics([atv.bias.DistanceCV(1, 2), atv.bias.AngleCV(1, 2, 3)], 0.1, [0.5, 0.5], 1, pace=1)
    driver.set_evaluator(bias)
    xyz = np.column_stack([frame["atoms"][axis] for axis in "xyz"])
    reference = three_atoms().xyz
    reference[0] = reference[1] - [1.5, 0.8, 0]
    for axis, column in zip("xyz", reference.T, strict=True):
        frame["atoms"].insert(axis, column.copy())
    driver.run(frame, 2)
    for axis, column in zip("xyz", xyz.T, strict=True):
        frame["atoms"].insert(axis, column.copy())
    driver.run(frame, 0)
    assert bias.n_hills() == 1


def _opes_1d(frame, want):
    """Freeze the same two unequal kernels for every displacement and strain."""
    driver = atv.md.MD(units="lj")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
    bias = atv.bias.OPES1D(atv.bias.DistanceCV(1, 2), 0.5, 1, 4, bias_factor=5, pace=1)
    driver.set_evaluator(bias)
    xyz = np.column_stack([frame["atoms"][axis] for axis in "xyz"])
    reference = three_atoms().xyz
    for radius, steps in ((2, 2), (2.5, 1)):
        reference[0] = reference[1] - [radius, 0, 0]
        for axis, column in zip("xyz", reference.T, strict=True):
            frame["atoms"].insert(axis, column.copy())
        driver.run(frame, steps)
    for axis, column in zip("xyz", xyz.T, strict=True):
        frame["atoms"].insert(axis, column.copy())
    driver.run(frame, 0)
    assert bias.centers() == [2, 2.5]


def _rmsd_metadynamics(frame, want):
    """Hold the same reference and one hill fixed under every displacement and strain."""
    system = argon(3)
    center = system.cell.sum(axis=1) / 2
    reference = system.moved(0.05 * (center - system.xyz)).frame()
    xyz = np.column_stack([frame["atoms"][axis] for axis in "xyz"])
    for axis in "xyz":
        frame["atoms"][axis][:] = reference["atoms"][axis]
    driver = atv.md.MD(units="metal")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
    driver.set_evaluator(atv.bias.Metadynamics1D(atv.bias.RmsdCV(reference), 0.1, 0.25, 300, pace=1))
    driver.run(frame, 2)
    for axis, column in zip("xyz", xyz.T, strict=True):
        frame["atoms"][axis][:] = column
    driver.run(frame, 0)


def _electrode_slab():
    return System(
        np.array([6, 6, 11, 17]),
        np.array([[3.3, 4.1, 1.2], [4.1, 3.8, 8.9], [3.4, 3.1, 4.4], [5.0, 4.3, 6.1]]),
        np.diag([8.0, 9.0, 12.0]),
        "metal",
        types=np.arange(1, 5),
        columns={"charge": [0.0, 0.0, 0.3, -0.2]},
    )


def _joint_slab(frame, want):
    joint = atv.md.DipoleElectrodeJoint(
        1.8, [0, 0, 0, 0.8, 0.65], 1.2, 5.0, 1e-17, boundary=atv.md.DipoleElectrodeJoint.Boundary.slab
    )
    joint.add_electrode(1, -0.35)
    joint.add_electrode(2, 0.6)
    joint.set_thole(0.65)
    _start(frame, observers=(joint,))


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


def _displacement_field(frame, want):
    field = atv.md.FixDfield(0.01, -0.02, 0.015, polarization_feedback=True)
    for k in "xyz":  # the dipole moment of the cell needs the unwrapped positions
        frame["atoms"].insert("i" + k, np.zeros(len(frame["atoms"]["x"]), dtype=np.int32))
    _start(frame, field)


def _electrode_finite_field(frame, want, *, screening=False):
    # Only the applied field contributes energy here, so check symmetry at fixed geometry.
    field = (0.08, -0.03, 0.12)
    frame["atoms"].insert("charge", np.zeros(len(frame["atoms"]["x"])))
    bo = atv.md.ConstPotBO(1.2)
    bo.add_electrode(0, 0.0)
    bo.set_neutrality("electrodes")
    bo.set_field(*field)
    if screening:
        bo.set_thomas_fermi(0.75, site_volume=[16.0] * len(frame["atoms"]["x"]))
    _start(frame, atv.md.FixEfield(*field), units="lj", observers=(bo,))


def _electrode_slab_field(frame, want):
    # Grounding the sites makes the Frame energy stationary in their charges.
    field = (0.0, 0.0, 0.5)
    frame["atoms"].insert("charge", np.zeros(len(frame["atoms"]["x"])))
    bo = atv.md.ConstPotBO(1.2, 0.4, 9, 1e-18)
    bo.add_electrode(0, 0.0)
    bo.set_field(*field)
    _start(frame, atv.md.FixEfield(*field), units="lj", observers=(bo,))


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


def _electrode_slab_hardness(frame, want):
    # At fixed voltage the differentiated energy includes the charging work once.
    types, volts = [0, 1], [-2.0, 2.0]
    bo = atv.md.ConstPotBO(1.3, 0.5, 10, 1e-20)
    for site_type, psi in zip(types, volts, strict=True):
        bo.add_electrode(site_type, psi)
    bo.set_thomas_fermi(l_tf=0.5, site_volume=[12, 16, 24])
    _start(frame, atv.md.ChargingWork(types, volts), observers=(bo,))


def _bond_harmonic_restrain(frame, want):
    # Hold the reference fixed across position and strain perturbations.
    driver = atv.Evaluate(units="metal")
    driver.set_evaluator(atv.potentials.bond.HarmonicRestrain([0.0, 2.0]))
    driver.run(chain().frame())
    driver.run(frame)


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


def _continuum_contact(frame, want):
    """Two atoms penetrate the flat top at z=5.1, one lies above it."""
    nodes, elements = molpy.Block(), molpy.Block()
    corners = np.array([[2, 1, 5.1], [6, 11, 5.1], [12, 1, 5.1], [6, 5, 1]])
    for axis, column in zip("xyz", corners.T, strict=True):
        nodes[axis] = column.copy()
        nodes["u" + axis] = np.zeros(4)
        nodes["u" + axis + "_load"] = np.zeros(4)
        nodes["u" + axis + "_held"] = np.ones(4, dtype=np.int32)
    elements["nodes"] = np.array([[0, 1, 2, 3]], dtype=np.uint64)
    frame["nodes"], frame["elements"] = nodes, elements
    _start(
        frame, atv.potentials.pair.LJCut(0.0, 1.0, 5.0), units="lj", observers=(atv.multiscale.ContinuumContact(8.0),)
    )


def _attach_bar(frame, load=0.0):
    """Springs from the atoms to points of a stretched bar along x."""
    nodes, elements = molpy.Block(), molpy.Block()
    for k, column in zip("xyz", np.transpose([[4.0, 5.0, 5.0], [8.0, 5.0, 5.0]]), strict=True):
        nodes.insert(k, column)
    nodes.insert("ux", np.array([0.2, 0.0]))
    nodes.insert("ux_load", np.array([load, 0.0]))
    nodes.insert("ux_held", np.array([0, 1], dtype=np.int32))
    elements.insert("nodes", np.array([[0, 1]], dtype=np.uint64))
    frame["nodes"], frame["elements"] = nodes, elements
    segment = atv.finite_element.LinearSegment()
    atv.multiscale.add_ties(frame, segment, [1, 2, 3], [[x, 5.0, 5.0] for x in (4.1, 6.0, 7.8)])
    return segment


def _continuum_static(frame, want):
    fem = atv.finite_element
    problem = fem.StaticProblem()
    problem.set_element(_attach_bar(frame, load=0.5))
    problem.set_weak_form(fem.AxialBar(8.0))
    problem.set_linear_solver(fem.BandCholesky())
    coupling = atv.multiscale.StaticContinuumTie(problem, 5.0)
    if FORCE in want:
        coupling.calc_forces(frame)
    else:
        coupling.calc_energy(frame)


def _tied_atoms(frame, want):
    segment = _attach_bar(frame)
    solid = atv.multiscale.ElasticSolid(1.5)
    solid.set_element(segment)
    solid.set_weak_form(atv.finite_element.AxialBar(8.0))
    _start(
        frame, atv.potentials.pair.LJCut(0.0, 1.0, 5.0), units="lj", observers=(solid, atv.multiscale.ContinuumTie(5.0))
    )


def _tet4_nodal(frame, want):
    """Apply the two relative z positions as loads on unequal tetrahedra."""
    fe = atv.finite_element
    z = frame["atoms"]["z"]
    load = np.array([z[0] - z[1], z[2] - z[1]])
    nodes, elements = molpy.Block(), molpy.Block()
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -2]], dtype=float)
    for axis, pos in zip("xyz", points.T, strict=True):
        nodes[axis] = pos.copy()
        nodes[f"u{axis}"] = np.zeros(5)
        nodes[f"u{axis}_held"] = np.ones(5, dtype=np.int32)
        nodes[f"u{axis}_load"] = np.zeros(5)
    nodes["uz_held"] = np.array([1, 1, 1, 0, 0], dtype=np.int32)
    nodes["uz_load"] = np.r_[np.zeros(3), load]
    elements["nodes"] = np.array([[0, 1, 2, 3], [0, 2, 1, 4]], dtype=np.uint64)
    frame["nodes"], frame["elements"] = nodes, elements
    problem = fe.StaticProblem(tol=1e-10)
    problem.set_element(fe.LinearTetrahedron())
    problem.set_weak_form(fe.Elasticity(1.499, 0.499, fe.VolumetricStrain.Nodal))
    problem.set_linear_solver(fe.BandCholesky())
    problem.run(frame)
    # At stationarity Π = -fᵀu/2 and -dΠ/dz = (df/dz)ᵀu.
    up, um = frame["nodes"]["uz"][3:]
    frame.meta["energy"] = -0.5 * (load[0] * up + load[1] * um)
    if FORCE in want:
        frame["atoms"]["fx"] = np.zeros(3)
        frame["atoms"]["fy"] = np.zeros(3)
        frame["atoms"]["fz"] = np.array([up, -up - um, um])


def _j2_plasticity(frame, want):
    """Differentiate one tensile plastic increment from the virgin state."""
    fem = atv.finite_element
    x = frame["atoms"]["x"]
    strain = 0.001 * (x[2] - x[0])
    element = fem.LinearTetrahedron()
    nodes, elements, points = molpy.Block(), molpy.Block(), molpy.Block()
    for axis, position in zip("xyz", element.nodes().T, strict=True):
        nodes[axis] = position.copy()
        nodes["u" + axis] = strain * position if axis == "x" else np.zeros(4)
        nodes[f"u{axis}_held"] = ((position == 0) | (axis == "x")).astype(np.int32)
        nodes[f"u{axis}_load"] = np.zeros(4)
    elements["nodes"] = np.arange(4, dtype=np.uint64).reshape(1, 4)
    for suffix in ("xx", "yy", "zz", "xy", "yz", "xz"):
        points["plastic_" + suffix] = np.zeros(1)
    points["equivalent_plastic_strain"] = np.zeros(1)
    frame["nodes"], frame["elements"], frame["j2"] = nodes, elements, points
    young, initial, hardening = 200000, 200, 20000
    problem = fem.J2Plasticity(young, 0.3, initial, hardening)
    problem.set_element(element)
    problem.set_linear_solver(fem.BandCholesky())
    problem.run(frame)
    stress = frame["j2"]["stress_xx"][0]
    alpha = frame["j2"]["equivalent_plastic_strain"][0]
    # The minimized incremental potential includes dissipation Y Δα.
    volume = 1 / 6
    frame.meta["energy"] = volume * (stress**2 / (2 * young) + hardening * alpha**2 / 2 + initial * alpha)
    if FORCE in want:
        frame["atoms"]["fx"] = volume * stress * np.array([0.001, 0, -0.001])
        frame["atoms"]["fy"] = np.zeros(3)
        frame["atoms"]["fz"] = np.zeros(3)


def _thin_shell(frame, want):
    """Minimize qᵀ K q / 2 − fᵀ q with f = P (R − R0) on a clamped strip."""
    fem = atv.finite_element
    position = np.column_stack([frame["atoms"][k] for k in "xyz"])
    # Consistent reduced units. P has units of force per length.
    coupling = np.array([5.0, 5.0, 0.25])
    load = coupling * (position - [[4, 5, 5], [6, 5, 5], [8, 5, 5]])
    nodes, elements = molpy.Block(), molpy.Block()
    nodes["x"] = np.repeat([0.0, 1.0], 3)
    nodes["y"] = np.tile([0.0, 0.5, 1.0], 2)
    nodes["z"] = np.zeros(6)
    for j, name in enumerate(("ux", "uy", "uz", "slope_x", "slope_y")):
        nodes[name] = np.zeros(6)
        nodes[name + "_held"] = np.array([1, 1, 1, 0, 0, 0], dtype=np.int32)
        nodes[name + "_load"] = np.r_[np.zeros(3), load[:, j]] if j < 3 else np.zeros(6)
    elements["nodes"] = np.array([[0, 3, 4], [0, 4, 1], [1, 4, 5], [1, 5, 2]], dtype=np.uint64)
    frame["nodes"], frame["elements"] = nodes, elements
    problem = fem.StaticProblem(tol=1e-10)
    problem.set_element(fem.LinearTriangle())
    problem.set_weak_form(fem.ThinShell(11250, 0.25, 0.1))
    problem.set_linear_solver(fem.BandCholesky())
    problem.run(frame)
    # At equilibrium Kq = f, so the potential is −fᵀq/2 and stationarity gives F = Pᵀq.
    q = np.column_stack([frame["nodes"]["u" + k][3:] for k in "xyz"])
    frame.meta["energy"] = float(-0.5 * np.vdot(load, q))
    if FORCE in want:
        for k, column in zip("xyz", (coupling * q).T, strict=True):
            frame["atoms"].insert("f" + k, column.copy())


def _rigid_plane_contact(frame, want):
    """Vary plane position inside closure. The contact reaction is dU/dh."""
    fem = atv.finite_element
    z = frame["atoms"]["z"]
    offset = -0.01 + 0.01 * (z[0] - z[1])
    nodes, elements = molpy.Block(), molpy.Block()
    nodes["x"] = np.arange(3, dtype=float)
    nodes["y"] = np.zeros(3)
    nodes["z"] = np.zeros(3)
    nodes["ux"] = np.array([0.0, 0.0, -0.03])
    nodes["ux_load"] = np.zeros(3)
    nodes["ux_held"] = np.array([0, 0, 1], dtype=np.int32)
    nodes["contact_candidate"] = np.array([1, 0, 0], dtype=np.int32)
    elements["nodes"] = np.array([[0, 1], [1, 2]], dtype=np.uint64)
    frame["nodes"], frame["elements"] = nodes, elements
    problem = fem.StaticProblem(tol=1e-11)
    problem.set_element(fem.LinearSegment())
    problem.set_weak_form(fem.AxialBar(200))
    problem.set_linear_solver(fem.BandCholesky())
    problem.set_contact(fem.RigidPlane((1, 0, 0), offset))
    problem.run(frame)
    # Two unit segments, each storing EA (Δu)² / (2 Δx).
    frame.meta["energy"] = float(100 * np.sum(np.diff(frame["nodes"]["ux"]) ** 2))
    if FORCE in want:
        reaction = frame["nodes"]["contact_fx"][0]
        frame["atoms"].insert("fx", np.zeros(3))
        frame["atoms"].insert("fy", np.zeros(3))
        frame["atoms"].insert("fz", np.array([-0.01, 0.01, 0]) * reaction)


def _brick_mesh(frame, want):
    """Uniform axial traction q on a clamped prism at zero Poisson ratio."""
    q = float(frame["atoms"]["x"][1] - frame["atoms"]["x"][0])
    length, width, height, young = 3.0, 2.0, 1.0, 100.0
    area = width * height
    # Uniform strain q/E minimizes the potential for every q.
    frame.meta["energy"] = -(q**2) * area * length / (2 * young)
    if FORCE not in want:
        return

    fem = atv.finite_element
    element = fem.QuadraticHexahedron()
    counts = (3, 2, 2)
    fem.add_brick_mesh(frame, element, counts, (0, 0, 0), (length, width, height))
    nodes = frame["nodes"]
    x = nodes["x"]
    rows = frame["elements"]["nodes"]
    p = np.zeros_like(x)
    face_area = area / (counts[1] * counts[2])
    for face in element.faces():
        end = np.all(x[rows[:, [node for node, _ in face]]] == length, axis=1)
        for node, share in face:
            np.add.at(p, rows[end, node], face_area * share)
    for axis in "xyz":
        nodes["u" + axis] = np.zeros_like(x)
        nodes[f"u{axis}_held"] = (x == 0).astype(np.int32)
        nodes[f"u{axis}_load"] = q * p if axis == "x" else np.zeros_like(x)
    problem = fem.StaticProblem(tol=1e-10)
    problem.set_element(element)
    problem.set_weak_form(fem.Elasticity(young, 0))
    problem.set_linear_solver(fem.BandCholesky())
    problem.run(frame)
    # At equilibrium -dΠ/dq = pᵀu, including the negative corner shares.
    work = float(p @ frame["nodes"]["ux"])
    frame["atoms"].insert("fx", np.array([-work, work, 0.0]))
    frame["atoms"].insert("fy", np.zeros(3))
    frame["atoms"].insert("fz", np.zeros(3))


def _euler_bernoulli_beam(frame, want):
    """A clamped beam driven by a tip moment M linear in the atomic y coordinates."""
    weights = np.array([1.0, -2.0, 1.0])
    moment = float(weights @ frame["atoms"]["y"])
    length, rigidity = 2.0, 10.0
    # Minimized potential in reduced units, with tip rotation ML/EI.
    frame.meta["energy"] = -(moment**2) * length / (2 * rigidity)
    if FORCE not in want:
        return

    fem = atv.finite_element
    nodes, elements = molpy.Block(), molpy.Block()
    nodes["x"] = np.array([0.0, length / 2, length])
    nodes["y"] = np.zeros(3)
    nodes["z"] = np.zeros(3)
    for field in ("ux", "uy", "rotation_z"):
        nodes[field] = np.zeros(3)
        nodes[field + "_held"] = np.array([1, 0, 0], dtype=np.int32)
        nodes[field + "_load"] = np.array([0.0, 0.0, moment if field == "rotation_z" else 0.0])
    elements["nodes"] = np.array([[0, 1], [2, 1]], dtype=np.uint64)
    frame["nodes"], frame["elements"] = nodes, elements
    problem = fem.StaticProblem(tol=1e-10)
    problem.set_element(fem.LinearSegment())
    problem.set_weak_form(fem.EulerBernoulliBeam(100, rigidity))
    problem.set_linear_solver(fem.BandCholesky())
    problem.run(frame)
    # The computed tip rotation is conjugate to the applied moment.
    frame["atoms"].insert("fx", np.zeros(3))
    frame["atoms"].insert("fy", weights * frame["nodes"]["rotation_z"][2])
    frame["atoms"].insert("fz", np.zeros(3))


def _enhanced_hex8(frame, want, solver=None):
    """A clamped brick under an end couple controlled by three y coordinates."""
    weights = np.array([1.0, -2.0, 1.0])
    q = float(weights @ frame["atoms"]["y"])
    # Pure bending at zero Poisson ratio, with a unit square cross section.
    length, young, inertia = 2.0, 100.0, 1.0 / 12
    frame.meta["energy"] = -(q**2) * length / (2 * young * inertia)
    if FORCE not in want:
        return

    fem = atv.finite_element
    element = fem.LinearHexahedron(strain=fem.HexahedronStrain.Enhanced)
    xyz = element.nodes() * [length, 1, 1]
    p = (xyz[:, 0] == length) * (0.5 - xyz[:, 2])
    nodes, elements = molpy.Block(), molpy.Block()
    for d, axis in enumerate("xyz"):
        nodes[axis] = xyz[:, d].copy()
        nodes["u" + axis] = np.zeros(8)
        nodes[f"u{axis}_held"] = (xyz[:, 0] == 0).astype(np.int32)
        nodes[f"u{axis}_load"] = q * p if axis == "x" else np.zeros(8)
    elements["nodes"] = np.arange(8, dtype=np.uint64).reshape(1, 8)
    frame["nodes"], frame["elements"] = nodes, elements
    problem = fem.StaticProblem()
    problem.set_element(element)
    problem.set_weak_form(fem.Elasticity(young, 0))
    problem.set_linear_solver(fem.BandCholesky() if solver is None else solver)
    problem.run(frame)
    # For the nodal load q p, the end rotation p^T u is -dV/dq.
    rotation = float(p @ frame["nodes"]["ux"])
    frame["atoms"].insert("fx", np.zeros(3))
    frame["atoms"].insert("fy", weights * rotation)
    frame["atoms"].insert("fz", np.zeros(3))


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


def _rpmd(frame, want):
    """Moving both beads together differentiates the mean physical energy."""
    other = frame.copy()
    other["atoms"]["x"][:] += 0.05
    ring = atv.path.Rpmd(2, 120, 0.001, units="metal")
    ring.set_evaluator(atv.potentials.pair.LJCut(0.0104, 3.4, 8.5))
    ring.set_neighbor(atv.neighbor.NeighborList(8.5, 0.3))
    ring.initialize([frame.copy(), other])
    ring.run(frame, 0)


def pb_dielectric():
    """Increasing solvent edge coefficients decreases bᵀ A⁻¹ b at fixed grounded boundaries."""
    for solvent in (2, 5, 20, 78.5):
        frame = polar_water().frame()
        method = atv.potentials.PbMolecular(
            [1.5, 1.2],
            [31] * 3,
            [-8.0] * 3,
            0.5,
            solute_dielectric=2,
            solvent_dielectric=solvent,
            solvent_probe=1.4,
            ion_probe=2,
            kappa=0,
        )
        method.calc_energy(frame)
        yield f"dielectric {solvent}", frame.meta["energy"]


def cpcm_ks_basis(charge):
    """Polarize water or its doublet cation with a fixed cavity and XC grid."""
    for basis in ("6-31G", "6-31G*"):
        method = atv.scf.UKSCPCM(basis, 5, 4, "PBE", charge=charge) if charge else atv.scf.RKSCPCM(basis, "PBE")
        method.set_grid("Fine")
        method.set_convergence(1e-11, residual=1e-9)
        frame = water().frame()
        assert method.calc_energy(frame).converged
        yield basis, frame.meta["energy"]


def paw_cutoff():
    """Nested plane-wave spaces with fixed PAW augmentation and XC grids."""
    cell = System(np.array([2]), np.zeros((1, 3)), np.eye(3) * (4.5 / 1.8897261245650618))
    provider = atv.pw.PawPseudopotential(str(Path(__file__).resolve().parents[1] / "tests/data/pw/He.paw.UPF"))
    for cutoff in (12, 20, 32):
        method = atv.pw.PW(potentials=[provider], ecut_ry=cutoff, ecutrho_ry=400, rounded_pw92=True)
        method.set_grid([32] * 3)
        method.set_convergence(1e-7)
        method.set_mixing(0.25, 8)
        frame = cell.frame()
        assert method.calc_energy(frame).converged
        yield f"{cutoff} Ry", frame.meta["energy"]


def _projected_bands(frame):
    si = atv.pw.UpfPseudopotential(str(Path(__file__).resolve().parents[1] / "tests/data/pw/Si_lda_nc.upf"))
    method = atv.pw.PW(potentials=[si], ecut_ry=15, xc="PZ81")
    method.set_grid([32] * 3)
    method.set_mixing(0.4)
    method.set_convergence(1e-8)
    return atv.pw.ProjectedBands().compute(method, frame).energy_ha * HARTREE


def pw_mp3():
    upf = Path(__file__).resolve().parents[1] / "tests/data/pw/Si_lda_nc.upf"
    method = atv.pw.PW(potentials=[atv.pw.UpfPseudopotential(str(upf))], ecut_ry=10, xc="LSDA")
    method.set_k_points(atv.pw.MonkhorstPack((2, 2, 2), gamma_centered=True, time_reversal=False))
    method.set_smearing("methfessel_paxton", width_ry=0.15, order=3)
    method.set_extra_bands(16)
    method.set_grid([24] * 3)
    method.set_convergence(1e-10)
    method.set_max_iter(200)
    return method


def silicon_pw(volume, nx=2, *, ecut_ry=20, density_factor=None, xc="PBE", offsets=None):
    """Scale the cutoff with volume so uniform strain leaves the plane-wave basis unchanged."""
    cutoff = ecut_ry * (silicon_cell().volume / volume) ** (2 / 3)
    pw = atv.pw.PW(
        potentials=[atv.pw.GthPseudopotential(14, "GTH-PBE-q4")],
        ecut_ry=cutoff,
        ecutrho_ry=None if density_factor is None else density_factor * cutoff,
        xc=xc,
    )
    if offsets is None:
        pw.set_k_points(atv.pw.MonkhorstPack((nx, 2, 2), gamma_centered=True))
    else:
        pw.set_k_points(atv.pw.MonkhorstPack((nx, 2, 3), offsets=offsets))
    pw.set_convergence(1e-10)
    pw.set_max_iter(100)
    return pw


def _bare_coulomb_ions():
    # In hydrogen_cell the nearest orbital or density shell is over 0.024 Ry
    # away in wavefunction cutoff units, beyond all sampled strains.
    pw = atv.pw.PW(potentials=[atv.pw.CoulombIon(1)], ecut_ry=31.73, xc="PBE", rounded_pw92=True)
    pw.set_grid((64, 64, 64))
    pw.set_mixing(0.35)
    pw.set_convergence(1e-10)
    pw.set_max_iter(250)
    return pw


def _pw(frame, want, *, xc="PBE", offsets=None):
    evaluator(lambda: silicon_pw(frame.box.volume(), xc=xc, offsets=offsets))(frame, want)


_TS_GRID = 32


def _ts_cell():
    """Displace the second sublattice by one reduced-grid interval.

    Center both sites on quadrature points so a small strain does not
    move a shell through the hard cutoff of the free-atom density.
    """
    cell = silicon_cell()
    cell.xyz[1] = cell.cell @ [0.25 + 2 / _TS_GRID, 0.25, 0.25]
    return cell


def _pw_ts(frame, want):
    """Keep the reciprocal basis and the Hirshfeld quadrature fixed under uniform strain."""

    def make():
        cutoff = 12 * (silicon_cell().volume / frame.box.volume()) ** (2 / 3)
        si = atv.pw.UpfPseudopotential(str(Path(__file__).resolve().parents[1] / "tests/data/pw/Si_nlcc.upf"))
        method = atv.pw.PW(potentials=[si], ecut_ry=cutoff, xc="PBE", dispersion=atv.pw.TS())
        method.set_k_points(atv.pw.MonkhorstPack((2, 1, 1), gamma_centered=True, time_reversal=False))
        method.set_grid([_TS_GRID] * 3)
        method.set_mixing(0.25)
        method.set_convergence(1e-10)
        method.set_max_iter(150)
        return method

    evaluator(make)(frame, want)


def _gapw(frame, *, pbe_xc=False):
    atoms = frame["atoms"]
    tags = np.asarray(atoms["tag"], dtype=np.int32)
    z = np.asarray(atoms["atomic_number"], dtype=np.float64)
    density = molpy.Block()
    density.insert("tag", tags.copy())
    for key in ("i", "j"):
        density.insert(key, np.zeros_like(tags))
    density.insert("hard", z * 0.8)
    density.insert("soft", z * 0.3)
    frame["gapw"] = density
    kinds = [atv.gpw.GapwKind(number, [(0, 0.5)], number, 2.0, 1.0, 0) for number in (1, 8)]
    method = atv.gpw.GpwDft([], 600, "PBE", density_treatment="GAPW")
    method.set_gapw_augmentation(kinds, term=atv.gpw.GapwTerm.pbe_xc if pbe_xc else atv.gpw.GapwTerm.hartree)
    method.build(frame)
    return method.calc_energy(frame).energy_ha * HARTREE


def _periodic_dimer():
    """An off-axis dimer with nonzero forces in both singlet and triplet states."""
    return System(np.ones(2, dtype=int), np.array([[0.12, 0.17, 0.19], [0.32, 0.29, 0.91]]), np.eye(3) * 2.2)


def _krhf():
    method = atv.scf.KRHF("STO-3G", tol=1e-11)
    method.set_k_points(atv.scf.MonkhorstPack((2, 1, 1), time_reversal=False))
    return method


def _gapw_rks(frame):
    method = atv.gpw.GapwRks(600)
    method.build(frame)
    return method.calc_energy(frame).energy_ha * HARTREE


def _periodic_stress(unrestricted):
    method = atv.scf.KUHF("STO-3G", 4, 0, tol=1e-11) if unrestricted else _krhf()
    if unrestricted:
        method.set_k_points(atv.scf.MonkhorstPack((2, 1, 1), time_reversal=False))
    method.set_fft_mesh((19, 21, 23))
    return method


def spherical_hf(ion):
    reference = atv.scf.UHF("def2-SVP", 5, 4, charge=1, max_iter=200) if ion else atv.scf.RHF("def2-SVP", max_iter=200)
    reference.set_convergence(1e-11, 1e-8)
    reference.set_init_guess("minao")
    return reference


def _gpw(dispersion=None, *, cutoff_ry=400):
    method = atv.gpw.GpwDft([atv.gpw.Kind(1, "DZV-GTH-PADE", "GTH-PBE-q1")], cutoff_ry, "PBE")
    method.set_convergence(1e-9, residual=1e-8)
    method.set_dispersion(dispersion)
    return method


def _gpw_h2_plus():
    method = _gpw(cutoff_ry=600)
    method.set_local_pp_on_grid(False)
    method.set_eps_default(1e-12)
    method.set_charge(1)
    method.set_spin(1, 0)
    return method


def _gpw_mlwf(frame, _want):
    method = _gpw()
    method.set_grid(1, 40)
    method.set_local_pp_on_grid(False)
    method.set_eps_default(1e-12)
    method.build(frame)
    w = atv.gpw.PeriodicWannier()
    w.set_max_iter(1000)
    w.set_convergence(1e-9)
    centers, spreads = [], []
    for projected in (False, True):
        if projected:
            w.set_projection(1.0, [[np.mean(frame["atoms"][axis]) for axis in "xyz"]])
        else:
            w.set_projection(None)
        result = w.compute(method, frame)
        assert result.scf_converged and result.converged and result.n_wann == 1
        centers.append(result.centers[0])
        spreads.append(result.total_spread)
    return np.array(centers), np.array(spreads)


def _gpw_u_gap(frame):
    shell = atv.gpw.GaussianBasisSet(
        1,
        0,
        [1],
        [8.3744350009, 1.8058681460, 0.4852531032, 0.1658235797],
        [[-0.0238943732], [-0.1397943259], [-0.2530970874], [-0.6955307423]],
    )
    h = atv.gpw.Kind(1, atv.gpw.GaussianBasis(1, "SZV-GTH-PADE", [shell]), "GTH-PBE-q1")
    method = atv.gpw.GpwDft([h], 400, "PBE")
    method.set_convergence(1e-9, residual=1e-8)
    method.set_spin(1, 1)
    method.set_plus_u([atv.gpw.PlusU(1, 0, 1.0, atv.gpw.PlusUProjector.NetMulliken)])
    method.set_local_pp_on_grid(False)
    method.build(frame)
    bands = atv.gpw.Bands()
    bands.set_path([(0, 0, 0), (0.5, 0, 0)])
    result = bands.compute(method, frame)
    assert result.scf_converged and result.gap_ha > 0
    return result.gap_ha * HARTREE


def _gpw_custom_kind():
    shells = atv.gpw.GaussianBasisSet(
        1,
        0,
        [2],
        [8.3744350009, 1.8058681460, 0.4852531032, 0.1658235797],
        [[-0.0238943732, 0], [-0.185, 0], [-0.2530970874, 0], [-0.6955307423, 1]],
    )
    basis = atv.gpw.GaussianBasis(1, "trial", [shells])
    channel = atv.gpw.GthNonlocalChannel(0, 0.35, [[0.2, -0.075], [-0.075, 0.1]])
    potential = atv.gpw.GthPotential(1, "trial", 1, 0.2, [-4.17890044, 0.72446331], [channel])
    method = atv.gpw.GpwDft([atv.gpw.Kind(1, basis, potential)], 400, "PBE")
    method.set_local_pp_on_grid(False)
    method.set_eps_default(1e-12)
    method.set_convergence(1e-10, residual=1e-10)
    return method


def typed_argon():
    """The 4.35 Å cutoff lies between shells ending at 4.01 Å and starting at 4.72 Å."""
    cell = argon()
    return System(cell.numbers, cell.xyz, cell.cell, cell.units, types=np.arange(len(cell.numbers)) % 2)


def anchored_well():
    return System(
        np.ones(4, dtype=int),
        np.array([[7.25, 8, 8], [4, 8, 8], [6, 8, 8], [10, 8, 8]]),
        units="metal",
        columns={"fixed": np.array([0, 1, 1, 1], dtype=np.int32)},
        topology={"bonds": [[0, 1], [0, 2], [0, 3], [2, 3]]},
    )


def anchored_lj():
    x = 0.25 - np.sqrt(2 ** (1 / 3) - 1)
    return System(
        np.full(3, 18),
        np.array([[0.25, 3, 4], [0.25, 5, 4], [x, 4, 4]]),
        np.eye(3) * 8,
        "metal",
        columns={"fixed": np.array([1, 1, 0], dtype=np.int32)},
    )


def neb_lj(frame, _want):
    end = frame.copy()
    mobile = np.asarray(frame["atoms"]["fixed"]) == 0
    end["atoms"]["x"] = np.asarray(frame["atoms"]["x"]) + 2 * np.sqrt(2 ** (1 / 3) - 1) * mobile
    band = atv.path.NEB(end, 5, 2.0, climb_after=0, ftol=1e-10)
    band.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    band.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5))
    band.run(frame, 5)
    assert band.converged and band.climbing_image == 2
    peak = band.images[band.climbing_image]
    frame.meta["energy"] = peak.meta["energy"]
    for key in ("fx", "fy", "fz"):
        frame["atoms"][key] = np.asarray(peak["atoms"][key])


def _dimer_step(frame, _want):
    # One and two isolated bonds both take an uncapped half-force step.
    search = atv.path.Dimer(dR=0.5, rot_tol=1e-12)
    search.set_evaluator(atv.potentials.bond.Harmonic([0.0, 0.125], [0.0, 0.0]))
    assert search.run(frame, 1) == 1
    assert not search.converged


def fixed_dimer(frame, want):
    """Stationarity cancels the free-coordinate term in the relaxed energy derivative."""
    atoms = frame["atoms"]
    axes = molpy.Block()
    axes.insert("tag", np.asarray(atoms["tag"][:1], dtype=np.int32))
    for key in "xyz":
        axes.insert("fixed_" + key, np.array([int(key == "z")], dtype=np.int32))
    frame["fixed_axes"] = axes
    initial = np.column_stack([atoms[k] for k in "xyz"])

    def quadratic(image):
        sites = image["atoms"]
        r = np.column_stack([sites[k] for k in "xyz"])
        np.testing.assert_array_equal(r[1:], initial[1:])
        assert r[0, 2] == initial[0, 2]
        x, y, z = r[0] - r[1] - (4, -0.25, 0)
        image.meta["energy"] = float(-x * x + y * y - 3 * z * z + 3 * z)
        for key, value in zip("xyz", (2 * x, -2 * y, 6 * z - 3), strict=True):
            sites["f" + key] = np.array([value, -value, 0.0, 0.0])

    search = atv.path.Dimer(seed=42, rot_tol=1e-10, f_tol=1e-10)
    search.set_evaluator(quadratic)
    search.run(frame, 20)
    assert search.converged


def fixed_band(method):
    def solve(frame, want):
        atoms = frame["atoms"]
        fixed = np.asarray(atoms["fixed"])
        locked = fixed == 1
        # The last bond joins two anchors, so the peak has a nonzero extensive energy.
        frame["bonds"]["type_id"] = np.tile(np.array([1, 2, 2, 2], dtype=np.uint64), len(fixed) // 4)
        end = frame.copy()
        end["atoms"]["x"] = np.asarray(atoms["x"]) + 1.5 * ~locked
        bond = atv.potentials.bond
        term = bond.Class2([bond.Class2Coeff(1, 4, -2, 0, 1), bond.Class2Coeff(2, 2, 0.25, 0, 0)])
        if method in ("string", "growing-string"):
            if method == "growing-string":
                spacing = 1.5 * np.sqrt(np.count_nonzero(~locked)) / 8
                band = atv.path.GrowingString(spacing, f_tol=1e-10)
            else:
                band = atv.path.StringMethod(9, f_tol=1e-10)
            band.set_evaluator(term)
            band.run(frame, end)
            assert band.n_images == 9
            images = [band.image(i) for i in range(band.n_images)]
        else:
            band = atv.path.NEB(end, 9, 2.0, ftol=1e-10)
            band.set_evaluator(term)
            band.run(frame, 100)
            images = band.images
        assert band.converged
        for image in images:
            np.testing.assert_array_equal(image["atoms"]["fixed"], fixed)
            for k in "xyz":
                assert np.asarray(image["atoms"][k])[locked].tobytes() == np.asarray(atoms[k])[locked].tobytes()
        peak = max(images, key=lambda image: image.meta["energy"])
        frame.meta["energy"] = peak.meta["energy"]
        for k in ("fx", "fy", "fz"):
            atoms[k] = np.asarray(peak["atoms"][k])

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


def _hremd_system():
    return System(
        np.full(2, 18),
        np.array([[4.0, 4.0, 4.0], [6.2, 6.7, 4.8]]),
        np.eye(3) * 20,
        "metal",
        topology={"bonds": [[0, 1]]},
    )


def _exchange_slot(frame, _want, *, hamiltonian):
    """Freeze the drift so that the receiving slot's forces differentiate the displaced input."""
    if hamiltonian:
        ladder = atv.path.HRemd(1, 2, 3.0, [0.2, 0.4], 120.0, 1e-20, 1, 11, 1.0, units="metal")
    else:
        ladder = atv.md.Remd([120.0, 180.0], 1e-20, 1, 11, 1.0, units="metal")
        ladder.set_evaluator(atv.potentials.bond.Harmonic([0, 0.2], [0, 3.0]))
    ladder.run(frame, 1)
    slot = ladder.replica(1)
    frame["atoms"] = slot["atoms"]
    frame.meta["energy"] = slot.meta["energy"]


def _hremd_soft(frame, _want):
    """Follow the displaced walker from the right slot into the left on a guaranteed swap."""
    h = atv.path.HRemd([0.6, 1.0], 120.0, 0.001, 5, 11, 0.1, units="metal")
    h.set_evaluator(atv.potentials.pair.LJSoft(0.0104, 3.4, 8.5, p=2))
    h.set_evaluator(atv.potentials.bond.Harmonic([0, 0.2], [0, 3.64]))
    h.set_neighbor(atv.neighbor.NeighborList(8.5, 0.3))
    incoming = frame.copy()
    other = _hremd_system().moved(np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0]])).frame()
    assert h.attempt(other, incoming, 0, 0.0).accepted
    frame["atoms"] = other["atoms"]
    frame.meta["energy"] = other.meta["energy"]


def switching_work(frame, _want):
    """At fixed geometry U(0) = 0, so work and the final potential share all derivatives."""
    window = atv.perturbation.SoftCorePerturbation(
        atv.potentials.pair.LJSoft(0.0104, 3.4, _SOFT_CUT, p=1),
        atv.neighbor.NeighborList(_SOFT_CUT, 0.3),
        units="metal",
    )
    frames = (frame.copy(), frame.copy(), frame)
    for step, snapshot in enumerate(frames):
        snapshot.meta["trajectory_id"] = "frozen"
        snapshot.meta["step"] = step
    result = window.switching_work(frames, (0, 0.125, 0.125, 0.5))
    frame.meta["energy"] = result.total_work


def _lj_salt():
    system = salt()
    return replace(system, types=np.where(system.numbers == 11, 1, 2))


def _lj_mixture(rule, fused):
    def pair():
        row = atv.potentials.pair.LJTypeCoeff
        # Keep both mixed cutoffs between the second and third salt shells.
        rows = [row(1, 1, 0.012, 2.4, 4.35), row(2, 2, 0.021, 2.9, 4.6)]
        if fused:
            return atv.potentials.pair.LJCutCoulLong(rows, 0.7, 5.25, mix=rule)
        return atv.potentials.pair.LJCut(rows, 5.0, mix=rule)

    if fused:
        return classical(5.25, pair, lambda: atv.longrange.KSpaceEwald(0.7, 1e-12))
    return classical(4.6, pair)


def _cell_pressure(target):
    def solve(frame, want):
        driver = atv.minimizer.Minimize(device="cpu", units="metal")
        cell = atv.minimizer.TriclinicCellRelax if len(target) == 6 else atv.minimizer.AnisotropicCellRelax
        driver.set_optimizer(cell(target=target, alpha0=0.2))
        driver.set_evaluator(atv.potentials.bond.Harmonic([0, 2], [0, 1.05]))
        driver.add_criterion(atv.minimizer.StressConverged(stol=1e-12))
        assert driver.run(frame, 3).iterations == 3

    return solve


def _sdk_mixture():
    system = argon()
    return replace(system, types=np.arange(len(system.numbers)) % 3)


def _gpw_pdos(frame):
    """First moment of the occupied hydrogen s spectrum, in eV per cell."""
    method = _gpw()
    method.set_k_points(atv.gpw.KPointList([(0, 0, 0)], weights=[1]))
    method.build(frame)
    dos = atv.gpw.Dos()
    dos.set_k_points(None)
    dos.set_shell_projection(True)
    dos.set_n_bands(method.n_occ)
    result = dos.compute(method, frame)
    assert result.shell_channels == [[1, 0]]
    np.testing.assert_allclose(result.shell_weights, 1, atol=1e-10, rtol=0)
    assert np.all(abs(np.array(result.shell_dos[0][0]) - result.dos) <= 1e-10 * np.maximum(1, result.dos))
    return 2 * HARTREE * float(np.dot(result.eigenvalues_ha[0][0], np.array(result.shell_weights[0][0])[:, 0]))


def _gpw_g0w0(frame):
    method = _gpw()
    method.set_k_points(atv.gpw.KPointList([(0, 0, 0), (0, 1 / 3, 0), (0, -1 / 3, 0)], [1, 1, 1]))
    method.build(frame)
    assert method.calc_energy(frame).converged
    result = method.g0w0(exchange=atv.gpw.G0W0Exchange.periodic)
    assert result.converged
    return result.indirect_gap_ev


def _gpw_xdm(frame):
    method = _gpw(atv.gpw.XDM([atv.gpw.XDMReference(1)]))
    method.set_nonperiodic(True)
    method.build(frame)
    return method.calc_energy(frame).e_disp * HARTREE


def _hydrogen_cluster(n):
    xyz = np.array([[1, 1, 1], [1.7, 1.2, 1.1], [2.7, 2.6, 2.5], [3.3, 2.9, 2.7]])
    return System(np.ones(n, dtype=int), xyz[:n], cell=4.2 * np.eye(3))


def _gpw_scs_mp2(frame):
    method = _gpw()
    method.build(frame)
    assert method.calc_energy(frame).converged
    return method.mp2(os_scale=1.2, ss_scale=1 / 3).e_corr * HARTREE


def _gpw_ump2(frame):
    method = _gpw()
    method.set_spin(2, 1)
    method.set_k_points(atv.gpw.MonkhorstPack((3, 1, 1), time_reversal=False))
    method.build(frame)
    assert method.calc_energy(frame).converged
    return method.mp2().e_corr * HARTREE


def _gpw_dispersion_bands(frame):
    method = _gpw(dispersion=atv.gpw.D3(becke_johnson=True))
    method.build(frame)
    bands = atv.gpw.Bands()
    bands.set_path([(0, 0, 0), (0.5, 0, 0)])
    path = bands.compute(method, frame)
    assert path.scf_converged
    return path.energy_ha * HARTREE


def _gpw_rpa(frame):
    method = _gpw()
    method.build(frame)
    reference = method.calc_energy(frame)
    assert reference.converged
    return method.direct_rpa().e_corr * HARTREE


def _embedded_hydrogen():
    return System(
        np.array([1, 1, 8, 8]),
        np.array([[0.3, 5, 5], [9.55, 5.12, 4.95], [8.25, 6.65, 5.31], [1.51, 3.4, 4.71]]),
        cell=10 * np.eye(3),
        units="metal",
        types=np.ones(4, np.uint64),
        columns={"charge": [0.0, 0.0, 0.31, -0.23], "qm": np.array([1, 1, 0, 0], np.uint64)},
    )


def _wrapped_oniom():
    return System(
        np.array([1, 8, 6, 18, 18]),
        np.array(
            [[0.69, 0.76, 0.46], [15.85, 0.40, 0.12], [13.10, 3.43, 17.65], [1.65, -1.55, 1.8], [-2.3, -0.6, 0.8]]
        ),
        cell=np.array([[16.0, 3.0, -2.0], [0.0, 17.0, 2.0], [0.0, 0.0, 18.0]]),
        units="metal",
        types=np.array([1, 2, 3, 4, 4]),
        columns={"charge": [0.24, -0.41, 0.19, -0.15, 0.09], "qm": np.array([1, 1, 0, 0, 0], np.uint64)},
        topology={"bonds": np.array([[1, 2]])},
    )


def _periodic_oniom():
    coeff = atv.potentials.pair.LJTypeCoeff
    lj = [coeff(1, 1, 0.006, 0.68), coeff(2, 2, 0.011, 0.92), coeff(3, 3, 0.009, 1.12), coeff(4, 4, 0.014, 1.45)]
    rhf = atv.scf.RHF("STO-3G", tol=1e-11)
    rhf.set_convergence(1e-11, residual=1e-8)
    return atv.semiempirical.QmmmOniom(lj, 5.5, with_coulomb=True).set_evaluator(rhf)


def _electrostatic():
    term = atv.scf.QmmmElectrostatic([], 4.0, 4.0)
    term.set_evaluator(atv.scf.RHF("STO-3G", tol=1e-11))
    return term


def _polarizable_cluster():
    return System(
        np.array([1, 2, 8, 8, 8]),
        np.array([[0, 0, 0], [1.1, -0.3, 0.4], [2.4, 1.1, -0.4], [0.25, 2.2, 0.8], [-0.6, -0.75, 2.2]]),
        units="metal",
        types=np.ones(5, np.uint64),
        columns={"charge": [0.0, 0.0, 0.23, -0.31, 0.12], "qm": np.array([1, 1, 0, 0, 0], np.uint64)},
    )


def _polarizable():
    term = atv.scf.QmmmPolarizable([], 6.0, 6.0)
    term.set_evaluator(atv.scf.NuclearSiteEvaluator())
    term.set_polarization(0.85)
    term.set_convergence(1e-12)
    return term


def _capped_water():
    return System(
        np.array([8, 1, 6, 6]),
        np.array([[0.0, 0.0, 0.0], [0.91, 0.23, -0.14], [-0.42, 1.36, 0.37], [2.54, -1.26, 1.13]]),
        cell=20 * np.eye(3),
        units="metal",
        types=np.ones(4, np.uint64),
        columns={"charge": [-0.38, 0.21, 0.29, -0.17], "qm": np.array([1, 1, 0, 0], np.uint64)},
        topology={"bonds": [[0, 2]]},
    )


def _mechanical_rks():
    term = atv.scf.QmmmMechanical([atv.potentials.pair.LJTypeCoeff(1, 1, 0.0017, 1.24)], 5.0)
    term.set_link_scale(0.65)
    ks = atv.scf.RKS("STO-3G", "PBE", tol=1e-11, max_iter=100)
    ks.set_init_guess("minao")
    ks.set_convergence(1e-11, residual=1e-8)
    ks.set_grid("Fine")
    term.set_evaluator(ks)
    return term


# The minimum of the pair energy at half coupling: a pair that crosses the cutoff there feels no force.
_SOFT_CUT = 1.75 ** (1 / 6) * 3.4
# J. Tersoff, Phys. Rev. B 38, 9902 (1988), the set Si(C).
_TERSOFF = "Si Si Si 3.0 1.0 1.3258 4.8381 2.0417 0.0 22.956 0.33675 1.3258 95.373 3.0 0.2 3.2394 3264.7"
# Kumagai et al., Comput. Mater. Sci. 39, 457 (2007).
_TERSOFF_MOD = (
    "Si Si Si 1 2.3890327 -.365 1 1 1.345797 121.00047 3.0 0.3 3.2300135 "
    "3281.5905 .93810551 0.20173476 730418.72 1000000 1 26"
)


# Illustrative elemental predictor, with no energy or momentum constraint.
_AGNI = """n_elements 1
element Si
interaction Si
generation 2
eta 2 3
gwidth 0.45
Rc 5
n_train 2
sigma 1
b 0.17
endVar
0.2 -0.3 0 1.25
-0.45 0.1 0 -0.8
"""
FORCE_SYMMETRY = "force-symmetry"
CENTER_SYMMETRY = "center-symmetry"
# Linear channels keep the derivative stencil smooth across knots. The
# cutoff lies between the third and fourth shells of the distorted salt.
_CD_EAM = """Synthetic
UNITS: metal
One-site alloy
2 A B
5 5 6 1.2 5.25
11 23 5.64 fcc
0 -1 -2 -3 -4
.6 .48 .36 .24 .12 0
17 35 5.64 fcc
0 -1.5 -3 -4.5 -6
.75 .6 .45 .3 .15 0
3 2.4 1.8 1.2 .6 0
4 3.2 2.4 1.6 .8 0
5 4 3 2 1 0
# h
3 1.2 -.7 .4 .3
"""


# Smooth synthetic ADP channels for the two labels of the salt lattice.
_ADP = """Synthetic
UNITS: metal
F, density, r*phi, u, w
2 A B
6 1 7 1 5
11 23 5.64 fcc
0 -.4 -.7 -.9 -1 -1.05
.5 .4 .3 .12 0 0 0
17 35 5.64 fcc
0 -.5 -.8 -1 -1.1 -1.15
.6 .5 .4 .16 0 0 0
0 3 1 .3 0 0 0
0 4 2 .5 0 0 0
0 5 3 .7 0 0 0
.3 .2 .1 .05 0 0 0
.4 .3 .2 .08 0 0 0
.5 .4 .3 .11 0 0 0
.08 .06 .04 .02 0 0 0
.06 .05 .03 .01 0 0 0
.09 .07 .05 .03 0 0 0
"""


# Single-span clamped cubics, with one nonzero basis product per body order.
_UF3 = (
    """#UF3 POT UNITS: metal
2B Si Si 0 3 uk
4 8
0 0 0 0 4 4 4 4
4
8 0 0 0
#
#UF3 POT UNITS: metal
3B Si Si Si 0 3 uk
8 4 4 8 8 8
0 0 0 0 8 8 8 8
0 0 0 0 4 4 4 4
0 0 0 0 4 4 4 4
4 4 4
120 0 0 0
"""
    + "0 0 0 0\n" * 15
    + "#\n"
)

_ISOLATED = frozenset({FORCE, SYMMETRY, SIZE})
_CRYSTAL = frozenset({FORCE, STRESS, SYMMETRY, SIZE})
_FF, _SQM, _HF = "ATV_BUILD_POTENTIALS", "ATV_BUILD_SEMIEMPIRICAL", "ATV_BUILD_HF"
_PAIRS = (_FF, "ATV_BUILD_NEIGHBOR")


@dataclass(frozen=True)
class Polarizability(Case):
    name: str
    system: Callable[[], System]
    tensor: Callable[[System], np.ndarray]
    needs: tuple[str, ...]


def _cation_response(system):
    method = atv.scf.UHF("STO-3G", 5, 4, charge=1, max_iter=300)
    method.set_init_guess("minao")
    method.set_convergence(1e-11, 1e-8)
    return method.polarizability(system.frame())


POLARIZABILITIES = [Polarizability("uhf-polarizability", water, _cation_response, (_HF,))]


@dataclass(frozen=True)
class ChargeFit(Case):
    name: str
    system: Callable[[], System]
    probes: np.ndarray
    charges: Callable[[System, np.ndarray], np.ndarray]
    needs: tuple[str, ...]


def _resp_two_stage(system, probes):
    frame = system.frame()
    maps = molpy.Block()
    independent = np.zeros(len(system.numbers), dtype=np.int32)
    maps.insert("group_1", independent)
    maps.insert("frozen_1", independent)
    maps.insert("group_2", np.where(system.numbers == 1, 9, 0).astype(np.int32))
    maps.insert("frozen_2", (system.numbers == 8).astype(np.int32))
    frame["resp"] = maps
    values = [0.2, 0.7, 0.65, -0.6]
    return np.array(atv.scf.RESPCharges().fit_two_stage(values, probes.tolist(), frame, 0.0))


CHARGE_FITS = [
    ChargeFit(
        "resp-two-stage",
        water,
        np.array([[3.0, 0.4, 0.0], [-1.0, -2.0, 0.3], [0.5, 2.5, -0.1], [0.2, 0.0, 2.9]]),
        _resp_two_stage,
        (_HF,),
    )
]

# fmt: off
METHODS = [
    Method("anisotropic-targets", lambda: rigid_waters(side=2), _cell_pressure((100, -50, None)), frozenset({SYMMETRY}), ("ATV_BUILD_MINIMIZER",)),
    Method("triclinic-stress-target", lambda: rigid_waters(side=2), _cell_pressure((100, -50, 20, None, 35, -70)), frozenset({SYMMETRY}), ("ATV_BUILD_MINIMIZER",)),
    Method("phonon-harmonic-thermodynamics", lambda: argon(1), energy_only(_phonon_free_energy), frozenset({SIZE}), ("ATV_BUILD_VIB",)),
    Method("fixed-axes", chain, _relax_free_axes, frozenset({FORCE}), ("ATV_BUILD_MINIMIZER",)),
    Method("coordination-cv", lambda: System(
        np.full(4, 18), np.array([[1.25, 5., 5.], [27.5, 6.25, 6.875], [3.75, 8.125, 6.25], [26.25, 7.5, 3.75]]),
        cell=30 * np.eye(3), units="metal", columns={"group_mask": np.array([1, 3, 3, 2], dtype=np.uint64)},
    ), classical(7.5, lambda: atv.bias.HarmonicBias(atv.bias.CoordinationCV(2.5, 7.5), 2.5, 1.25)),
        frozenset({FORCE, STRESS, SYMMETRY}), ("ATV_BUILD_PATH", "ATV_BUILD_EVALUATE", *_PAIRS)),
    Method("dimer", lambda: System(
        np.array([1, 1]), np.array([[0., 0., 0.], [1., 0., 0.]]),
        units="metal", topology={"bonds": np.array([[0, 1]])},
    ), _dimer_step, frozenset({SYMMETRY, SIZE}), ("ATV_BUILD_PATH", _FF)),
    Method("dimer-fixed-axes", anchored_well, fixed_dimer, frozenset({FORCE}), ("ATV_BUILD_PATH",)),
    Method("fixed-string", anchored_well, fixed_band("string"), frozenset({SIZE}), ("ATV_BUILD_PATH", "ATV_BUILD_CLASS2")),
    Method("growing-string", anchored_well, fixed_band("growing-string"), frozenset({SIZE}), ("ATV_BUILD_PATH", "ATV_BUILD_CLASS2")),
    Method("fixed-neb", anchored_well, fixed_band("neb"), frozenset({SIZE}), ("ATV_BUILD_PATH", "ATV_BUILD_CLASS2")),
    Method("neb-lj", anchored_lj, neb_lj, frozenset({SIZE}), ("ATV_BUILD_PATH", *_PAIRS)),
    Method("periodic-dihedral-hills", chain, _periodic_hill, frozenset({FORCE}), ("ATV_BUILD_PATH", "ATV_BUILD_MD")),
    Method("periodic-dihedral-umbrella", chain, classical(None, lambda: atv.bias.HarmonicBias(
        atv.bias.DihedralCV(1, 2, 3, 4), 2, -3, periodic=True)), frozenset({FORCE}), ("ATV_BUILD_PATH",)),
    # Finite optimization maps preserve independent copies. The final forces
    # differentiate the final geometry, not the input to the map.
    Method("constrained-angle", chain, _constrained_angle, frozenset({SIZE}), ("ATV_BUILD_MINIMIZER",)),
    Method("fletcher-reeves", chain, minimize(lambda: atv.minimizer.CG(formula=atv.minimizer.CGFormula.fletcher_reeves, line_search=atv.minimizer.LineSearchMode.armijo)), frozenset({SIZE}), ("ATV_BUILD_MINIMIZER",)),
    Method("lbfgs", chain, minimize(lambda: atv.minimizer.LBFGS(line_search=atv.minimizer.LineSearchMode.armijo)), frozenset({SIZE}), ("ATV_BUILD_MINIMIZER",)),
    Method("polak-ribiere", chain, minimize(lambda: atv.minimizer.CG(c2=0.25)), frozenset({SIZE}), ("ATV_BUILD_MINIMIZER",)),
    Method("qmmm-opt-electrostatic", _embedded_link, _qmmm_opt_electrostatic, frozenset({FORCE}), ("ATV_BUILD_MINIMIZER", _HF)),
    Method("remd-slot", _hremd_system, lambda f, w: _exchange_slot(f, w, hamiltonian=False), frozenset({FORCE}), ("ATV_BUILD_MD", "ATV_BUILD_PATH")),
    Method("hremd-slot", _hremd_system, lambda f, w: _exchange_slot(f, w, hamiltonian=True), frozenset({FORCE}), ("ATV_BUILD_PATH", "ATV_BUILD_MD")),
    Method("hremd-soft", _hremd_system, _hremd_soft, frozenset({FORCE}), ("ATV_BUILD_PATH", "ATV_BUILD_MD", *_PAIRS, "ATV_BUILD_EVALUATE")),
    # force fields
    Method("aim", oxygen_cage, classical(
        2.2,
        lambda: atv.potentials.pair.AsphericalIon(
            2.2, 0, atv.potentials.pair.DipolarShape(1, 1, 1),
            atv.potentials.pair.IonRadial(0, 1, 0, 0, 1, 1),
            {1: atv.potentials.pair.IonLigand(1, 1, 1, 2,
                atv.potentials.pair.IonRadial(0, 1, 0, 0, 1, 1))}, eta=2,
        ),
    ), _CRYSTAL, _PAIRS),
    Method("daim", oxygen_cage, classical(
        2.2,
        lambda: atv.potentials.pair.AsphericalIon(
            2.2, 0, atv.potentials.pair.DipolarShape(0.5287, 1.5723, 1.6838),
            atv.potentials.pair.IonRadial(970.7, 2.674, 68.2, 783, 1, 1),
            {1: atv.potentials.pair.IonLigand(37.15, 1.499, 47863, 9.921,
                atv.potentials.pair.IonRadial(2930.9, 3.906, 2, 25, 2.2, 2.2))},
        ),
    ), _CRYSTAL, _PAIRS),
    Method("rest2-typed", lambda: System(
        np.array([6, 8, 1, 6, 8, 1]),
        np.array([[1.2, 1.5, 1.7], [3.7, 1.8, 2.1], [2.1, 4.8, 2.5],
                  [4.8, 5.2, 3.2], [6.8, 2.3, 4.6], [7.6, 5.1, 5.3]]),
        np.eye(3) * 24, "metal", np.array([0, 1, 2, 0, 1, 2]),
        {"charge": np.array([0.12, -0.18, 0.06, -0.10, 0.16, -0.06]), "solute": np.array([1, 1, 1, 0, 0, 0], np.uint64)},
        {"bonds": np.array([[0, 1], [1, 2], [2, 3], [4, 5]])},
    ), lambda frame, want: atv.path.Rest2(
        300, [atv.potentials.pair.LJTypeCoeff(i, j, 0.005 + 0.001 * i, 2.1 + 0.2 * j)
              for i in range(3) for j in range(i, 3)], 9, 14.3996454784255, {1: (0.45, 2.4)},
    ).evaluate(frame, 0.25), frozenset({FORCE, STRESS, SYMMETRY}), ("ATV_BUILD_PATH", "ATV_BUILD_MD", *_PAIRS), strain="axes"),
    Method("pressure-series", argon, pressure_series, frozenset({STRESS}), ("ATV_BUILD_MD", *_PAIRS)),
    Method("addforce-virial", lambda: System(
        np.array([18, 18, 18]), np.array([[5., 6., 15.99], [11., 8., 3.], [9., 12., 7.]]),
        cell=np.array([[20., 3., -2.], [0., 18., 1.5], [0., 0., 16.]]), units="metal", types=np.array([1, 1, 2]),
        columns={"ix": np.array([-1, 2, -1], dtype=np.int32), "iy": np.array([2, -1, -2], dtype=np.int32),
                 "iz": np.array([-1, 2, 1], dtype=np.int32)},
    ), classical(None, lambda: atv.md.FixAddForce(0.5, -0.25, 0.125, 1, virial=True)), frozenset({FORCE, STRESS}), ("ATV_BUILD_MD",)),
    Method("recenter", argon, _recenter, frozenset({SYMMETRY}), ("ATV_BUILD_MD", *_PAIRS)),
    Method("lj", argon, classical(8.5, lambda: atv.potentials.pair.LJCut(0.0104, 3.4, 8.5)), _CRYSTAL, _PAIRS),
    Method("lj-cut-soft", typed_argon, classical(4.35, lambda: atv.potentials.pair.LJCutSoft(
        {(0, 0): [0.009, 3.2, 0.31], (0, 1): [0.012, 3.3, 0.62], (1, 1): [0.0104, 3.4, 1.0]},
        4.35, n=2, shift=True,
    )), _CRYSTAL, _PAIRS),
    Method("pair-born-gauss", argon, classical(4.35, lambda: atv.potentials.pair.BornGauss(85, 1.8, 0.8, 3.4, 3.6, 4.35)), _CRYSTAL, _PAIRS),
    Method("pair-morse-smooth-linear", typed_argon, classical(4.5, lambda: atv.potentials.pair.MorseSmoothLinear(
        {(0, 0): [0.0104, 1.4, 3.8, 4.2], (1, 0): [0.0124, 1.3, 3.9, 4.35], (1, 1): [0.009, 1.5, 3.7]}, 4.5,
    )), _CRYSTAL, _PAIRS),
    # E = 0.01 (r² - c²), G = -0.02. Place c between the first two shells so displacements never cross it.
    Method("pair-table-spline", argon, classical(4.35, lambda: atv.potentials.pair.Table(
        [1, 4.35], [-0.179225, 0], [-0.02, -0.087], 17, fprime=(-0.02, -0.02), interpolation="spline",
    )), _CRYSTAL, _PAIRS),
    Method("rebo", lambda: System(
        np.array([6, 6, 6, 6, 1, 1, 1]),
        np.array([[19.35, 9.8, 10.2], [.70, 9.93, 10.15], [18.60, 11.02, 10.37], [1.42, 8.71, 10.58],
                  [18.66, 8.61, 9.74], [1.21, 10.77, 9.68], [17.58, 10.82, 10.55]]),
        np.diag([20., 21., 22.]), units="metal",
    ), classical(2.0, lambda: atv.potentials.REBO()), _CRYSTAL, _PAIRS),
    Method("rpmd-triclinic", lambda: argon().strained([[0, 0.05, 0], [0, 0, 0], [0, 0, 0]]),
           _rpmd, frozenset({FORCE}), (*_PAIRS, "ATV_BUILD_MD", "ATV_BUILD_PATH")),
    Method("dispersion-d3", lambda: replace(water_box(), units="metal"), classical(5.4, lambda: atv.potentials.DispersionD3("zerom", cutoff=5.4, cn_cutoff=3.6)), frozenset({FORCE, STRESS, SYMMETRY}), _PAIRS),
    Method("reaxff-bonds", lambda: replace(water_box(), units="metal"), classical(5.0, lambda: atv.potentials.ReaxFFBonds((Path(__file__).resolve().parents[1] / "tests/data/reaxff_cho.txt").read_text(), {1: "H", 8: "O"})), _CRYSTAL, _PAIRS),
    Method("sw", silicon, classical(3.8, lambda: atv.potentials.StillingerWeber("Si")), _CRYSTAL, _PAIRS),
    Method("bond-fene-wca", lambda: replace(chain(), cell=np.diag([12., 13., 14.])),
           classical(2.5, lambda: atv.potentials.bond.Fene([2., 3.], [2., 2.5], [0., 0.1], [1., 1.5])),
           frozenset({FORCE, STRESS, SYMMETRY}), _PAIRS),
    Method("bond-fene-nm", chain, classical(None, lambda: atv.potentials.bond.FeneNM([30, 18], [2.5, 2.5], [1, 0.7], [1.55, 1.55], [14, 9.5], [7, 4.25])), _ISOLATED, (_FF,)),
    Method("bond-gaussian", chain, classical(None, lambda: atv.potentials.bond.Gaussian([
        (300., [(1., 0.4, 1.5)]), (350., [(0.75, 0.375, 1.0), (0.3125, 0.5, 1.625)]),
    ])), _ISOLATED, (_FF,)),
    Method("sw-angle-table", silicon, classical(3.8, lambda: atv.potentials.StillingerWeber(
        "Si", angle_tables={("Si",) * 3: ([0, 90, 180], [10, 0.1, 6.4], [0.2, 0.02, -0.16], 129, "spline", (-0.002, -0.002))},
    )), _CRYSTAL, _PAIRS),
    Method("bond-harmonic-restrain", lambda: replace(
        chain(), cell=np.diag([12., 13., 14.]), xyz=chain().xyz * [1.1, 0.9, 1.2] + 2,
    ), _bond_harmonic_restrain, frozenset({FORCE, STRESS}), (_FF,)),
    *(Method("bond-harmonic-shift" + ("-cut" if cut else ""), lambda: replace(
        chain().moved([2, 2, 2]), cell=np.diag([12., 13., 14.]),
    ), classical(None, lambda cut=cut: atv.potentials.bond.HarmonicShift(
        [0., 2.], [0., 1.3], [1., 1.55], truncate=cut,
    )), frozenset({FORCE, STRESS}), (_FF,)) for cut in (False, True)),
    Method("angle-dipole", lambda: replace(point_dipoles(), topology={"angles": np.array([[0, 1, 2]])}),
           classical(None, lambda: atv.potentials.angle.Dipole([0.0, 2.1], [0.0, np.deg2rad(63)])), frozenset({FORCE}), (_FF,)),
    Method("angle-mm3", chain, classical(None, lambda: atv.potentials.angle.MM3([0.0, 2.5], [0.0, 1.95])), frozenset({SYMMETRY, SIZE}), (_FF,)),
    Method("dihedral-table-cut", lambda: replace(chain().moved([2, 2, 2]), cell=np.diag([12., 13., 14.])), classical(
        None, lambda: atv.potentials.dihedral.TableCut([[0., 1.4, 3., 5.]] * 2, [[.12, .05, .16, .21]] * 2,
        [[], []], 128, [.8, .73], [1.2, 1.4], [2.7, 2.9], spline=True),
    ), frozenset({FORCE, STRESS}), (_FF,)),
    Method("bond-mm3", chain, classical(None, lambda: atv.potentials.bond.MM3([2.0, 3.5], [1.5, 1.6])), _ISOLATED, (_FF,)),
    Method("bond-nonlinear", chain, classical(None, lambda: atv.potentials.bond.Nonlinear([2.0, 3.5], [1.5, 1.6], [1.5, 1.75])), _ISOLATED, (_FF,)),
    Method("bond-squared-distance", chain, classical(None, lambda: atv.potentials.bond.SquaredDistance([0.0, 2.0], [0.0, 1.53])), _ISOLATED, (_FF,)),
    Method("bond-table-spline", lambda: replace(
        chain(), cell=np.diag([12., 13., 14.]), xyz=chain().xyz + 2,
    ), classical(None, lambda: atv.potentials.bond.Table(
        [[1., 2., 3.]] * 2, [[0., 1., 8.]] * 2, [[0., -3., -12.]] * 2, 7,
        fp=[(0., -12.)] * 2, interpolation="spline",
    )), frozenset({FORCE, STRESS}), (_FF,)),
    Method("rrho-springs", chain, classical(None, lambda: atv.potentials.bond.Harmonic([0.0, 2.0], [0.0, 0.0])), _ISOLATED, (_FF,)),
    Method("bonded", chain, classical(
        4.0,
        lambda: atv.potentials.bond.Harmonic([0.0, 15.0], [0.0, 1.53]),
        lambda: atv.potentials.angle.Harmonic([0.0, 2.5], [0.0, 1.95]),
        lambda: atv.potentials.dihedral.Fourier([[], [atv.potentials.dihedral.TorsionTerm(0.06, 3, 0.0), atv.potentials.dihedral.TorsionTerm(0.02, 1, 0.0)]]),
    ), _ISOLATED, _PAIRS),
    Method("nanotube-stretch", lambda: System(
        np.full(3, 6), np.array([[3., 5., 6.], [16.5, 7., 9.], [30., 8., 10.]]),
        cell=np.diag([72., 80., 96.]), units="metal", topology={"bonds": np.array([[0, 1], [1, 2]])},
    ), classical(18., lambda: atv.potentials.bond.NanotubeStretch([(32., 14.), (10, 10, 14.)])), _CRYSTAL, _PAIRS),
    Method("martini3", _martini3_beads, _martini3, frozenset({FORCE, SYMMETRY}), _PAIRS),
    Method("molecule", charged_chain, classical(
        12.0,
        lambda: atv.potentials.pair.LJCut(0.005, 3.3, 12.0, s12=0, s13=0, s14=0.5),
        lambda: atv.potentials.pair.CoulCut(12.0, s12=0, s13=0, s14=0.8),
    ), _ISOLATED, _PAIRS),
    Method("agni", silicon, classical(5, lambda: atv.potentials.AGNI(_AGNI, {14: "Si"})), frozenset({FORCE_SYMMETRY}), _PAIRS),
    Method("adp", salt, classical(5.0, lambda: atv.potentials.ADP(_ADP, {11: "A", 17: "B"})), _CRYSTAL, _PAIRS),
    Method("eam-cd", salt, classical(5.25, lambda: atv.potentials.EAM(_CD_EAM, {11: "A", 17: "B"}, "cdeam")), _CRYSTAL, _PAIRS),
    Method("tersoff", silicon, classical(3.2, lambda: atv.potentials.Tersoff(_TERSOFF, {14: "Si"})), _CRYSTAL, _PAIRS),
    Method("tersoff-mod", silicon, classical(3.3, lambda: atv.potentials.TersoffModified(_TERSOFF_MOD, {14: "Si"})), _CRYSTAL, _PAIRS),
    Method("tersoff-mod-c", silicon, classical(3.3, lambda: atv.potentials.TersoffModified(_TERSOFF_MOD + " -0.35", {14: "Si"})), _CRYSTAL, _PAIRS),
    Method("three-body-table", silicon, classical(3.2, lambda: atv.potentials.pair.ThreeBodyTable(
        {0: "Si"}, {("Si", "Si", "Si"): (3.2, 2, 2., 3., [
            (0.1, 0.1, -0.1, h * 0.01, -0.1, -h * 0.01, 0.05 * (h + 1)) for h in range(12)
        ])},
    )), frozenset({SYMMETRY, SIZE}), _PAIRS),
    Method("alchemical-cross-pairs", alchemical_argon, classical(
        4.35,
        lambda: atv.potentials.pair.LJSoft(0.0104, 3.4, 4.35, p=2, lambda_=0.375, cross_only=True),
        lambda: atv.potentials.pair.CoulSoft(4.35, 3.0, p=2, lambda_=0.375, cross_only=True),
    ), _CRYSTAL, _PAIRS),
    Method("uf3", silicon, classical(4.0, lambda: atv.potentials.UF3(_UF3, {14: "Si"})), _CRYSTAL, _PAIRS),
    Method("soft-core", argon, classical(_SOFT_CUT, lambda: atv.potentials.pair.LJSoft(0.0104, 3.4, _SOFT_CUT, lambda_=0.5)), _CRYSTAL, _PAIRS),
    Method("lj-class2-soft", argon, classical(8.5, lambda: atv.potentials.pair.LJClass2Soft(0.0104, 3.82, 8.5, lambda_=0.75, shift=True)), _CRYSTAL, (*_PAIRS, "ATV_BUILD_CLASS2")),
    Method("switching-work", argon, switching_work, _CRYSTAL, _PAIRS),
    *(
        Method(name, argon, classical(8.5, term), _CRYSTAL, _PAIRS)
        for name, term in {
            "ufm": lambda: atv.potentials.pair.UhlenbeckFord(0.1, 3.4, 8.5, shift=True),
            "wca": lambda: atv.potentials.pair.WCA(0.0104, 3.4),
            "yukawa": lambda: atv.potentials.pair.Yukawa(2000.0, 3.0, 8.5),
            "lj-pirani": lambda: atv.potentials.pair.LJPirani(4, 8, 6, 3.8, 0.0104, 8.5, shift=True),
            "lj-smooth": lambda: atv.potentials.pair.LJSmooth(0.0104, 3.4, 6.0, 8.5, energy_shift=True),
            "morse": lambda: atv.potentials.pair.Morse(0.0124, 1.4, 3.9, 8.5),
            "sdk": lambda: atv.potentials.pair.SDK(0.0104, 3.4, 8.5, shift=True),
            "zbl": lambda: atv.potentials.pair.ZBL(3.0, 6.0),
            "dpd": lambda: atv.potentials.pair.Dpd(0.2, 1e-30, 1e-30, 5.0, 0.001),  # without its friction and noise
        }.items()
    ),
    Method("lj-mixing-geometric", _lj_salt, _lj_mixture("geometric", False), _CRYSTAL, _PAIRS),
    Method("lj-mixing-sixthpower", _lj_salt, _lj_mixture("sixthpower", False), _CRYSTAL, _PAIRS),
    Method("lj-mixing-long-geometric", _lj_salt, _lj_mixture("geometric", True), _CRYSTAL, _PAIRS),
    Method("lj-mixing-long-sixthpower", _lj_salt, _lj_mixture("sixthpower", True), _CRYSTAL, _PAIRS),
    Method("lj-cubic", _sdk_mixture, classical(6.1, lambda: atv.potentials.pair.LJCubic([
        atv.potentials.pair.LJTypeCoeff(i, j, eps, sigma)
        for i, j, eps, sigma in [(0, 0, 0.0104, 3.4), (1, 1, 0.012, 3.3), (2, 2, 0.010, 3.2), (0, 2, 0.009, 3.5)]
    ])), _CRYSTAL, _PAIRS),
    Method("pair-local-density", typed_argon, classical(4.35, lambda: atv.potentials.pair.LocalDensity([
        (2.8, 4.35, [0], [1], 0, 8, [0.03, -0.08, 0.12, 0.24, 0.19]),
        (3.1, 4.35, [1], [0, 1], 0, 12, [0.01, -0.09, 0.18, 0.14, 0.21]),
    ])), _CRYSTAL, _PAIRS),
    Method("gauss", _sdk_mixture, classical(4.4, lambda: atv.potentials.pair.Gauss({
        (0, 0): (0.03, 0.08), (1, 1): (-0.02, 0.11), (2, 2): (0.04, 0.06), (1, 2): (0.01, 0.07, 4.35),
    }, 4.4, mix="sixthpower", shift=True)), _CRYSTAL, _PAIRS),
    Method("colloid", _sdk_mixture, classical(8.5, lambda: atv.potentials.pair.Colloid({
        (0, 0): (1.4976, 3.4, 0, 0), (0, 1): (0.78, 1.8, 0, 1.6), (0, 2): (0.78, 1.8, 0, 2.2),
        (1, 1): (0.4108, 1.2, 1.6, 1.6), (1, 2): (0.4108, 1.2, 1.6, 2.2), (2, 2): (0.4108, 1.2, 2.2, 2.2),
    }, 8.5, shift=True)), _CRYSTAL, _PAIRS),
    Method("sdk-mixed", _sdk_mixture, classical(8.5, lambda: atv.potentials.pair.SDK({
        (0, 0): (0.0104, 3.4), (0, 1): ("lj12_4", 0.011, 3.3), (0, 2): ("lj12_5", 0.009, 3.5),
        (1, 1): ("lj12_6", 0.012, 3.4), (1, 2): ("lj12_6", 0.008, 3.2), (2, 2): ("lj12_4", 0.010, 3.3),
    }, 8.5, shift=True)), _CRYSTAL, _PAIRS),
    *(
        Method(name, branched_chain, classical(4.0, term), _ISOLATED, _PAIRS)
        for name, term in {
            "angle-cosine": lambda: atv.potentials.angle.Cosine([0.0, 1.5]),
            "angle-cross": lambda: atv.potentials.angle.Cross([0., 3.25], [0., -1.75], [0., 2.625], [0., 1.05], [0., 1.37], [0., 1.87]),
            "angle-fourier-simple": lambda: atv.potentials.angle.FourierSimple([0, 2], [0, -0.375], [0, 3]),
            "angle-gaussian": lambda: atv.potentials.angle.Gaussian([300., 310.], [[(1., .6, 1.5)], [(.43, .51, 1.54), (.78, .74, 2.08)]]),
            "angle-mwlc": lambda: atv.potentials.angle.WormLikeChain([0., 0.12], [0., 0.02], [0., 0.1], [300., 300.]),
            "angle-cosine-buck6d": lambda: atv.potentials.angle.CosineBuck6D([0.0, 1.5], [1, 3], [0.0, 0.4], {(0, 0): (10.0, 3.0, 1.0, 4.5, 4.0)}),
            "angle-nanotube-bend": lambda: atv.potentials.angle.NanotubeBend([1.0, (1.5, 0.5, 0.6)]),
            "angle-cosine-delta": lambda: atv.potentials.angle.CosineShift([0.0, 0.75], [0.0, 1.8], "delta"),
            "angle-cosine-periodic": lambda: atv.potentials.angle.CosinePeriodic([0.0, 1.5], [1, -1], [1, 3]),
            "angle-cosine-shift": lambda: atv.potentials.angle.CosineShift([0.0, 1.5], [0.0, 1.8]),
            "angle-cosine-squared-restricted": lambda: atv.potentials.angle.CosineSquaredRestricted([0.0, 1.5], [0.0, 1.8]),
            "angle-cosine-shift-exp": lambda: atv.potentials.angle.CosineShiftExp([0.0, 1.5], [0.0, 1.8], [0.0, 8.0]),
            "dihedral-charmm": lambda: atv.potentials.dihedral.Charmm([0.0, 0.06], [1, 3], [0.0, 0.4]),
            "dihedral-cosine-shift-exp": lambda: atv.potentials.dihedral.CosineShiftExp([0., 0.06], [0., 0.4], [0., 2.]),
            "dihedral-helix": lambda: atv.potentials.dihedral.Helix([0, 0.73], [0, -0.28], [0, 0.41]),
            "dihedral-cosine-squared-restricted": lambda: atv.potentials.dihedral.CosineSquaredRestricted([0.0, 0.06], [0.0, 0.4]),
            "dihedral-multi-harmonic": lambda: atv.potentials.dihedral.MultiHarmonic([[], [0.05, 0.04, -0.03, 0.06]]),
            "improper-cosine-squared": lambda: atv.potentials.improper.CosineSquared([0., 0.8], [0., 0.]),
            "dihedral-quadratic": lambda: atv.potentials.dihedral.Quadratic([0.0, 0.8], [0.0, 0.4]),
            "dihedral-spherical": lambda: atv.potentials.dihedral.Spherical([[], [atv.potentials.dihedral.SphericalTerm(0.06, 2, 0.4, 1.2, 1, 0.3, 0.6, 3, -0.2, 1.1)]]),
            "improper-harmonic": lambda: atv.potentials.improper.Harmonic([0.0, 0.8], [0.0, 0.2]),
            "improper-inversion-harmonic": lambda: atv.potentials.improper.InversionHarmonic([0.0, 0.8], [0.0, 0.2]),
            "improper-cvff": lambda: atv.potentials.improper.Cvff([0.0, 0.3], [1, -1], [1, 2]),
            "improper-distance": lambda: atv.potentials.improper.Distance([0.0, 2.75], [0.0, 1.125]),
            "improper-distance-harmonic": lambda: atv.potentials.improper.DistanceHarmonic([1.75, 2.25], [0.375, -0.25]),
            "improper-squared-distance-harmonic": lambda: atv.potentials.improper.DistanceHarmonic(
                [1.75, 2.25], [0.140625, 0.0625], "squared_distance"
            ),
            "improper-umbrella": lambda: atv.potentials.improper.Umbrella([1.5, 2.25], [0.0, 0.6]),
        }.items()
    ),
    Method("hybrid-bonded", lambda: replace(branched_chain(), cell=np.eye(3)*20), _hybrid_bonded, frozenset({FORCE, STRESS}), (_FF, "ATV_BUILD_CLASS2")),
    Method("angle-class2-p6", branched_chain, classical(
        None,
        lambda: atv.potentials.angle.Class2([atv.potentials.angle.Class2Coeff(
            1, np.deg2rad(125), 2.1, -0.8, 1.4, -3.9, 1.2, 1.8, 2.7, -1.3, 0.95, 1.55, k5=-2.3, k6=3.7,
        )]),
    ), _ISOLATED, (_FF, "ATV_BUILD_CLASS2")),
    Method("class2", branched_chain, classical(
        4.0,
        lambda: atv.potentials.bond.Class2([_class2()[0]]),
        lambda: atv.potentials.angle.Class2([_class2()[1]]),
        lambda: atv.potentials.dihedral.Class2([_class2()[2]]),
        lambda: atv.potentials.improper.Class2([_class2()[3]]),
    ), _ISOLATED, (*_PAIRS, "ATV_BUILD_CLASS2")),
    Method("coul-slater-cut", salt, classical(4.5, lambda: atv.potentials.pair.CoulSlaterCut(1.2, 4.5)), _CRYSTAL, _PAIRS),
    Method("born", salt, ionic(lambda: atv.longrange.KSpaceEwald(0.7), lambda: atv.potentials.pair.Born([0], [0], [0.2], [0.317], [2.7], [7.0], [8.7], 5.0)), _CRYSTAL, (*_PAIRS, "ATV_BUILD_KSPACE")),
    Method("qeq-shielded", polar_water, energy_only(_shielded_qeq), frozenset({SYMMETRY, SIZE}), ("ATV_BUILD_MD",)),
    Method("gaussian-charges", polar_water, classical(12.0, lambda: atv.potentials.pair.GaussianCoul(12.0, [0.8, 1.2])), _ISOLATED, _PAIRS),
    Method("buffered-147", lambda: replace(chain(), cell=np.diag([24., 25., 26.]), types=np.array([2, 1, 1, 1, 2])), classical(
        9.8, lambda: atv.potentials.pair.Buffered147({1: (3.405, .11), 2: (2.655, .0135, .82)}, 9., bond_bound=2., special=(0, .2, .45, .65)),
    ), frozenset({FORCE, STRESS, SYMMETRY}), _PAIRS),
    Method("lj-sf-dipole-sf", point_dipoles, classical(3.4, lambda: atv.potentials.pair.LJSFDipoleSF(
        [atv.potentials.pair.LJTypeCoeff(0, 0, 0.36, 1.05)], 2.5, 3.4, 0.81)), frozenset({FORCE, STRESS}), _PAIRS, strain="axes"),
    Method("lj-dipole-cut", point_dipoles, classical(3.4, lambda: atv.potentials.pair.LJDipoleCut(
        [atv.potentials.pair.LJTypeCoeff(0, 0, 0.36, 1.05)], 2.5, 3.4)), frozenset({FORCE}), _PAIRS),
    Method("pim-scf", salt, classical(5.3, lambda: atv.potentials.pair.PimInducedDipole(5.3, [0.5])), _CRYSTAL, _PAIRS),
    Method("e3b", water_trimer, classical(
        6.166772,
        lambda: atv.potentials.pair.E3B(0, 1, *(e / 96.48533212331002 for e in (150, -1005, 1880, 453000)), 1.907, 4.872, 5.0, 5.2, 5.2, 0.966772),
    ), frozenset({FORCE, STRESS, SYMMETRY}), _PAIRS),
    Method("solvation-windows", _solvation_pair, _solvation_windows, frozenset({FORCE, SYMMETRY}), (*_PAIRS, "ATV_BUILD_EVALUATE")),
    Method("mbar-reduced", chain, _mbar_reduced, frozenset({FORCE, SIZE}), (_FF,)),
    Method("ti-window-records", polar_water, _ti_window, frozenset({SIZE}), _PAIRS),
    Method("tip4p", tip4p_pair, classical(12.3, lambda: atv.potentials.pair.LJCutTip4pCut(0, 1, 0.15, 0.9572, 1.8242, 0.0067, 3.154, 12.0)), frozenset({FORCE, SYMMETRY}), _PAIRS),
    Method("born-solvent-hct", polar_water, classical(12.0, lambda: atv.potentials.GbHct([1.5, 1.2], [0.85, 0.85])), frozenset({FORCE, SYMMETRY}), _PAIRS),
    Method("born-solvent-gbn2", polar_water, classical(12.0, lambda: atv.potentials.GbN2([1.5, 1.2], [1.061039, 1.425952], [0.867814, 0.788440], [0.876635, 0.798699], [0.387882, 0.437334], atv.potentials.GbN2.Mode.CutoffNonPeriodic, 12.0)), _ISOLATED, _PAIRS),
    Method("born-solvent-gbn", polar_water, classical(12.0, lambda: atv.potentials.GbN([1.5, 1.2], [0.85, 0.85])), frozenset({FORCE, SYMMETRY}), _PAIRS),
    Method("born-solvent-obc1", polar_water, _obc(lambda: atv.potentials.GbObc1([1.5, 1.2], [0.85, 0.85])), _ISOLATED, _PAIRS),
    Method("born-solvent-obc1-salt", polar_water, _obc(lambda: atv.potentials.GbObc1([1.5, 1.2], [0.85, 0.85], kappa=0.125)), _ISOLATED, _PAIRS),
    Method("ewald-direct-slab", salt_film, _ewald_direct_slab, frozenset({FORCE, SYMMETRY}), _PAIRS),
    Method("ewald-slab", salt_film, classical(5.0, lambda: atv.potentials.pair.Buck(1000.0, 0.3, 0.0, 5.0), lambda: atv.longrange.Ewald2D(0.7, 5.0)), frozenset({FORCE, SYMMETRY, SIZE}), _PAIRS),
    Method("electrode-joint-slab", _electrode_slab, _joint_slab, frozenset({FORCE, SYMMETRY}), (*_PAIRS, "ATV_BUILD_MD")),
    Method("wall-harmonic", argon, classical(None, lambda: atv.md.FixWallHarmonic(0, -1, 0.0, 0.5, 3.0)), frozenset({FORCE, STRESS}), ("ATV_BUILD_MD",), strain="axes"),
    Method("metad-history", argon, _metad_history, frozenset({FORCE}), ("ATV_BUILD_PATH", "ATV_BUILD_MD")),
    Method("flat-bottom-bias", lambda: argon(3), classical(None, lambda: atv.bias.HarmonicBias(atv.bias.DistanceCV(1, 2), 2.0, lower=1.0, upper=2.0)), frozenset({FORCE, STRESS}), ("ATV_BUILD_PATH",)),
    Method("metad-multi", three_atoms, _metad_multi, frozenset({FORCE, STRESS}), ("ATV_BUILD_PATH", "ATV_BUILD_MD")),
    Method("opes-1d", three_atoms, _opes_1d, frozenset({FORCE, STRESS}), ("ATV_BUILD_PATH", "ATV_BUILD_MD")),
    Method("rmsd-metadynamics", lambda: argon(3), _rmsd_metadynamics, frozenset({FORCE, STRESS}), ("ATV_BUILD_PATH", "ATV_BUILD_MD")),
    Method("abf", polar_water, _abf, frozenset({SYMMETRY}), ("ATV_BUILD_MD", "ATV_BUILD_PATH")),
    Method("deform-wiggle-edge", argon_crystal, _wiggle(0), frozenset({STRESS}), ("ATV_BUILD_MD", *_PAIRS), strain="axes"),
    Method("deform-wiggle-shear", argon_crystal, _wiggle(5), frozenset({STRESS}), ("ATV_BUILD_MD", *_PAIRS), strain="volume"),
    Method("displacement-field", salt, _displacement_field, frozenset({FORCE, SYMMETRY}), (_FF, "ATV_BUILD_MD")),
    Method("moving-electrodes", _moving_electrodes, _joint_electrodes, frozenset({SYMMETRY}), (*_PAIRS, "ATV_BUILD_MD")),
    Method("widom-mixtures", lambda: replace(three_atoms(), types=np.array([0, 9, 3])), energy_only(_widom_insertion), frozenset({SYMMETRY}), ("ATV_BUILD_MC",)),
    Method("electrode-finite-field", three_atoms, _electrode_finite_field, frozenset({SYMMETRY}), (_FF, "ATV_BUILD_MD")),
    Method("electrode-slab-field", three_atoms, _electrode_slab_field, frozenset({FORCE, SYMMETRY}), (_FF, "ATV_BUILD_MD")),
    Method("electrode-slab-aspc", _charged_slab, lambda frame, want: _electrode_slab_cg(frame, want, 2), frozenset({SYMMETRY}), ("ATV_BUILD_MD",)),
    Method("electrode-slab-cg", _charged_slab, _electrode_slab_cg, frozenset({FORCE, SYMMETRY}), ("ATV_BUILD_MD",)),
    Method("electrode-thomas-fermi", three_atoms, lambda frame, want: _electrode_finite_field(frame, want, screening=True), frozenset({SYMMETRY}), (_FF, "ATV_BUILD_MD")),
    Method("electrode-slab-hardness", polar_water, _electrode_slab_hardness, frozenset({FORCE}), (_FF, "ATV_BUILD_MD")),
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
    Method("continuum-static", three_atoms, _continuum_static, frozenset({FORCE}), ("ATV_BUILD_FEM", "ATV_BUILD_MD")),
    Method("tet4-nodal", three_atoms, _tet4_nodal, frozenset({FORCE}), ("ATV_BUILD_FEM",)),
    Method("brick-mesh", three_atoms, _brick_mesh, frozenset({FORCE}), ("ATV_BUILD_FEM",)),
    Method("enhanced-hex8", three_atoms, _enhanced_hex8, frozenset({FORCE}), ("ATV_BUILD_FEM",)),
    Method("rigid-plane-contact", three_atoms, _rigid_plane_contact, frozenset({FORCE}), ("ATV_BUILD_FEM",)),
    Method("sparse-cholesky", three_atoms, lambda frame, want: _enhanced_hex8(frame, want, atv.finite_element.SparseCholesky()), frozenset({FORCE}), ("ATV_BUILD_FEM",)),
    Method("euler-bernoulli-beam", three_atoms, _euler_bernoulli_beam, frozenset({FORCE}), ("ATV_BUILD_FEM",)),
    Method("j2-plasticity", three_atoms, _j2_plasticity, frozenset({FORCE}), ("ATV_BUILD_FEM",)),
    Method("thin-shell", three_atoms, _thin_shell, frozenset({FORCE}), ("ATV_BUILD_FEM",)),
    Method("electrode-aspc", electrode_plates, lambda frame, want: _electrode_cg(frame, want, 2), frozenset({SYMMETRY}), ("ATV_BUILD_MD",)),
    Method("electrode-cg", electrode_plates, _electrode_cg, frozenset({SYMMETRY}), ("ATV_BUILD_MD",)),
    Method("electrode-xy-images", electrode_plates, _electrode_xy_images, frozenset({SYMMETRY}), ("ATV_BUILD_MD",)),
    Method("continuum-contact", three_atoms, _continuum_contact, frozenset({FORCE}), (_FF, "ATV_BUILD_MD", "ATV_BUILD_FEM")),
    Method("atoms-on-a-solid", three_atoms, _tied_atoms, frozenset({FORCE}), (_FF, "ATV_BUILD_MD", "ATV_BUILD_FEM")),
    Method("born-solvent", polar_water, _obc(lambda: atv.potentials.GbObc2([1.5, 1.2], [0.85, 0.85])), _ISOLATED, _PAIRS),
    Method("born-solvent-obc2-salt", polar_water, _obc(lambda: atv.potentials.GbObc2([1.5, 1.2], [0.85, 0.85], kappa=0.125)), _ISOLATED, _PAIRS),
    Method("ewald-per-atom", salt, _ewald_per_atom, _CRYSTAL, _PAIRS),
    Method("ewald-group-group", salt, _ewald_group_group, frozenset({FORCE, SYMMETRY}), _PAIRS),
    Method("ewald", salt, ionic(lambda: atv.longrange.KSpaceEwald(0.7)), _CRYSTAL, (*_PAIRS, "ATV_BUILD_KSPACE")),
    Method("pme", salt, ionic(lambda: atv.longrange.KSpacePME(0.7, 0.35, 6)), _CRYSTAL, (*_PAIRS, "ATV_BUILD_KSPACE"), grid=1e-4),
    # The unshifted cutoff lies between neighbors at 9.69092 and 9.69689 Å
    # so the force and strain displacements leave the pair set unchanged.
    Method("lj-pme", lambda: replace(
        argon(6).strained([[0, .12, -.08], [0, 0, .06], [0, 0, 0]]), types=np.arange(6**3) % 2,
    ), classical(9.694, lambda: atv.longrange.PairLJPME(
        [atv.potentials.pair.LJTypeCoeff(0, 0, .01, 3.2), atv.potentials.pair.LJTypeCoeff(1, 1, .0144, 3.6125)],
        9.694, .32, (64, 64, 64), order=7, mix=atv.longrange.LJMix.arithmetic,
    )), frozenset({FORCE, STRESS, SYMMETRY}), (*_PAIRS, "ATV_BUILD_KSPACE")),
    Method("pppm", salt, ionic(lambda: atv.longrange.KSpacePPPM(0.7, 0.35, 7)), _CRYSTAL, (*_PAIRS, "ATV_BUILD_KSPACE"), grid=1e-5),
    Method("neb-evaluators", lambda: System(np.array([1]), np.array([[9., 10., 10.]]), np.eye(3) * 20, "metal"), _neb_evaluators, frozenset({SIZE}), ("ATV_BUILD_PATH",)),
    Method("multilevel-summation", lambda: replace(salt().moved([4.3, 4.1, 4.2]), cell=20.0 * np.eye(3)), _open_salt, frozenset({FORCE, STRESS}), (*_PAIRS, "ATV_BUILD_KSPACE"), strain="axes"),
    Method("pppm-stagger", salt, ionic(lambda: atv.longrange.KSpacePPPM(0.7, 0.35, 7, staggered=True)), _CRYSTAL, (*_PAIRS, "ATV_BUILD_KSPACE"), strain="axes", grid=1e-5),
    Method("pppm-absolute", salt, _pppm_absolute, frozenset({FORCE, SYMMETRY}), (*_PAIRS, "ATV_BUILD_KSPACE"), grid=1e-5),
    Method("neb-initial-band", _neb_dimer, _neb_initial_band, frozenset({SIZE}), ("ATV_BUILD_PATH", "ATV_BUILD_CLASS2")),
    Method("pppm-charge-subset", sparse_salt, ionic(lambda: atv.longrange.KSpacePPPM(0.7, 0.35, 7, charge_threshold=0.125)), _CRYSTAL, (*_PAIRS, "ATV_BUILD_KSPACE"), grid=1e-5),
    Method("pppm-tip4p-slab", _tip4p_film, _pppm_tip4p_slab, frozenset({FORCE, SYMMETRY}), (*_PAIRS, "ATV_BUILD_KSPACE"), grid=1e-5),
    # semiempirical methods
    Method("am1", water, evaluator(lambda: atv.semiempirical.AM1()), _ISOLATED, (_SQM,)),
    Method("rm1", water, evaluator(lambda: atv.semiempirical.RM1()), _ISOLATED, (_SQM,)),
    Method("mndo", water, evaluator(lambda: atv.semiempirical.MNDO()), _ISOLATED, (_SQM,)),
    Method("pm3", water, evaluator(lambda: atv.semiempirical.PM3()), _ISOLATED, (_SQM,)),
    Method("dftb0", water, evaluator(lambda: atv.semiempirical.DFTB0()), _ISOLATED, (_SQM,)),
    Method("dftb0-fermi", water, evaluator(lambda: atv.semiempirical.DFTB0(electronic_temperature=20000.)), _ISOLATED, (_SQM,)),
    Method("dftb0-3ob", water, evaluator(lambda: atv.semiempirical.DFTB0(sk_set=atv.semiempirical.DftbSkSet.threeob)), _ISOLATED, (_SQM,)),
    Method("dftb0-charge", methanoate, evaluator(lambda: atv.semiempirical.DFTB0(charge=-1)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb0-periodic", water_box, evaluator(lambda: atv.semiempirical.DFTB0(atv.semiempirical.DftbBoundary.lattice)), _CRYSTAL - {SIZE}, (_SQM,)),
    Method("dftb2", water, evaluator(lambda: dftb2("cluster")), _ISOLATED, (_SQM,)),
    Method("dftb2-3ob-charge", methanoate, evaluator(dftb2_3ob_charge), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb2-3ob-kmesh", water_box, evaluator(dftb2_3ob_kmesh), _CRYSTAL - {SIZE}, (_SQM,)),
    Method("dftb2-3ob-periodic", water_box, evaluator(dftb2_3ob_periodic), _CRYSTAL - {SIZE}, (_SQM,)),
    Method("dftb2-3ob-spin", _tilted_methylene, evaluator(dftb2_3ob_spin), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("stda-xtb", water, differenced(lambda frame: atv.semiempirical.StdaXtb(frame, 12.0).solve(1).energy_ev[0], step=0.00125), frozenset({SYMMETRY}), (_SQM,)),
    Method("td-dftb-kpoints", hydrogen_cell, energy_only(_td_dftb_mesh), frozenset({SYMMETRY}), (_SQM,)),
    Method("dftb2-bands", hydrogen_cell, energy_only(_dftb2_direct_gap), frozenset({SYMMETRY}), (_SQM,)),
    Method("dftb2-fermi-periodic", hydrogen_cell, evaluator(_dftb2_fermi_periodic), frozenset({FORCE, STRESS}), (_SQM,)),
    # The third singlet is coupled.
    Method("td-dftb3", water, energy_only(lambda frame: dftb3().td_casida(frame, 3).energy_ev[2]), frozenset({SYMMETRY}), (_SQM,)),
    Method("lc-dftb", water, energy_only(_lc_dftb), frozenset({SYMMETRY, SIZE}), (_SQM,)),
    Method("lc-dftb-forces", water, evaluator(_lc_dftb_forces), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb2-hubbard", _skew_water, evaluator(_dftb2_hubbard), frozenset({STRESS}), (_SQM,)),
    Method("dftb2-ps", phosphine_sulfide, evaluator(lambda: dftb2("cluster")), _ISOLATED, (_SQM,), separation=800.0),
    Method("dftb2-gbsa", water, evaluator(dftb2_gbsa), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb2-shell-scc", water, evaluator(dftb2_shell_scc), _ISOLATED, (_SQM,)),
    # Axial strains keep the laboratory field fixed when the cell is put in triangular form.
    Method("dftb2-field", water_box, evaluator(_dftb2_field), frozenset({FORCE, STRESS}), (_SQM,), strain="axes"),
    Method("dftb2-spin-fermi", _tilted_methylene, evaluator(_dftb2_spin_fermi), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb2-onsite", water, evaluator(dftb2_onsite), _ISOLATED, (_SQM,)),
    Method("dftb2-sk-import", water, evaluator(_dftb2_sk_import), _ISOLATED, (_SQM,)),
    Method("dftb2-periodic", water_box, evaluator(lambda: dftb2("lattice")), _CRYSTAL - {SIZE}, (_SQM,)),
    Method("dftb2-d4", methanoate, evaluator(_dftb2_d4), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb2-u-kmesh", water_box, evaluator(_dftb2_u_kmesh), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb2-u-shell", water, evaluator(dftb2_u_shell), _ISOLATED, (_SQM,)),
    Method("dftb2-d3-bj", _skew_water, evaluator(lambda: _dftb_d3(False)), _CRYSTAL - {SIZE}, (_SQM,)),
    Method("dftb2-d3-atm", _skew_water, evaluator(lambda: _dftb_d3(True)), _CRYSTAL - {SIZE}, (_SQM,)),
    Method("dftb3", water, evaluator(dftb3), _ISOLATED, (_SQM,)),
    Method("dftb3-3ob-elements", phosphine_sulfide, evaluator(dftb3), _ISOLATED, (_SQM,), separation=800.0),
    Method("dftb3-charge", methanoate, evaluator(lambda: atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob, charge=-1)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb3-d3", water, evaluator(lambda: dftb3_d3(dftb3())), _ISOLATED, (_SQM,)),
    Method("dftb3-d3-lattice", water_box, evaluator(lambda: dftb3_d3(dftb3_kmesh())), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb3-d3-stress", _skew_water, evaluator(lambda: dftb3_d3(dftb3_stress())), frozenset({STRESS}), (_SQM,)),
    Method("dftb3-diagonal", water, evaluator(dftb3_diagonal), _ISOLATED, (_SQM,)),
    Method("dftb3-fermi", water, evaluator(lambda: atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob, electronic_temperature=10000)), _ISOLATED, (_SQM,)),
    Method("dftb3-fractional", water, evaluator(lambda: dftb3(3.5)), _ISOLATED, (_SQM,)),
    Method("dftb3-k-stress", _skew_water, evaluator(dftb3_k_stress), frozenset({STRESS}), (_SQM,)),
    Method("dftb3-kmesh", water_box, evaluator(dftb3_kmesh), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb3-spin", _tilted_methylene, evaluator(dftb3_spin), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb3-stress", _skew_water, evaluator(dftb3_stress), frozenset({STRESS}), (_SQM,)),
    Method("dftb3-undamped", water, evaluator(lambda: dftb3(None)), _ISOLATED, (_SQM,)),
    Method("gfn0", water, evaluator(lambda: atv.semiempirical.GFN0()), _ISOLATED, (_SQM,)),
    Method("gfn0-fermi", water, evaluator(lambda: atv.semiempirical.GFN0(electronic_temperature=20000)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("gfn0-ps", phosphine_sulfide, evaluator(lambda: atv.semiempirical.GFN0()), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("gfn0-spin", water, evaluator(lambda: atv.semiempirical.GFN0(charge=1, multiplicity=2)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("gfn1", water, evaluator(lambda: atv.semiempirical.GFN1()), _ISOLATED, (_SQM,)),
    Method("gfn1-alpb", water, evaluator(_gfn1_alpb), frozenset({FORCE}), (_SQM,)),
    Method("gfn1-field", water, evaluator(gfn1_field), frozenset({FORCE}), (_SQM,)),
    Method("gfn1-gbsa", water, evaluator(_gfn1_gbsa), frozenset({FORCE}), (_SQM,)),
    Method("gfn1-orbitals", water, energy_only(_gfn1_gap), frozenset({SYMMETRY}), (_SQM,)),
    Method("gfn1-periodic", water_box, evaluator(lambda: atv.semiempirical.GFN1(boundary=atv.semiempirical.DftbBoundary.lattice)), frozenset({FORCE}), (_SQM,)),
    Method("gfn1-ps", phosphine_sulfide, evaluator(lambda: atv.semiempirical.GFN1(electronic_temperature=300)), _ISOLATED, (_SQM,)),
    Method("gfn1-stress", water_box, evaluator(lambda: atv.semiempirical.GFN1(boundary=atv.semiempirical.DftbBoundary.lattice)), frozenset({STRESS}), (_SQM,)),
    Method("gfn2", water, evaluator(lambda: atv.semiempirical.GFN2()), _ISOLATED, (_SQM,)),
    # Doubling a doublet at fixed multiplicity gives the wrong electron parity.
    Method("gfn2-open-shell", lambda: System(
        np.array([6, 1, 1, 1]),
        np.array([[0, 0, 0], [1.09, 0.03, 0.02], [-0.56, 0.94, -0.04], [-0.51, -0.96, 0.05]]),
    ), evaluator(lambda: atv.semiempirical.GFN2(multiplicity=2)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("gfn2-spin", _tilted_methylene, evaluator(lambda: atv.semiempirical.GFN2(multiplicity=3, spin_scale=1.0)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("gfn2-spin-doublet", water, evaluator(gfn2_spin_doublet), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    # The H3PS dipole interaction falls as R^-3 and still exceeds the energy bound at 400 Å.
    Method("gfn2-ps", phosphine_sulfide, evaluator(lambda: atv.semiempirical.GFN2()), _ISOLATED, (_SQM,), separation=800.0),
    Method("gfn2-spin-fermi", _tilted_methylene, evaluator(lambda: atv.semiempirical.GFN2(multiplicity=3, electronic_temperature=10000)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("gfn2-fermi", lambda: hydrogen(2.5), evaluator(lambda: atv.semiempirical.GFN2(electronic_temperature=10000)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("gfn2-orbitals", water, energy_only(_gfn2_gap), frozenset({SYMMETRY}), (_SQM,)),
    Method("gfn2-alpb", water, evaluator(gfn2_alpb), frozenset({FORCE}), (_SQM,)),
    Method("gfn2-cpcmx", water_box, energy_only(gfn2_cpcmx), frozenset({SYMMETRY}), (_SQM,)),
    Method("gfn2-gbsa", water, evaluator(gfn2_gbsa), frozenset({FORCE}), (_SQM,)),
    Method("gfn2-field", water, evaluator(gfn2_field), frozenset({FORCE}), (_SQM,)),
    Method("gfn2-periodic", _skew_water, evaluator(gfn2_lattice), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("gfn2-stress", water_box, evaluator(gfn2_lattice), frozenset({FORCE, STRESS}), (_SQM,)),
    Method("ipea", water, evaluator(lambda: atv.semiempirical.IPEA()), _ISOLATED, (_SQM,)),
    Method("ipea-open-shell", water, evaluator(lambda: atv.semiempirical.IPEA(charge=1, multiplicity=2)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("ipea-ps", phosphine_sulfide, evaluator(lambda: atv.semiempirical.IPEA()), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    # molecular orbitals and densities
    Method("ghf-direct-spinor", water, energy_only(lambda frame: atv.scf.ComplexGHF("STO-3G", tol=1e-11, residual=1e-8).calc_energy(frame).energy_ha * HARTREE), frozenset({SYMMETRY}), (_HF,)),
    Method("dhf-forces", lambda: System(
        np.array([9, 1, 9, 1]),
        np.array([[0., 0., 0.], [.31, -.42, .79], [2.96, .32, -.12], [3.2, .98, .52]])),
        evaluator(lambda: atv.scf.DHF("STO-3G", tol=1e-11, residual=1e-8, max_iter=200)), frozenset({FORCE, SYMMETRY}), (_HF,)),
    Method("dhf", hydrogen, energy_only(_dhf), frozenset({SYMMETRY, SIZE}), (_HF,)),
    Method("dhf-point", water, energy_only(lambda frame: atv.scf.DHF("6-31G", tol=1e-11, residual=1e-8, max_iter=200).calc_energy(frame).energy_ha * HARTREE), frozenset({SYMMETRY, SIZE}), (_HF,)),
    Method("dhf-gaunt", water, energy_only(_dhf_gaunt), frozenset({SYMMETRY}), (_HF,)),
    Method("periodic-oniom", _wrapped_oniom, classical(5.5, _periodic_oniom), frozenset({FORCE, SYMMETRY}), (_HF, _SQM, *_PAIRS)),
    Method("ghf-cfmm", hydrogen, _ghf_cfmm, frozenset({SIZE}), (_HF,)),
    Method("qmmm-electrostatic", _embedded_hydrogen, classical(4.0, _electrostatic), frozenset({FORCE, SYMMETRY}), (_HF, *_PAIRS)),
    Method("qmmm-polarizable", _polarizable_cluster, classical(6.0, _polarizable), frozenset({FORCE, SYMMETRY}), (_HF, _SQM, *_PAIRS)),
    Method("qmmm-mechanical-rks", _capped_water, classical(5.0, _mechanical_rks), frozenset({FORCE, SYMMETRY}), (_HF, _SQM, *_PAIRS, "ATV_BUILD_EVALUATE")),
    Method("hf-3c", water, energy_only(lambda frame: atv.scf.HF3c(tol=1e-12).calc_energy(frame).e_tot * HARTREE), frozenset({SYMMETRY, SIZE}), (_HF,)),
    Method("rhf", water, evaluator(lambda: atv.scf.RHF("6-31G*", tol=1e-11)), _ISOLATED, (_HF,)),
    Method("rhf-symmetry", lambda: System(
        np.array([8, 1, 1]), np.array([[0., 0., .1173], [0., .7572, -.4692], [0., -.7572, -.4692]])
    ), _rhf_symmetry, frozenset({SYMMETRY}), (_HF,)),
    Method("rhf-svp", water, evaluator(lambda: spherical_hf(False)), _ISOLATED, (_HF,)),
    Method("uhf-svp", water, evaluator(lambda: spherical_hf(True)), _ISOLATED - {SIZE}, (_HF,)),
    Method("rhf-ri-jk", water, evaluator(lambda: _ri_jk(False)), frozenset({FORCE, SYMMETRY}), (_HF,)),
    Method("rhf-x2c", water, evaluator(rhf_x2c), frozenset({FORCE, SYMMETRY}), (_HF,)),
    Method("uhf-x2c", water, evaluator(_uhf_x2c), frozenset({FORCE, SYMMETRY}), (_HF,)),
    Method("uhf-ri-jk", water, evaluator(lambda: _ri_jk(True)), frozenset({FORCE, SYMMETRY}), (_HF,)),
    Method("rhf-minao", water, evaluator(lambda: atv.scf.RHF("def2-SVP", tol=1e-11)), _ISOLATED, (_HF,)),
    # Two HCl molecules allow the symmetry check to exchange equal nuclei.
    Method("rhf-sto3g-hcl", lambda: System(
        np.array([17, 1]), np.array([[0.0, 0.0, 0.0], [0.27, -0.19, 1.26]])
    ).doubled([4.0, 1.0, 0.0]), evaluator(rhf_sto3g), _ISOLATED, (_HF,)),
    Method("almo-eda", lambda: System(
        np.ones(4, dtype=int),
        np.array([[0., 0., 0.], [.74, 0., 0.], [.25, .31, 2.11], [.25, 1.05, 2.11]]),
        columns={"group_mask": np.array([1, 1, 2, 2], dtype=np.uint64)},
    ), energy_only(lambda f: atv.scf.EDA("STO-3G").calc_energy(f).polarization * HARTREE), frozenset({SYMMETRY}), (_HF,)),
    # Exchange of the two oxygens must carry the hydronium and hydroxide labels with them.
    Method("counterpoise", lambda: System(
        np.array([8, 1, 1] * 2),
        np.array([[0., 0., .1173], [0., .7572, -.4692], [0., -.7572, -.4692],
                  [4., 0., .1173], [.95, 0., .3673], [4., -.7572, -.4692]]),
        columns={"group_mask": np.array([1, 1, 1, 2, 1, 2], dtype=np.uint64)},
    ), energy_only(_counterpoise), frozenset({SYMMETRY}), (_HF,)),
    Method("rhf-cdiis", displaced_water_chain, _rhf_cdiis, frozenset({FORCE}), (_HF,)),
    Method("rhf-huckel", water, lambda frame, want: _rhf_guess(frame, want, "huckel"), frozenset({FORCE}), (_HF,)),
    Method("rhf-sap", water, lambda frame, want: _rhf_guess(frame, want, "sap"), frozenset({FORCE}), (_HF,)),
    Method("wb97x", water, evaluator(_wb97x), _ISOLATED, (_HF,), grid=3e-4),
    Method("rohf-stability", _oxygen, energy_only(_rohf_stability), frozenset({SYMMETRY}), (_HF,)),
    Method("uhf-stability", water, energy_only(_uhf_stability), frozenset({SYMMETRY}), (_HF,)),
    Method("rks", water, evaluator(lambda: atv.scf.RKS("6-31G*", "PBE", tol=1e-11)), _ISOLATED, (_HF,), grid=3e-4),
    Method("m06-2x", water, evaluator(_m06_2x), _ISOLATED, (_HF,), grid=3e-4),
    Method("cvs-ip-adc2x", water, energy_only(_cvs_ip_adc2x), frozenset({SYMMETRY}), (_HF,)),
    Method("gks", water, energy_only(lambda frame: atv.scf.GKS("STO-3G").calc_energy(frame).energy_ha * HARTREE), frozenset({SYMMETRY, SIZE}), (_HF,), grid=3e-4),
    Method("gks-multicollinear-pbe", water, energy_only(lambda frame: atv.scf.GKS("STO-3G", xc="PBE", spin_samples=6).calc_energy(frame).energy_ha * HARTREE), frozenset({SYMMETRY, SIZE}), (_HF,), grid=3e-4),
    Method("rks-def2-mtzvp", water, evaluator(lambda: atv.scf.RKS("def2-mTZVP", "PBE", tol=1e-11)), _ISOLATED, (_HF,), grid=3e-4),
    Method("rks-exchange", water, evaluator(_pbe0_exchange), _ISOLATED, (_HF,), grid=3e-4),
    Method("ccsd-density", water, energy_only(_ccsd_density), frozenset({SYMMETRY, SIZE}), (_HF,)),
    Method("ccsd-t-gradient", water, _ccsd_t_gradient, frozenset({FORCE, SYMMETRY}), (_HF,)),
    Method("krhf", _periodic_dimer, evaluator(_krhf), frozenset({FORCE, SYMMETRY}), (_HF,)),
    Method("krhf-stress", _periodic_dimer, evaluator(lambda: _periodic_stress(False)), frozenset({STRESS}), (_HF,), strain="any"),
    Method("kuhf", _periodic_dimer, evaluator(lambda: atv.scf.KUHF("STO-3G", 2, 0, tol=1e-11)), frozenset({FORCE, SYMMETRY}), (_HF,)),
    Method("kuhf-stress", _periodic_dimer, evaluator(lambda: _periodic_stress(True)), frozenset({STRESS}), (_HF,), strain="any"),
    Method("rks-ts", water, _rks_ts, frozenset({FORCE, SYMMETRY}), (_HF,), grid=3e-4),
    Method("dmet", _dmet_dimer, energy_only(_dmet), frozenset({SYMMETRY}), (_HF,)),
    Method("hubbard-dmet", _dmet_dimer, energy_only(_hubbard_dmet), frozenset({SYMMETRY, SIZE}), (_HF,)),
    Method("rks-def2-msvp", water, evaluator(lambda: atv.scf.RKS("def2-mSVP", "PBE", tol=1e-11)), _ISOLATED, (_HF,), grid=3e-4),
    Method("uhf-qmmm", _embedded_water_ion, classical(5.0, lambda: _embedded_ion(atv.scf.UHF("6-31G", 5, 4, charge=1))), frozenset({FORCE}), (_HF, *_PAIRS)),
    Method("uks-qmmm", _embedded_water_ion, classical(5.0, lambda: _embedded_ion(atv.scf.UKS("6-31G", 5, 4, xc="PBE", charge=1))), frozenset({FORCE}), (_HF, *_PAIRS)),
    Method("rks-d4", water, evaluator(lambda: _ks_d4(0)), _ISOLATED - {SIZE}, (_HF,), grid=3e-4),
    Method("rks-provider", water, evaluator(lambda: _provider_ks(False)), _ISOLATED, (_HF,), grid=3e-4),
    Method("uks-lsda-hessian", _oxygen, evaluator(uks_lsda), frozenset({FORCE}), (_HF,)),
    Method("uks-d4", water, evaluator(lambda: _ks_d4(1)), _ISOLATED - {SIZE}, (_HF,), grid=3e-4),
    Method("uks-provider", water, evaluator(lambda: _provider_ks(True)), _ISOLATED - {SIZE}, (_HF,), grid=3e-4),
    Method("casci-roots", water, energy_only(_casci_root), frozenset({SYMMETRY}), (_HF,)),
    Method("df-casci", water, energy_only(_df_casci), frozenset({SYMMETRY}), (_HF,)),
    Method("fci-roots", hydrogen, energy_only(_fci_root), frozenset({SYMMETRY}), (_HF,)),
    Method("mp2", water, energy_only(_mp2), frozenset({SYMMETRY, SIZE}), (_HF,)),
    Method("ip-adc2-density", water, energy_only(_ip_adc2_density), frozenset({SYMMETRY}), (_HF,)),
    Method("gmp2", lambda: System(np.array([1, 1, 1]), np.array([[0., 0., 0.], [1., 0., 0.], [0.5, np.sqrt(3) / 2, 0.]])), energy_only(_gmp2), frozenset({SYMMETRY}), (_HF,)),
    Method("mp4", water, energy_only(_mp4), frozenset({SYMMETRY, SIZE}), (_HF,)),
    # Halving the displacement twice reduces the excited-state force truncation error by two orders.
    Method("eom-ee-ccsd", water, differenced(_eom_ee_ccsd, step=0.00125), frozenset({SYMMETRY}), (_HF,)),
    # Rotating the 302-point switched cavity shifts numerical forces by up to 0.00089 eV/Å.
    Method("vertical-cpcm", water, energy_only(_vertical_cpcm), frozenset({SYMMETRY}), (_HF,), grid=1e-3),
    Method("f12-pairs", water, energy_only(_f12_pairs), frozenset({SYMMETRY}), (_HF,)),
    Method("ump2", water, energy_only(lambda f: ump2().calc_energy(f).e_tot * HARTREE), frozenset({SYMMETRY}), (_HF,)),
    Method("ri-ump2", water, energy_only(_ri_ump2), frozenset({SYMMETRY}), (_HF,)),
    Method("td-amplitudes", water, energy_only(_td_amplitudes), frozenset({SYMMETRY}), (_HF,)),
    Method("qd-nevpt2", water, energy_only(_qd_nevpt2), frozenset({SYMMETRY}), (_HF,)),
    Method("gf2", water, energy_only(_gf2_gap), frozenset({SYMMETRY}), (_HF,)),
    Method("g0w0-cd-gap", water, energy_only(_contour_gap), frozenset({SYMMETRY}), (_HF,)),
    Method("ea-adc3", water, energy_only(_ea_adc3), frozenset({SYMMETRY}), (_HF,)),
    Method("uadc3-ee", water, energy_only(_uadc3), frozenset({SYMMETRY}), (_HF,)),
    Method("mp2-density", water, energy_only(_mp2_density), frozenset({SYMMETRY, SIZE}), (_HF,)),
    Method("g0w0-linearized-gap", water, energy_only(_linearized_gap), frozenset({SYMMETRY}), (_HF,)),
    Method("df-uccsd", _oxygen, energy_only(_df_uccsd), frozenset({SYMMETRY}), (_HF,)),
    Method("casci-gradient", water, _casci_gradient, frozenset({FORCE, SYMMETRY}), (_HF,)),
    Method("open-casscf", _oxygen, energy_only(_open_casscf), frozenset({SYMMETRY}), (_HF,)),
    Method("romp2", lambda: System(np.array([8, 8]), np.array([[0., 0., 0.], [0., 0., 1.2075]])), energy_only(_romp2), frozenset({SYMMETRY}), (_HF,)),
    Method("romp2-gradient", water, evaluator(_romp2_gradient), frozenset({FORCE}), (_HF,)),
    Method("ueom-ea-ccsd", water, energy_only(_ueom_ea_ccsd), frozenset({SYMMETRY}), (_HF,)),
    Method("sf-tda", _methylene, energy_only(lambda frame: _spin_flip(frame, atv.scf.SfTDA, 3)), frozenset({SYMMETRY}), (_HF,)),
    Method("sf-tda-direct", _oxygen, energy_only(lambda f: _spin_flip(f, atv.scf.SfTDA, 4, (9, 7), 0)), frozenset({SYMMETRY}), (_HF,)),
    Method("sf-tdhf", _methylene, energy_only(lambda frame: _spin_flip(frame, atv.scf.SfTDHF, 2)), frozenset({SYMMETRY}), (_HF,)),
    Method("sf-tdhf-direct", _oxygen, energy_only(lambda f: _spin_flip(f, atv.scf.SfTDHF, 3, (9, 7), 0)), frozenset({SYMMETRY}), (_HF,)),
    Method("local-cc", water_pair, energy_only(_local_cc), frozenset({SYMMETRY}), (_HF,)),
    Method("wb97m", water, evaluator(lambda: atv.scf.RKS("6-31G*", "WB97M", tol=1e-11)), frozenset({SYMMETRY, SIZE}), (_HF,), grid=3e-4),
    Method("wb97m-cation", water, evaluator(lambda: atv.scf.UKS("6-31G*", 5, 4, "WB97M", charge=1, tol=1e-11)), frozenset({SYMMETRY}), (_HF,), grid=3e-4),
    Method("wb97m-triplet", _methylene, _wb97m_triplet, frozenset({SIZE}), (_HF,), grid=3e-4),
    Method("wb97m-v", water, energy_only(_vv10), frozenset({SYMMETRY, SIZE}), (_HF,), grid=5e-3),
    Method("uadc3-ip", water, energy_only(_uadc3_ip), frozenset({SYMMETRY}), (_HF,)),
    Method("uadc-cvs-ip", water, energy_only(_uadc_cvs_ip), frozenset({SYMMETRY}), (_HF,)),
    Method("ueom-ip-ccsd", water, energy_only(_ueom_ip_ccsd), frozenset({SYMMETRY}), (_HF,)),
    Method("bse", water, energy_only(_bse), frozenset({SYMMETRY}), (_HF,)),
    Method("ubse", water, energy_only(_ubse), frozenset({SYMMETRY}), (_HF,)),
    Method("excited-state", water, _cis(1), frozenset({FORCE, SYMMETRY}), (_HF,)),
    Method("uks-beta-imom", water, energy_only(_uks_beta_imom), frozenset({SYMMETRY}), (_HF,)),
    Method("uks-tddft-forces", water, _uks_tddft, frozenset({FORCE, SYMMETRY}), (_HF,)),
    Method("d3", water_pair, classical(None, lambda: atv.scf.D3Zero()), _ISOLATED, (_HF,)),
    # B3LYP-D3(BJ) gives a measurable force on this water pair.
    Method("d3bj-atm", water_pair, classical(32., lambda: atv.scf.D3BJ(s8=1.9889, a1=.3981, a2=4.4211, s9=1)), _ISOLATED, (_HF, "ATV_BUILD_NEIGHBOR")),
    Method("d3zero-atm", water_pair, classical(32., lambda: atv.scf.D3Zero(s9=1)), _ISOLATED, (_HF, "ATV_BUILD_NEIGHBOR")),
    # A closer dimer gives a measurable force even with short-range BJ damping.
    Method("d3bj", lambda: replace(water().doubled([2.8, 0.0, 0.5]), units="metal"), classical(None, lambda: atv.scf.D3BJ()), _ISOLATED, (_HF,)),
    Method("d4", water_pair, _d4, _ISOLATED, (_HF,)),
    Method("mbd", lambda: replace(water(), columns={"hirshfeld_ratio": np.array([0.28, 0.39, 0.34])}), energy_only(_mbd), frozenset({SYMMETRY, SIZE}), (_HF,)),
    Method("mbd-forces", water, _mbd_forces, frozenset({FORCE}), (_HF,)),
    Method("hf3c-gcp", water_pair, classical(32.0, lambda: atv.scf.GCP(atv.scf.GCP.Method.HF3c)), _ISOLATED, (_HF,)),
    Method("pbeh3c-gcp", water_pair, classical(32.0, lambda: atv.scf.GCP(atv.scf.GCP.Method.PBEh3c)), _ISOLATED, (_HF,)),
    Method("mol-ts", water, _mol_ts, frozenset({FORCE}), (_HF,)),
    Method("xdm", water, energy_only(_xdm), frozenset({SIZE}), (_HF,)),
    Method("xdm-fixed-forces", water, _xdm_fixed_forces, frozenset({FORCE_SYMMETRY}), (_HF,)),
    # plane waves
    Method("bare-coulomb-ions", hydrogen_cell, evaluator(_bare_coulomb_ions), frozenset({FORCE, STRESS, SYMMETRY}), ("ATV_BUILD_PW",), grid=3e-5),
    Method("projected-bands", silicon_cell, energy_only(_projected_bands), frozenset({SYMMETRY}), ("ATV_BUILD_PW",), grid=3e-5),
    Method("mp3", silicon_cell, evaluator(pw_mp3), frozenset({FORCE}), ("ATV_BUILD_PW",)),
    Method("pw", silicon_cell, _pw, frozenset({FORCE, STRESS, SYMMETRY}), ("ATV_BUILD_PW",), grid=3e-5, strain="volume"),
    Method("pw-offsets", silicon_cell, partial(_pw, offsets=(1, 0, 1)), frozenset({FORCE, STRESS, SYMMETRY}), ("ATV_BUILD_PW",), grid=3e-5, strain="volume"),
    Method("pw-blyp", silicon_cell, partial(_pw, xc="BLYP"), frozenset({STRESS}), ("ATV_BUILD_PW",), strain="volume"),
    Method("pw-pw92", silicon_cell, partial(_pw, xc="PW92"), frozenset({STRESS}), ("ATV_BUILD_PW",), strain="volume"),
    Method("ts", _ts_cell, _pw_ts, frozenset({FORCE, STRESS}), ("ATV_BUILD_PW",), grid=3e-5, strain="volume"),
    Method("gapw-augmentation", water, energy_only(_gapw), frozenset({SIZE}), ("ATV_BUILD_GPW",)),
    Method("gapw-rks", hydrogen_cell, energy_only(_gapw_rks), frozenset({SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4),
    Method("gapw-xc", water, energy_only(lambda f: _gapw(f, pbe_xc=True)), frozenset({SIZE}), ("ATV_BUILD_GPW",)),
    Method("gpw", hydrogen_cell, evaluator(_gpw), frozenset({FORCE, STRESS, SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4, strain="axes"),
    Method("gpw-charged", hydrogen_cell, evaluator(_gpw_h2_plus), frozenset({FORCE, SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4),
    Method("gpw-xdm", hydrogen_cell, energy_only(_gpw_xdm), frozenset({SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4),
    Method("gpw-custom-kind", hydrogen_cell, evaluator(_gpw_custom_kind), frozenset({FORCE, SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4),
    Method("pdos", hydrogen_cell, energy_only(_gpw_pdos), frozenset({SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4),
    Method("mlwf", hydrogen_cell, _gpw_mlwf, frozenset({CENTER_SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4),
    Method("gpw-g0w0", hydrogen_cell, energy_only(_gpw_g0w0), frozenset({SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4),
    Method("gpw-scs-mp2", lambda: _hydrogen_cluster(4), energy_only(_gpw_scs_mp2), frozenset({SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4),
    Method("gpw-ump2", lambda: _hydrogen_cluster(3), energy_only(_gpw_ump2), frozenset({SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4),
    Method("gpw-rpa", hydrogen_cell, energy_only(_gpw_rpa), frozenset({SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4),
    Method("gpw-d2", hydrogen_cell, evaluator(lambda: _gpw(dispersion=atv.pw.D2())), frozenset({FORCE, STRESS}), ("ATV_BUILD_GPW",), grid=1e-4, strain="axes"),
    Method("gpw-u-bands", hydrogen_cell, energy_only(_gpw_u_gap), frozenset({SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4),
    Method("gpw-dispersion-bands", hydrogen_cell, energy_only(_gpw_dispersion_bands), frozenset({SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4),
    Method("gpw-vv10", hydrogen_cell, evaluator(lambda: _gpw(dispersion=atv.gpw.NonlocalCorrelation.vv10, cutoff_ry=100)), frozenset({FORCE}), ("ATV_BUILD_GPW",)),
]
# fmt: on


def _available(flag: str) -> bool:
    if flag == "ATV_BUILD_EVALUATE":
        # _Evaluate also serves other domains when the standalone product is off.
        return extension_available() and getattr(_cpp, "_has_evaluate", False)
    if flag == "ATV_BUILD_NEIGHBOR":
        # NeighborList parameters ship with potentials. The setter needs the neighbor backend.
        return has_domain("potentials") and hasattr(_cpp._Evaluate, "set_neighbor")
    return has_domain(_DOMAIN[flag])


def needs(*flags: str):
    """Skip mark for a build without the ``ATV_BUILD_*`` parts ``flags``."""
    missing = [flag for flag in flags if not _available(flag)]
    return pytest.mark.skipif(bool(missing), reason="needs " + " and ".join(missing))


def method(name: str) -> Method:
    return next(m for m in METHODS if m.name == name)


def cases(argument: str, rows: Iterable[Case]):
    """Parametrize a test over ``rows`` and register them."""
    rows = list(rows)
    CASES.update(row.id for row in rows)
    return pytest.mark.parametrize(argument, [pytest.param(row, id=row.id, marks=needs(*row.needs)) for row in rows])


def claiming(principle: str):
    """Parametrize a test over the methods that claim ``principle``."""
    return cases("method", (m for m in METHODS if principle in m.claims))


def rigid_nvt_samples(rotation):
    """36 dimers and 36 bent trimers with separate baths at unit temperature."""
    z, y, x = np.indices((6, 6, 5)).reshape(3, -1)
    tile = 4 * (3 * z + y // 2)
    ids = tile + np.array([1, 1, 2, 2, 3, 1, 4, 4, 3, 3])[5 * (y % 2) + x]
    spacing = 1.25
    xyz = (np.column_stack([x, y, z]) + 0.5) * spacing
    frame = System(
        np.full(len(ids), 18),
        xyz,
        np.diag([5, 6, 6]) * spacing,
        "lj",
        columns={"body_id": ids.astype(np.uint64), "mass": np.ones(len(ids))},
    ).frame()
    driver = atv.md.MD(units="lj")
    rb = atv.md.integrator.RigidNVT(1.0, 0.05, 0.002)
    driver.set_integrator(rb)
    driver.set_observer(atv.md.InitVelocity(1.0, 71))
    driver.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    driver.set_evaluator(atv.potentials.pair.LJCut(1.0, 1.0, 2.5))
    driver.enable_profiling("off")
    driver.run(frame, 3000)
    # All intrabody edges in a ten-site tile, including each long diagonal.
    a, b = np.array([(0, 1), (0, 5), (1, 5), (2, 3), (4, 8), (4, 9), (8, 9), (6, 7)]).T
    lengths = np.linalg.norm(xyz[a] - xyz[b], axis=1)
    while True:
        driver.run(frame, 15)
        atoms = frame["atoms"]
        pos = np.column_stack([atoms[k] for k in "xyz"]).reshape(-1, 10, 3)
        edges = pos[:, a] - pos[:, b]
        cell = np.array([5, 6, 6]) * spacing
        distances = np.linalg.norm(edges - cell * np.rint(edges / cell), axis=2)
        assert np.max(np.abs(distances - lengths)) < 1e-8
        yield rb.rotational_energy if rotation else rb.translational_energy


class PolarSpectrum(Case):
    name = "phonon-polar-splitting"
    needs = ("ATV_BUILD_VIB",)

    def translation_residual(self):
        unit = System(np.array([11, 17]), np.array([[0.0, 0.0, 0.0], [2.5, 2.5, 2.5]]), 5 * np.eye(3), "metal").frame()
        h = np.kron([[2.0, -2.0], [-2.0, 2.0]], np.eye(3))
        result = atv.vibration.Phonon().run_from_cartesian(unit, h)
        w = atv.vibration.PhononDispersion().gamma_frequencies_cm(
            result,
            unit,
            directions=[[1, 2, 3], [-1, -2, -3]],
            born_charges=[np.eye(3), -np.eye(3)],
            dielectric=4 * np.eye(3),
        )
        # Compare squared frequencies so acoustic roundoff stays linear.
        squared = w * abs(w)
        scale = result.frequencies[-1] ** 2
        return abs(squared[:, :3]) / scale, 1e-12, "1"
