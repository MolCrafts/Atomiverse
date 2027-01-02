"""Every case that the regressions check, collected from ``methods/``.

A test file states one principle and loops over the rows that claim it. To put
a new method under test, add a file with its row to ``methods/`` and its name to
``suite.csv``; no other file changes.
"""

from __future__ import annotations

import pkgutil
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import atomiverse as atv
import methods
import molpy
import numpy as np
import pytest
from atomiverse._binding import _cpp, extension_available, has_domain
from methods.gpw import _gpw
from methods.scf import _water_cation_response
from model import _DOMAIN, _HF, CASES, HARTREE, Case, Method
from systems import (
    System,
    polar_water,
    water,
)

METHODS = [
    row for file in pkgutil.iter_modules(methods.__path__) for row in import_module(f"methods.{file.name}").METHODS
]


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


@dataclass(frozen=True)
class ConfigTemperatureEquilibrium(Case):
    """Independent canonical trajectories in reduced units."""

    lj: bool = False
    cutoff = 2.5
    density = 0.8
    side = 6
    needs = ("ATV_BUILD_MD", "ATV_BUILD_POTENTIALS", "ATV_BUILD_NEIGHBOR")

    @property
    def name(self):
        return "lj-config-temperature" if self.lj else "config-temperature-equilibrium"

    def samples(self, seed):
        side, dt = self.side, 0.002
        n = side**3
        rng = np.random.default_rng(seed)
        xyz = (np.indices((side,) * 3).reshape(3, -1).T + 0.5) / np.cbrt(self.density)
        xyz += rng.uniform(-0.02, 0.02, (n, 3))
        v = rng.normal(size=(n, 3))
        v -= v.mean(axis=0)
        frame = System(
            np.full(n, 18),
            xyz,
            np.eye(3) * side / np.cbrt(self.density),
            "lj",
            types=np.ones(n),
            columns={"mass": np.ones(n), "vx": v[:, 0], "vy": v[:, 1], "vz": v[:, 2]},
        ).frame()
        r = self.cutoff
        observer = atv.md.ConfigurationalTemperature(every=10)
        driver = atv.md.MD(units="lj")
        driver.set_integrator(atv.md.integrator.VelocityVerlet(dt))
        driver.set_neighbor(atv.neighbor.NeighborList(r, 0.3))
        if self.lj:
            driver.set_evaluator(atv.potentials.pair.LJCut(1.0, 1.0, r, energy_shift=True))
        else:
            # Both radial derivatives vanish at the cutoff, so the trace has no surface term.
            driver.set_evaluator(
                atv.potentials.pair.Born([1], [1], [2 / (3 * r**6)], [r / 6], [r], [1.0], [r**2 / 4], r)
            )
        driver.set_thermostat(atv.md.thermostat.CSVR(1.0, 0.1, dt, seed + 10000))
        driver.set_observer(observer)
        driver.enable_profiling("off")
        # Equilibrate for 40 (LJ) or 12 (Born) bath relaxation times plus one step to align
        # each subsequent velocity with the observer's sample at the end of the call.
        driver.run(frame, 2001 if self.lj else 601)
        for _ in range(80):
            driver.run(frame, 10)
            assert observer.samples == 1
            assert 0 < observer.laplacian < np.inf
            yield frame, observer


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


def _available(flag: str) -> bool:
    if flag == "ATV_BUILD_CUDA":
        return extension_available() and hasattr(_cpp, "_CudaEvaluate")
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
