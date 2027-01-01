"""What a row of the regressions is, and the systems and calls that several methods share."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import atomiverse as atv
import molpy
import numpy as np
from atomiverse._binding import DOMAINS
from systems import (
    System,
    argon,
    water_box,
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


def rhf_sto3g():
    method = atv.scf.RHF("STO-3G", tol=1e-11, max_iter=200)
    method.set_convergence(1e-11, residual=1e-8)
    method.set_init_guess("hcore")
    return method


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


def _skew_water():
    return water_box().strained(np.array([[0, 0.12, -0.06], [0, 0, 0.08], [0, 0, 0]]))


def _tilted_methylene():
    return System(np.array([6, 1, 1]), np.array([[0.0, 0.0, 0.0], [1.08, 0.08, -0.02], [-0.63, 0.94, 0.11]]))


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


FORCE_SYMMETRY = "force-symmetry"


_ISOLATED = frozenset({FORCE, SYMMETRY, SIZE})


_CRYSTAL = frozenset({FORCE, STRESS, SYMMETRY, SIZE})


_FF, _SQM, _HF = "ATV_BUILD_POTENTIALS", "ATV_BUILD_SEMIEMPIRICAL", "ATV_BUILD_HF"


_PAIRS = (_FF, "ATV_BUILD_NEIGHBOR")
