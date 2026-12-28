"""Every method that the regressions check, one row each.

A test file states one principle and loops over the rows that claim it. To put
a new method under test, add a row to ``METHODS``; no test file changes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import atomiverse as av
import numpy as np
import pytest
from atomiverse._binding import DOMAINS, has_domain
from systems import (
    System,
    argon,
    chain,
    charged_chain,
    hydrogen_cell,
    polar_water,
    salt,
    silicon,
    silicon_cell,
    water,
    water_box,
    water_pair,
)

FORCE, STRESS, SYMMETRY, SIZE = "force", "stress", "symmetry", "size"
HARTREE = 27.211386245988  # [eV]
_DOMAIN = {flag: module for module, (flag, _) in DOMAINS.items()}


@dataclass(frozen=True)
class State:
    """What a method publishes on the Frame: [eV], [eV/Å], [eV]."""

    energy: float
    forces: np.ndarray
    virial: np.ndarray | None  # -dE/d(strain), 3 x 3


@dataclass(frozen=True)
class Method:
    name: str
    system: Callable[[], System]
    solve: Callable[[object, set], None]  # (frame, what is wanted of FORCE, STRESS)
    claims: frozenset
    needs: tuple[str, ...]  # ATV_BUILD_* flags
    noise: float = 1e-9  # reproducibility of the energy under a small change [eV]
    grid: float = 0.0  # what a real-space grid, fixed in space, adds to the errors [eV/Å and eV]
    # Strains that the stress is tested with: "any"; "axes" for a method that accepts orthorhombic cells only;
    # "volume" where only a uniform strain leaves the basis as it is.
    strain: str = "any"

    def __call__(self, system: System, *want: str) -> State:
        frame = system.frame()
        self.solve(frame, set(want))
        atoms = frame["atoms"]
        forces = np.column_stack([atoms["f" + k] for k in "xyz"]) if FORCE in want else None
        virial = None
        if STRESS in want:
            xx, yy, zz, xy, xz, yz = frame.meta["stress"]
            virial = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        return State(frame.meta["energy"], forces, virial)


def classical(cutoff: float | None, *terms: Callable[[], object]):
    """Terms of a force field in one ``Evaluate``. ``None``: terms of a molecule in open space, without a pair list."""

    def solve(frame, want):
        driver = av.Evaluate(units="metal")
        if cutoff is not None:
            driver.set_neighbor(av.NeighborList(cutoff, 0.3))
        for term in terms:
            driver.set_evaluator(term())
        driver.run(frame)

    return solve


def evaluator(make: Callable[[], object]):
    """A method that ``single_point`` runs."""

    def solve(frame, want):
        method = make()
        if FORCE in want and hasattr(method, "with_forces"):
            method.with_forces = True
        av.single_point(frame, method)

    return solve


def solver(make: Callable[[], object]):
    """A method with its own ``run``, ``forces`` and ``stress``."""

    def solve(frame, want):
        method = make()
        if hasattr(method, "build"):
            method.build(frame)
        if not want:
            method.run(frame)
        if FORCE in want:
            method.forces(frame)
        if STRESS in want:
            method.stress(frame)

    return solve


def ionic(reciprocal: Callable[[], object]):
    """A salt with the reciprocal part of the Coulomb sum from ``reciprocal``."""
    return classical(5.0, lambda: av.PairBuck(1000.0, 0.3, 0.0, 5.0), lambda: av.CoulLong(0.7, 5.0), reciprocal)


def energy_only(energy: Callable[[object], float]):
    """A method without forces: ``energy(frame)`` [eV]. The forces are its central differences."""

    def solve(frame, want):
        value = energy(frame)
        if FORCE in want:
            step = 0.005  # [Å], error of order step^4
            for k in "xyz":
                x, slope = np.array(frame["atoms"][k]), np.zeros(len(frame["atoms"][k]))
                for i in range(len(x)):
                    for shift, weight in ((-2, 1), (-1, -8), (1, 8), (2, -1)):
                        frame["atoms"][k] = x + shift * step * (np.arange(len(x)) == i)
                        slope[i] += weight * energy(frame) / (12 * step)
                frame["atoms"][k] = x
                frame["atoms"].insert("f" + k, -slope)
        frame.meta["energy"] = value

    return solve


def dftb2(boundary: str):
    method = av.DFTB2(av.DftbSkSet.mio)
    method.boundary = getattr(av.DftbBoundary, boundary)
    method.scc_tol, method.max_scc = 1e-11, 200
    return method


def _mp2(frame):
    return av.MP2(av.RHF("6-31G*", tol=1e-12)).run(frame).e_tot * HARTREE


def _cis(state: int):
    """The energy and the forces of an excited singlet."""

    def solve(frame, want):
        reference = av.RHF("6-31G", tol=1e-12)
        reference.run(frame)
        excited = av.TDA(reference)
        energy = frame.meta["energy"] + excited.run(state + 1).energy_ev[state]
        if FORCE in want:
            for k, column in zip("xyz", excited.forces(frame, state=state).T):
                frame["atoms"].insert("f" + k, column.copy())
        frame.meta["energy"] = energy

    return solve


def _d4(frame, want):
    method = av.D4()
    if FORCE in want:
        for k, column in zip("xyz", method.forces(frame).T):  # [Ha/Bohr]
            frame["atoms"].insert("f" + k, column * HARTREE / 0.529177210903)
    frame.meta["energy"] = method.energy(frame) * HARTREE


def _pw(frame, want):
    """The cutoff follows the volume: a uniform strain changes no plane wave of the basis."""

    def make():
        cutoff = 20 * (silicon_cell().volume / frame.box.volume()) ** (2 / 3)
        method = av.pw.PW(potentials=[av.pw.GthPseudopotential(14, "GTH-PBE-q4")], ecut_ry=cutoff, k_mesh=2, xc="PBE")
        method.tol, method.max_iter = 1e-10, 100
        return method

    solver(make)(frame, want)


def _gpw(**options):
    kind = av.gpw.Kind(1, "DZV-GTH-PADE", "GTH-PBE-q1")
    return av.gpw.GpwDft([kind], 400, "PBE", tol=1e-9, **options)


# The minimum of the pair energy at half coupling: a pair that crosses the cutoff there feels no force.
_SOFT_CUT = 1.75 ** (1 / 6) * 3.4
# J. Tersoff, Phys. Rev. B 38, 9902 (1988), the set Si(C).
_TERSOFF = "Si Si Si 3.0 1.0 1.3258 4.8381 2.0417 0.0 22.956 0.33675 1.3258 95.373 3.0 0.2 3.2394 3264.7"


_ISOLATED = frozenset({FORCE, SYMMETRY, SIZE})
_CRYSTAL = frozenset({FORCE, STRESS, SYMMETRY, SIZE})
_FF, _SQM, _HF = "ATV_BUILD_POTENTIALS", "ATV_BUILD_SEMIEMPIRICAL", "ATV_BUILD_HF"

METHODS = [
    # force fields
    Method("lj", argon, classical(8.5, lambda: av.PairLJCut(0.0104, 3.4, 8.5)), _CRYSTAL, (_FF,)),
    Method("sw", silicon, classical(3.8, lambda: av.StillingerWeber("Si")), _CRYSTAL, (_FF,)),
    Method("bonded", chain, classical(
        4.0,
        lambda: av.BondHarmonic([0.0, 15.0], [0.0, 1.53]),
        lambda: av.AngleHarmonic([0.0, 2.5], [0.0, 1.95]),
        lambda: av.DihedralFourier([[], [av.TorsionTerm(0.06, 3, 0.0), av.TorsionTerm(0.02, 1, 0.0)]]),
    ), _ISOLATED, (_FF,)),
    Method("molecule", charged_chain, classical(
        12.0,
        lambda: av.PairLJCut(0.005, 3.3, 12.0, s12=0, s13=0, s14=0.5),
        lambda: av.PairCoulCut(12.0, s12=0, s13=0, s14=0.8),
    ), _ISOLATED, (_FF,)),
    Method("tersoff", silicon, classical(3.2, lambda: av.Tersoff(_TERSOFF, {14: "Si"})), _CRYSTAL, (_FF,)),
    Method("soft-core", argon, classical(_SOFT_CUT, lambda: av.potentials.pair.LJSoft(0.0104, 3.4, _SOFT_CUT, lambda_=0.5)), _CRYSTAL, (_FF,)),
    Method("born-solvent", polar_water, classical(None, lambda: av.GbObc2([1.5, 1.2], [0.85, 0.85])), _ISOLATED, (_FF,)),
    Method("ewald", salt, ionic(lambda: av.KSpaceEwald(0.7)), _CRYSTAL, (_FF, "ATV_BUILD_KSPACE")),
    Method("pme", salt, ionic(lambda: av.KSpacePME(0.7, 0.35, 6)), _CRYSTAL, (_FF, "ATV_BUILD_KSPACE"), grid=1e-4),
    Method("pppm", salt, ionic(lambda: av.KSpacePPPM(0.7, 0.35, 7)), _CRYSTAL, (_FF, "ATV_BUILD_KSPACE"), grid=1e-5),
    # semiempirical methods
    Method("am1", water, evaluator(lambda: av.AM1()), _ISOLATED, (_SQM,)),
    Method("dftb2", water, solver(lambda: dftb2("cluster")), _ISOLATED, (_SQM,)),
    Method("dftb2-periodic", water_box, solver(lambda: dftb2("lattice")), _CRYSTAL - {SIZE}, (_SQM,)),
    Method("gfn0", water, evaluator(lambda: av.GFN0()), _ISOLATED, (_SQM,)),
    Method("gfn1", water, solver(lambda: av.GFN1()), _ISOLATED, (_SQM,)),
    Method("gfn2", water, evaluator(lambda: av.GFN2()), _ISOLATED, (_SQM,)),
    Method("ipea", water, evaluator(lambda: av.IPEA()), _ISOLATED, (_SQM,)),
    # molecular orbitals and densities
    Method("rhf", water, solver(lambda: av.RHF("6-31G*", tol=1e-11)), _ISOLATED, (_HF,)),
    Method("rks", water, solver(lambda: av.RKS("6-31G*", "PBE", tol=1e-11)), _ISOLATED, (_HF,), grid=3e-4),
    Method("mp2", water, energy_only(_mp2), frozenset({SYMMETRY, SIZE}), (_HF,)),
    Method("excited-state", water, _cis(1), frozenset({FORCE, SYMMETRY}), (_HF,)),
    Method("d3", water_pair, classical(None, lambda: av.D3Zero()), _ISOLATED, (_HF,)),
    Method("d4", water_pair, _d4, _ISOLATED, (_HF,)),
    # plane waves
    Method("pw", silicon_cell, _pw, frozenset({FORCE, STRESS, SYMMETRY}), ("ATV_BUILD_PW",), grid=3e-5, strain="volume"),
    Method("gpw", hydrogen_cell, solver(_gpw), frozenset({FORCE, STRESS, SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4, strain="axes"),
    Method("gpw-d2", hydrogen_cell, solver(lambda: _gpw(dispersion=av.pw.D2())), frozenset({FORCE, STRESS}), ("ATV_BUILD_GPW",), grid=1e-4, strain="axes"),
]


def needs(*flags: str):
    """Skip mark for a build without the ``ATV_BUILD_*`` parts ``flags``."""
    missing = [flag for flag in flags if not has_domain(_DOMAIN[flag])]
    return pytest.mark.skipif(bool(missing), reason="needs " + " and ".join(missing))


def method(name: str) -> Method:
    return next(m for m in METHODS if m.name == name)


def claiming(principle: str):
    """Parametrize a test over the methods that claim ``principle``."""
    rows = [pytest.param(m, id=m.name, marks=needs(*m.needs)) for m in METHODS if principle in m.claims]
    return pytest.mark.parametrize("method", rows)
