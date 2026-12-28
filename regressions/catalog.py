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
from systems import System, argon, chain, hydrogen_cell, salt, silicon, silicon_cell, water, water_box

FORCE, STRESS, SYMMETRY, SIZE = "force", "stress", "symmetry", "size"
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
    shear: bool = True  # False: the method accepts orthorhombic cells only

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


def classical(cutoff: float, *terms: Callable[[], object]):
    """Terms of a force field in one ``Evaluate``."""

    def solve(frame, want):
        driver = av.Evaluate(units="metal").set_neighbor(av.NeighborList(cutoff, 0.3))
        for term in terms:
            driver.set_evaluator(term())
        driver.run(frame)

    return solve


def evaluator(make: Callable[[], object]):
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


def dftb3():
    method = av.DFTB3(av.DftbSkSet.threeob)
    method.hubbard_du_ha = av.k3obHubbardDerivsHa
    method.scc_tol = 1e-11
    return method


def dftb2(boundary: str):
    method = av.DFTB2(av.DftbSkSet.mio)
    method.boundary = getattr(av.DftbBoundary, boundary)
    method.scc_tol, method.max_scc = 1e-11, 200
    return method


def _pw():
    method = av.pw.PW(potentials=[av.pw.GthPseudopotential(14, "GTH-PBE-q4")], ecut_ry=20, k_mesh=2, xc="PBE")
    method.tol, method.max_iter = 1e-10, 100
    return method


def _gpw():
    kind = av.gpw.Kind(1, "DZV-GTH-PADE", "GTH-PBE-q1")
    return av.gpw.GpwDft([kind], 400, "PBE", tol=1e-9)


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
    Method("ewald", salt, classical(
        5.0,
        lambda: av.PairBuck(1000.0, 0.3, 0.0, 5.0),
        lambda: av.CoulLong(0.7, 5.0),
        lambda: av.KSpaceEwald(0.7),
    ), _CRYSTAL, (_FF, "ATV_BUILD_KSPACE")),
    # semiempirical methods
    Method("am1", water, evaluator(lambda: av.AM1()), _ISOLATED, (_SQM,)),
    Method("rm1", water, evaluator(lambda: av.RM1()), _ISOLATED, (_SQM,)),
    Method("mndo", water, evaluator(lambda: av.MNDO()), _ISOLATED, (_SQM,)),
    Method("pm3", water, evaluator(lambda: av.PM3()), _ISOLATED, (_SQM,)),
    Method("dftb0", water, evaluator(lambda: av.DFTB0()), _ISOLATED, (_SQM,)),
    Method("dftb2", water, evaluator(lambda: dftb2("cluster")), _ISOLATED, (_SQM,)),
    Method("dftb2-periodic", water_box, evaluator(lambda: dftb2("lattice")), _CRYSTAL - {SIZE}, (_SQM,)),
    Method("dftb3", water, evaluator(dftb3), _ISOLATED, (_SQM,)),
    Method("gfn0", water, evaluator(lambda: av.GFN0()), _ISOLATED, (_SQM,)),
    Method("gfn1", water, evaluator(lambda: av.GFN1()), _ISOLATED, (_SQM,)),
    Method("gfn2", water, evaluator(lambda: av.GFN2()), _ISOLATED, (_SQM,)),
    Method("ipea", water, evaluator(lambda: av.IPEA()), _ISOLATED, (_SQM,)),
    # molecular orbitals and densities
    Method("rhf", water, evaluator(lambda: av.RHF("6-31G*", tol=1e-11)), _ISOLATED, (_HF,)),
    Method("rks", water, evaluator(lambda: av.RKS("6-31G*", "PBE", tol=1e-11)), _ISOLATED, (_HF,), grid=3e-4),
    # plane waves
    Method("pw", silicon_cell, evaluator(_pw), frozenset({FORCE, SYMMETRY}), ("ATV_BUILD_PW",), grid=3e-5),
    Method("gpw", hydrogen_cell, evaluator(_gpw), frozenset({FORCE, STRESS, SYMMETRY}), ("ATV_BUILD_GPW",), grid=1e-4, shear=False),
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
