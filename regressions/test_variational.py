"""More freedom in the wave function never raises the energy."""

from itertools import pairwise

import atomiverse as atv
import numpy as np
import pytest
from catalog import needs, paw_cutoff
from systems import System, silicon_cell, water

HARTREE = 27.211386245988


def _run(method, system):
    frame = system.frame()
    method.calc_energy(frame)
    return frame.meta["energy"]


def _basis():
    """Each basis contains the one before it."""
    for name in ("6-31G", "6-31G*"):
        yield name, _run(atv.scf.RHF(name, tol=1e-11), water())


def _configurations():
    """One determinant, an active space, its best orbitals, all determinants."""
    rhf = atv.scf.RHF("STO-3G", tol=1e-12)
    yield "RHF", _run(rhf, water())
    yield "CASCI(4,4)", atv.scf.CASCI(rhf).calc_energy(water().frame(), 4, 4).e_casci * HARTREE
    yield "CASSCF(4,4)", atv.scf.CASSCF(rhf, 4, 4).calc_energy(water().frame()).e_casscf * HARTREE
    yield "FCI", atv.scf.FCI(rhf).calc_energy(water().frame()).e_fci * HARTREE


def _spin():
    """Triplet oxygen with equal, then with separate orbitals for the two spins."""
    oxygen = System(np.array([8, 8]), np.array([[0, 0, 0], [0, 0, 1.2]]))
    yield "ROHF", _run(atv.scf.ROHF("6-31G*", 9, 7, tol=1e-11), oxygen)
    yield "UHF", _run(atv.scf.UHF("6-31G*", 9, 7, tol=1e-11), oxygen)


def _cutoff():
    """Plane waves up to a rising kinetic energy."""
    for cutoff in (8, 12, 16):
        method = atv.pw.PW(potentials=[atv.pw.GthPseudopotential(14, "GTH-PBE-q4")], ecut_ry=cutoff, xc="PBE")
        method.set_k_points(atv.pw.MonkhorstPack((2, 2, 2), gamma_centered=True))
        method.set_convergence(1e-9)
        method.build(silicon_cell().frame())
        yield f"{cutoff} Ry", _run(method, silicon_cell())


ROWS = [
    ("basis", _basis, "ATV_BUILD_HF"),
    ("configurations", _configurations, "ATV_BUILD_HF"),
    ("spin", _spin, "ATV_BUILD_HF"),
    ("cutoff", _cutoff, "ATV_BUILD_PW"),
    ("paw", paw_cutoff, "ATV_BUILD_PW"),
]


@pytest.mark.parametrize("ladder", [pytest.param(f, id=name, marks=needs(flag)) for name, f, flag in ROWS])
def test_energy_falls_with_every_step_of_the_ladder(ladder):
    steps = list(ladder())
    print(steps)
    for (small, high), (large, low) in pairwise(steps):
        assert low < high - 1e-4, f"{large} is not below {small}"
