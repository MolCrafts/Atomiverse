"""More freedom in the wave function never raises the energy."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import pairwise

import atomiverse as atv
import numpy as np
from catalog import cases, cpcm_ks_basis, paw_cutoff, pb_dielectric, uks_selection
from model import HARTREE, Case
from systems import System, silicon_cell, water


def _run(method, system):
    frame = system.frame()
    method.calc_energy(frame)
    return frame.meta["energy"]


def _basis():
    """Each basis contains the one before it."""
    for name in ("6-31G", "6-31G*"):
        yield name, _run(atv.scf.RHF(name, tol=1e-11), water())


def _cpcm_uhf():
    """Polarize the water cation in the same cavity with nested Cartesian bases."""
    for basis in ("6-31G", "6-31G*"):
        method = atv.scf.UHFCPCM(basis, 5, 4, charge=1)
        method.set_convergence(1e-11, residual=1e-9)
        method.set_damping(0.0)
        method.set_diis(8, 1)
        energy = _run(method, water())
        assert method.converged()
        yield basis, energy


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


@dataclass(frozen=True)
class Ladder(Case):
    name: str
    steps: Callable[[], Iterator[tuple[str, float]]]  # what is solved and its energy [eV], less free first
    needs: tuple[str, ...]


ROWS = [
    Ladder("basis", _basis, ("ATV_BUILD_HF",)),
    Ladder("configurations", _configurations, ("ATV_BUILD_HF",)),
    Ladder("cpcm-rks", lambda: cpcm_ks_basis(0), ("ATV_BUILD_HF",)),
    Ladder("cpcm-uhf", _cpcm_uhf, ("ATV_BUILD_HF",)),
    Ladder("cpcm-uks", lambda: cpcm_ks_basis(1), ("ATV_BUILD_HF",)),
    Ladder("spin", _spin, ("ATV_BUILD_HF",)),
    Ladder("uks-cvs", lambda: uks_selection("cvs"), ("ATV_BUILD_HF",)),
    Ladder("uks-rew", lambda: uks_selection("rew"), ("ATV_BUILD_HF",)),
    Ladder("cutoff", _cutoff, ("ATV_BUILD_PW",)),
    Ladder("paw", paw_cutoff, ("ATV_BUILD_PW",)),
    Ladder("pb-molecular", pb_dielectric, ("ATV_BUILD_POTENTIALS",)),
]


@cases("row", ROWS)
def test_energy_falls_with_every_step_of_the_ladder(row, check):
    for (small, high), (large, low) in pairwise(row.steps()):
        check(f"from {small} to {large}", low - high, -1e-4, "eV")
