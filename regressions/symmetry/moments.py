"""Dipoles and quadrupoles of neutral and charged molecules."""

from dataclasses import dataclass

import atomiverse as atv
import numpy as np
from catalog import Gfn2Multipoles, cases
from model import Case
from systems import water

from symmetry import _rotation


@dataclass(frozen=True)
class NddoDipole(Case):
    method: str
    needs = ("ATV_BUILD_SEMIEMPIRICAL",)

    @property
    def name(self):
        return f"{self.method.lower()}-dipole"


@cases("row", [NddoDipole(name) for name in ("AM1", "RM1", "MNDO", "PM3")])
def test_neutral_nddo_dipole_follows_rigid_motion(row, check):
    def solve(geometry):
        method = getattr(atv.semiempirical, row.method)()
        method.set_convergence(1e-11, 1e-12)
        return method.calc_energy(geometry.frame())

    system = water()
    start = solve(system)
    moved = solve(system.moved([0.37, -0.21, 0.53]))
    turn = _rotation()
    rotated = solve(system.rotated(turn))
    # Six AO populations and three s-p terms enter two solves. Allow 1e-8 D
    # for a 1e-11 density residual amplified by lengths up to 2 Å and 4.81 D/(e Å).
    check("translation", abs(moved.dipole_debye - start.dipole_debye), 1e-8, "D")
    check("rotation", abs(rotated.dipole_debye - turn @ start.dipole_debye), 1e-8, "D")
    check("norm", abs(rotated.dipole_norm_debye - start.dipole_norm_debye), 1e-8, "D")


@cases("row", [Gfn1Dipole()])
def test_charged_dipole_follows_rotation_and_translation(row, check):
    system = water()
    dipole = row.dipole(system)
    turn = _rotation()
    shift = np.array([0.37, -0.21, 0.53])
    delta = shift * 1.8897261245650618  # Bohr, net charge +1 e
    # Two densities at 2e-9 e shell tolerance, with six shells over a few Bohr.
    check("rotation_dipole", abs(row.dipole(system.rotated(turn)) - turn @ dipole), 1e-7, "e Bohr")
    check("translation_dipole", abs(row.dipole(system.moved(shift)) - dipole - delta), 1e-7, "e Bohr")


@cases("row", [Gfn2Multipoles()])
def test_charged_molecular_moments_follow_rotation_and_translation(row, check):
    system = water()
    dipole, quad = row.moments(system)
    turn = _rotation()
    rotated_dipole, rotated_quad = row.moments(system.rotated(turn))
    # A 2e-9 SCC residual enters each atomic moment with up to two factors of length.
    check("rotation_dipole", abs(rotated_dipole - turn @ dipole), 1e-7, "e Bohr")
    check("rotation_quadrupole", abs(rotated_quad - turn @ quad @ turn.T), 1e-6, "e Bohr²")
    shift = np.array([0.37, -0.21, 0.53])
    moved_dipole, moved_quad = row.moments(system.moved(shift))
    delta = shift * 1.8897261245650618  # Bohr, net charge +1 e
    check("translation_dipole", abs(moved_dipole - dipole - delta), 1e-7, "e Bohr")
    cross = np.outer(delta, dipole)
    change = cross + cross.T + np.outer(delta, delta)
    expected = quad + 1.5 * change - 0.5 * np.trace(change) * np.eye(3)
    check("translation_quadrupole", abs(moved_quad - expected), 1e-6, "e Bohr²")
