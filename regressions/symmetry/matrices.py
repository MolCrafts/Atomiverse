"""Density and overlap matrices under rigid motion and atom exchange."""

import numpy as np
from catalog import cases
from methods.gfn2 import Gfn2Matrices
from systems import System, water

from symmetry import _rotation


@cases("row", [Gfn2Matrices()])
def test_gfn2_matrices_follow_the_atomic_orbital_basis(row, check):
    system = water()
    turn = _rotation()
    basis = np.eye(6)
    basis[1:4, 1:4] = turn  # Oxygen p orbitals rotate as a Cartesian vector.
    moved = row.matrices(system.rotated(turn).moved([0.37, -0.21, 0.53]))
    swapped = row.matrices(system.swapped(0, 1))
    order = [4, 0, 1, 2, 3, 5]
    # Allow 1e-7 e for two 2e-9 SCC residuals and the orbital response.
    for i, original in enumerate(row.matrices(system)):
        name, unit, tol = (("density", "e", 1e-7), ("overlap", "1", 1e-12))[i]
        check(f"{name}_rigid_motion", abs(moved[i] - basis @ original @ basis.T), tol, unit)
        check(f"{name}_exchange", abs(swapped[i] - original[np.ix_(order, order)]), tol, unit)


@cases("row", [Gfn2Matrices()])
def test_gfn2_density_connects_distant_orbitals(row, check):
    # A uniform H chain extends beyond one SCC tile and the overlap cutoff.
    # Delocalized occupied orbitals still connect its ends.
    xyz = np.zeros((98, 3))
    xyz[:, 0] = 1.1 * np.arange(len(xyz))
    density, overlap = row.matrices(System(np.ones(len(xyz), dtype=int), xyz), neutral=True)
    check("reflection", abs(density - density[::-1, ::-1]), 1e-7, "e")
    check("symmetry", abs(density - density.T), 1e-12, "e")
    # Twice an S-orthogonal projector at 0 K, to roundoff in the contractions.
    check("projector", abs(density @ overlap @ density - 2 * density), 1e-10, "e")
