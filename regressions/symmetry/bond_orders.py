"""Bond orders under rigid motion and atom exchange."""

import numpy as np
from catalog import Gfn1Wiberg, Gfn2Wiberg, cases
from systems import water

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


@cases("row", [IpeaObservables()])
def test_ion_bond_orders_and_dipole_follow_the_frame(row, check):
    system = water()
    orders, dipole = row.evaluate(system)
    turn = _rotation()
    shift = np.array([0.37, -0.21, 0.53])
    moved, moment = row.evaluate(system.swapped(0, 1).rotated(turn).moved(shift))
    order = [1, 0, 2]
    # Allow for two SCC solves at 2e-9 e over a few Bohr. Translation adds Q times the shift.
    check("permutation", abs(moved - orders[np.ix_(order, order)]), 1e-7, "1")
    check("ion_dipole", abs(moment - turn @ dipole - shift * 1.8897261245650618), 1e-7, "e Bohr")


@cases("row", [Gfn2Wiberg()])
def test_bond_orders_follow_both_atom_indices(row, check):
    system = water()
    start = row.orders(system)
    moved = system.rotated(_rotation()).moved([0.37, -0.21, 0.53])
    check("rigid_motion", abs(row.orders(moved) - start), 1e-7, "1")
    order = [1, 0, 2]
    check("exchange", abs(row.orders(system.swapped(0, 1)) - start[np.ix_(order, order)]), 1e-7, "1")


@cases("row", [Gfn1Wiberg()])
def test_thermal_bond_orders_transform_with_both_atom_indices(row, check):
    system = water()
    orders = row.orders(system)
    check("reciprocity", abs(orders - orders.T), 0, "1")
    check("diagonal", abs(orders.diagonal()), 0, "1")
    order = [2, 1, 0]
    transformed = system.swapped(0, 2).rotated(_rotation()).moved([0.37, -0.21, 0.53])
    check("permutation_and_rigid_motion", abs(row.orders(transformed) - orders[np.ix_(order, order)]), 1e-7, "1")
