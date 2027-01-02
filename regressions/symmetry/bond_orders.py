"""Bond orders under rigid motion and atom exchange."""

import numpy as np
from catalog import Gfn1Wiberg, Gfn2Wiberg, cases
from systems import water

from symmetry import _rotation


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
