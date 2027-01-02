"""Bond orders and ion dipoles under rigid motion and atom exchange."""

import numpy as np
from catalog import Gfn1Wiberg, Gfn2Wiberg, cases
from methods.gfn1 import gfn1_wiberg_backends
from methods.ipea import IpeaObservables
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
    order = [2, 1, 0]
    transformed = system.swapped(0, 2).rotated(_rotation()).moved([0.37, -0.21, 0.53])
    for device, evaluate in gfn1_wiberg_backends(row):
        orders = evaluate(system)
        check(f"{device}_reciprocity", abs(orders - orders.T), 0, "1")
        check(f"{device}_diagonal", abs(orders.diagonal()), 0, "1")
        check(
            f"{device}_permutation_and_rigid_motion",
            abs(evaluate(transformed) - orders[np.ix_(order, order)]),
            1e-7,
            "1",
        )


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
