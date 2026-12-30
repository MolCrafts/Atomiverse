"""Twice the matter has twice the energy: far molecules, or a doubled cell."""

from dataclasses import replace

import numpy as np
from catalog import FORCE, SIZE, claiming


@claiming(SIZE)
def test_two_copies_have_twice_the_energy(method, baseline, check):
    system = method.system()
    one = baseline(method)
    if system.cell is None:
        # The dipole interaction of two waters falls below 1e-8 eV.
        pair = system.doubled([400.0, 0.0, 0.0])
    else:
        pair = replace(system.doubled(system.cell[:, 0]), cell=system.cell * [2, 1, 1])
    two = method(pair, FORCE)
    bound = 20 * method.noise + 1e-7 + 1e-10 * abs(one.energy) + method.grid
    check("energy", abs(two.energy - 2 * one.energy), bound, "eV")
    if one.forces is not None:
        check("forces", abs(two.forces - np.tile(one.forces, (2, 1))), 1e-5 + method.grid, "eV/A")
