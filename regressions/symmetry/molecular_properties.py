"""Fitted charges and polarizabilities under rigid motion and atom exchange."""

import numpy as np
from catalog import CHARGE_FITS, POLARIZABILITIES, ChargeFit, cases

from symmetry import _rotation


@cases("row", [*POLARIZABILITIES, *CHARGE_FITS])
def test_molecular_properties_follow_the_symmetry_of_space(row, check):
    system = row.system()
    shift = np.array([0.37, -0.21, 0.53])
    turn = _rotation()
    moved = system.moved(shift)
    rotated = system.rotated(turn)
    if isinstance(row, ChargeFit):
        bound, unit = 1e-10, "e"
        probes = row.probes
        start = row.charges(system, probes)
        translation = row.charges(moved, probes + shift) - start
        turned = probes @ turn.T
        rotation = np.stack([row.charges(rotated, turned), row.charges(rotated.moved(shift), turned + shift)]) - start
        permuted = system
        for i in range(len(system.numbers) - 1, 0, -1):
            permuted = permuted.swapped(i - 1, i)
        exchange = row.charges(permuted, probes) - np.roll(start, 1, axis=-1)
    else:
        bound, unit = 1e-5, "a.u."
        alpha = row.tensor(system)
        check("reciprocity", abs(alpha - alpha.T), 1e-8, unit)
        translation = row.tensor(moved) - alpha
        rotation = row.tensor(rotated) - turn @ alpha @ turn.T
        exchange = row.tensor(system.swapped(1, 2)) - alpha
    check("translation", abs(translation), bound, unit)
    check("exchange", abs(exchange), bound, unit)
    check("rotation", abs(rotation), bound, unit)
