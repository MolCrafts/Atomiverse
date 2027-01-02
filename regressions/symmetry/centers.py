"""Centers and spreads under translation and exchange."""

import numpy as np
from catalog import claiming
from methods.gpw import CENTER_SYMMETRY
from methods.ipea import IpeaObservables
from methods.nddo import NDDO_DIPOLES


@claiming(CENTER_SYMMETRY)
def test_centers_follow_translation_and_exchange(method, check):
    """The two starting gauges agree modulo lattice translations and preserve the spread."""
    system = method.system()
    shift = np.array([0.37, -0.21, 0.53])
    centers, spreads = method.solve(system.frame(), set())
    for name, (positions, widths), offset in (
        ("gauge", (centers[:1], spreads[:1]), 0),
        ("translation", method.solve(system.moved(shift).frame(), set()), shift),
        ("exchange", method.solve(system.swapped(0, len(system.numbers) - 1).frame(), set()), 0),
    ):
        delta = (positions - centers - offset).T
        delta -= system.cell @ np.rint(np.linalg.solve(system.cell, delta))
        check(f"{name}_center", np.linalg.norm(delta, axis=0), method.grid, "A")
        check(f"{name}_spread", abs(widths - spreads), method.grid, "A^2")
