"""Monte Carlo: systems, calls and rows."""

from __future__ import annotations

from dataclasses import replace

import atomiverse as atv
import molpy
import numpy as np
from model import SYMMETRY, Method, energy_only
from systems import (
    three_atoms,
)


def _widom_insertion(frame):
    """One deterministic site, with reduced length 1 Å and energy 1 eV."""
    atoms = frame["atoms"]
    types = np.asarray(atoms["type_id"])
    host, sites = molpy.Frame(), molpy.Frame()
    for target, select in ((host, types != 9), (sites, types == 9)):
        target.box = frame.box
        target.meta["units_style"] = "lj"
        block = molpy.Block()
        for key in ("x", "y", "z", "type_id"):
            block.insert(key, np.asarray(atoms[key])[select])
        target["atoms"] = block
    row = atv.potentials.pair.LJTypeCoeff
    probe = atv.montecarlo.Widom(1.25, 9, [row(9, 0, 0.5, 0.75), row(9, 3, 1, 0.875)], 2.5)
    probe.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    probe.sample(host, sites)
    return probe.trial_energies[0]


# fmt: off
METHODS = [
    Method("widom-mixtures", lambda: replace(three_atoms(), types=np.array([0, 9, 3])), energy_only(_widom_insertion), frozenset({SYMMETRY}), ("ATV_BUILD_MC",)),
]
# fmt: on
