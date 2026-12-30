"""Three unit masses in a periodic LJ box for temperature-control tests."""

import molpy
import numpy as np


def bath_frame(*, interacting, rigid=False):
    x = [(2, 2, 2), (3.25, 2.25, 2.125), (2.25, 3.375, 2.5)] if interacting else [(2, 2, 2), (3, 2, 2), (8, 2, 2)]
    v = [(0, 1, 0), (0, 1, 0), (0, -2, 0)] if rigid else [(1, 1, 1), (-1, -1, -1), (0, 0, 0)]
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(12.0)
    atoms = molpy.Block()
    for key, column in zip(("x", "y", "z", "vx", "vy", "vz"), np.column_stack((x, v)).T, strict=True):
        atoms.insert(key, column.astype(float))
    atoms.insert("tag", np.arange(1, 4, dtype=np.int32))
    atoms.insert("type_id", np.ones(3, dtype=np.uint32))
    atoms.insert("mass", np.ones(3))
    frame["atoms"] = atoms
    return frame
