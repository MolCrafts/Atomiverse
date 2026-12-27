import molpy
import numpy as np


def _frame(distance=3.0, charge=1.0, missing=None):
    f = molpy.Frame()
    f.meta["units_style"] = "real"
    f.box = molpy.Box.cube(20)
    atoms = molpy.Block()
    atoms.insert("x", np.array([5.0, 5.0 + distance]))
    for key in "yz":
        atoms.insert(key, np.full(2, 5.0))
    atoms.insert("tag", np.array([12, 7], dtype=np.int32))
    if missing != "charge":
        atoms.insert("charge", np.array([charge, -charge]))
    if missing != "type_id":
        atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
    f["atoms"] = atoms
    return f
