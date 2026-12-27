"""Build the electronic Frame shared by restricted KS response replays."""

import molpy
import numpy as np


def frame_for(pin):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    for name, values in zip("xyz", np.array(pin["xyz_angstrom"]).T):
        atoms.insert(name, values.copy())
    atoms.insert("atomic_number", np.array(pin["atomic_numbers"], dtype=np.uint32))
    frame["atoms"] = atoms
    return frame
