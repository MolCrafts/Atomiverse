"""PBE-D4 analytic forces on the water chains of water_chain.h with an optional methyl radical."""

import atomiverse as atv
import molpy
import numpy as np


def evaluate(waters, radical):
    numbers = [8, 1, 1] * waters
    xyz = np.tile([[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]], (waters, 1))
    xyz[:, 0] += np.repeat(4.0 * np.arange(waters), 3)
    if radical:
        numbers += [6, 1, 1, 1]
        xyz = np.vstack((xyz, [-4.0, 0, 0], [-4.0, 0, 1.08], [-4.0, 0.9353, -0.54], [-4.0, -0.9353, -0.54]))
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    atoms.insert("mass", np.array([15.999, 1.008, 1.008] * waters + [12.011, 1.008, 1.008, 1.008] * radical))
    for axis, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, column.copy())
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(max(40.0, 4.0 * waters + 20.0))

    if radical:
        method = atv.scf.UKS("STO-3G", 5 * waters + 5, 5 * waters + 4, "PBE", max_iter=200)
    else:
        method = atv.scf.RKS("STO-3G", "PBE", max_iter=200)
    method.set_init_guess("minao")
    method.set_grid("Fine")
    method.set_convergence(1e-11, residual=1e-9)
    d4 = atv.scf.D4()
    d4.set_three_body(1)
    method.set_dispersion(d4)
    forces = method.calc_forces(frame)
    if not method.converged():
        raise RuntimeError("PBE did not converge")
    return method.energy(), np.linalg.norm(forces) / (27.211386245988 * 1.8897261245650618)
