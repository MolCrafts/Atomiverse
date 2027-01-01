"""Neutral phosphorothioate chains HO-[P(=S)(OH)-O]n-H in angstrom."""

import numpy as np


def oligomer(repeats):
    unit = np.array([[0, 0, 0], [0.04, -1.04, 1.57], [0.03, -0.91, -1.31], [0.13, -1.87, -1.15], [1.45, 0.72, -0.04]])
    centers = 2.9 * np.arange(repeats)
    xyz = np.tile(unit, (repeats, 1))
    xyz[:, 0] += np.repeat(centers, len(unit))
    ends = [[-1.45, 0.72, -0.04], [-1.69, 1.20, 0.76], [centers[-1] + 1.37, 1.68, 0.15]]
    numbers = [15, 16, 8, 1, 8] * repeats + [8, 1, 1]
    return np.array(numbers, dtype=np.uint32), np.vstack((xyz, ends))


def evaluate(repeats):
    import atomiverse as atv
    import molpy

    numbers, xyz = oligomer(repeats)
    atoms = molpy.Block()
    atoms.insert("atomic_number", numbers)
    for axis, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, column.copy())
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(2.9 * repeats + 20.0)
    method = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob)
    method.set_convergence(1e-10)
    method.set_max_iter(200)
    forces = method.calc_forces(frame)
    return frame.meta["energy"], np.linalg.norm(forces)
