"""Finite formamide stacks with N-H...O bonds along the first translation."""

import numpy as np


def cluster(width):
    monomer = np.array(
        [
            [0, 0, 0],
            [1.21, 0.04, -0.03],
            [-0.68, 1.17, 0.10],
            [-0.55, -0.93, 0.04],
            [-0.21, 2.02, 0.36],
            [-1.67, 1.13, -0.11],
        ]
    )
    lattice = np.array([[4.78, -0.95, 0.0], [0, 5.2, 0], [0, 0, 4.1]])
    indices = np.indices((width, width, width)).reshape(3, -1).T
    positions = indices[:, None, :] @ lattice + monomer
    # Rotate alternate layers around their centers to balance the dipoles.
    center = (width - 1) * lattice[:2, :2].sum(axis=0) / 2
    odd = indices[:, 2] % 2 == 1
    positions[odd, :, :2] = 2 * center - positions[odd, :, :2]
    return positions.reshape(-1, 3)


def evaluate(width):
    import atomiverse as atv
    import molpy

    atoms = molpy.Block()
    atoms.insert("atomic_number", np.tile(np.array([6, 8, 7, 1, 1, 1], dtype=np.uint32), width**3))
    for axis, column in zip("xyz", cluster(width).T, strict=True):
        atoms.insert(axis, column.copy())
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(8.0 * width + 20.0)
    se = atv.semiempirical
    method = se.DFTB3(se.DftbSkSet.threeob)
    method.set_hubbard_derivatives(se.k3obHubbardDerivsHa)
    method.set_third_order(se.DftbThirdOrder.diagonal)
    method.set_convergence(1e-10)
    method.set_max_iter(200)
    forces = method.calc_forces(frame)
    return frame.meta["energy"], np.linalg.norm(forces)
