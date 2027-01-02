"""GFN0 Evaluate on a cubic array of isolated formamide molecules."""

from functools import cache

import atomiverse as atv
import molpy
import numpy as np


@cache
def system(width, device):
    monomer = np.array(
        [
            [0.01, 0.02, -0.03],
            [1.23, 0.03, 0.02],
            [-0.65, 1.19, 0.04],
            [-0.52, -0.93, 0.05],
            [-0.10, 2.02, -0.12],
            [-1.64, 1.17, 0.11],
        ]
    )
    centers = 5.25 * np.indices((width, width, width)).reshape(3, -1).T
    xyz = (centers[:, None, :] + monomer).reshape(-1, 3)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.tile(np.array([6, 8, 7, 1, 1, 1], dtype=np.uint32), width**3))
    atoms.insert("mass", np.tile([12.011, 15.999, 14.007, 1.008, 1.008, 1.008], width**3))
    for key, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, column.copy())
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(16.0 * width)
    frame["atoms"] = atoms
    driver = atv.Evaluate(device=device, units="metal")
    driver.set_neighbor(atv.neighbor.NeighborList(max(32.0, np.linalg.norm(np.ptp(xyz, axis=0)) + 0.1), 0.3))
    driver.set_evaluator(atv.semiempirical.GFN0(device=device, with_forces=True))
    return driver, frame


def evaluate(width, device):
    driver, frame = system(width, device)
    driver.run(frame)
    if abs(np.sum(frame["atoms"]["charge"])) > 1e-10:
        raise ValueError("GFN0 charges do not sum to zero")
    forces = np.column_stack([frame["atoms"]["f" + k] for k in "xyz"])
    return frame.meta["energy"], np.linalg.norm(forces)
