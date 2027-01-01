"""Four velocity Verlet steps of an isolated, distorted water cluster."""

import math

import atomiverse as atv
import molpy
import numpy as np


def cluster(waters):
    # Rotate alternate layers by pi so that their dipoles largely cancel.
    width = math.ceil(waters ** (1 / 3))
    xyz = np.empty((waters, 3, 3))
    for w in range(waters):
        i, j, k = w % width, w // width % width, w // (width * width)
        angle = 0.08 * math.sin(0.7 * w)
        co, si = (-1) ** k * math.cos(angle), (-1) ** k * math.sin(angle)
        oxygen = np.array([5 + 3.2 * i, 5 + 3.2 * j, 5 + 3.2 * k + 0.04 * math.sin(0.3 * w)])
        xyz[w, 0] = oxygen
        for a, (x, y, z) in enumerate(((0.98, 0.02, -0.03), (-0.26, 0.96, 0.12)), 1):
            xyz[w, a] = oxygen + np.array([co * x - si * y, si * x + co * y, z])

    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(10 + 3.2 * width)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.tile(np.array([8, 1, 1], dtype=np.uint32), waters))
    atoms.insert("mass", np.tile([15.9994, 1.00794, 1.00794], waters))
    for axis, column in zip("xyz", xyz.reshape(-1, 3).T, strict=True):
        atoms.insert(axis, column.copy())
    frame["atoms"] = atoms
    return frame


def trajectory(waters):
    frame = cluster(waters)
    se = atv.semiempirical
    method = se.DFTB3(se.DftbSkSet.threeob)
    method.set_hubbard_derivatives(se.k3obHubbardDerivsHa)
    method.set_convergence(1e-10)
    method.set_max_iter(200)
    driver = atv.md.MD(units="metal")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(1e-4))  # ps
    driver.set_evaluator(method)
    driver.run(frame, 4)
    return frame


def evaluate(waters):
    frame = trajectory(waters)
    forces = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
    if not np.isfinite(frame.meta["energy"]) or not np.isfinite(forces).all() or not forces.any():
        raise ValueError("Expected finite energy and nonzero forces after four steps")
    return np.sum(frame["atoms"]["charge"]), np.linalg.norm(forces.sum(axis=0))
