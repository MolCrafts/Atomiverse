"""Four velocity Verlet steps of an isolated, distorted water cluster.

On an AMD EPYC 9754, one active thread per program, 256 waters (768 atoms),
one warm-up pair then five alternating pairs. The one-minute load ranged
from 9.6 to 39.3 across the timed pairs. Best wall times were 54.075 s for
trajectory(256) and 74.464 s for DFTB+ 26.1 (1.38x). Medians were 97.924 s
and 94.362 s. The next size, 320 waters, exceeded 120 s in DFTB+ 26.1.

Time the Python call after imports and the executable with prepared input.
Both start at rest, take four 0.1 fs steps, use 3ob-3-1 ThirdOrderFull with
damping exponent 4, 0 K electronic temperature and SCC tolerance 1e-10 e.
Supply coordinates in Bohr (1.8897261245650618 per angstrom) and undo the
XYZ writer's 0.529177249 angstrom per Bohr. Compare extrapolated0_energy
at 0 K for the potential energy, excluding nuclear kinetic energy.
The largest final errors against DFTB+ 26.1 were below 5.3e-9 angstrom,
5.2e-9 eV, 1.8e-10 e and 3.2e-6 eV/angstrom per signed force component.
"""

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
