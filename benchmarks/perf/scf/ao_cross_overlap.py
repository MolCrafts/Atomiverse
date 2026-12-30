"""Neutral H-(Gly)n-OH in an extended conformation. Coordinates in angstrom."""

import atomiverse as atv
import molpy
import numpy as np


def chain(residues):
    # Alternating peptide planes with NH2 and COOH termini.
    unit = np.array(
        [
            [0, 0, 0],
            [-0.04, -1.01, 0],
            [1.20, 0.81, 0],
            [1.18, 1.44, 0.89],
            [1.18, 1.44, -0.89],
            [2.48, 0, 0],
            [2.50, -1.23, 0],
        ]
    )
    xyz = []
    direction = 1
    for i in range(residues):
        xyz.extend(unit * [1, direction, 1] + [3.61 * i, 0.70 * (i % 2), 0])
        direction *= -1
    end = [3.61 * residues, 0.70 * (residues % 2), 0]
    xyz.extend([[-0.86, 0.51, 0], end, np.add(end, [0.82, 0.50 * direction, 0])])
    numbers = np.array([7, 1, 6, 1, 1, 6, 8] * residues + [1, 8, 1], dtype=np.uint32)
    source = np.array(xyz)
    target = source + 0.025 * np.sin(np.arange(source.size).reshape(source.shape) * 0.71)
    return numbers, source, target


def frame(numbers, xyz):
    atoms = molpy.Block()
    atoms.insert("atomic_number", numbers)
    mass = {1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999}
    atoms.insert("mass", np.array([mass[z] for z in numbers]))
    for axis, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, column.copy())
    result = molpy.Frame()
    result.meta["units_style"] = "electronic"
    result["atoms"] = atoms
    result.box = molpy.Box.cube(float(np.ptp(xyz[:, 0]) + 30))
    return result


def prepare(residues, occupied_file=""):
    """Solve neutral RHF once or reuse its saved occupied matrix for paired timings."""
    numbers, x, y = chain(residues)
    source, target = frame(numbers, x), frame(numbers, y)
    if occupied_file:
        occupied = np.load(occupied_file)
    else:
        rhf = atv.scf.RHF("6-31G", tol=1e-11, max_iter=200)
        rhf.set_convergence(1e-11, residual=1e-8)
        rhf.calc_energy(source)
        occupied = rhf.occupied_coefficients()  # Requires convergence.
    metric = atv.scf.OrbitalProjection("6-31G", "6-31G").cross_overlap(source, source)
    count = int(numbers.sum()) // 2
    if occupied.shape != (len(metric), count):
        raise ValueError("Expected all occupied neutral RHF orbitals")
    np.testing.assert_allclose(occupied.T @ (metric @ occupied), np.eye(count), atol=1e-9, rtol=0)
    transfer = atv.scf.OrbitalProjection("6-31G", "def2-SVP")
    return transfer, (source, target, occupied)
