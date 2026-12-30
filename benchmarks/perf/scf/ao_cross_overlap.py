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


def prepare(residues):
    numbers, x, y = chain(residues)
    source, target = frame(numbers, x), frame(numbers, y)
    # An S-orthonormal trial occupied space with the neutral electron count.
    # Sine columns mix all AOs. No SCF or column construction is timed.
    metric = atv.scf.OrbitalProjection("6-31G", "6-31G").cross_overlap(source, source)
    m = len(metric)
    k = int(numbers.sum()) // 2
    columns = np.sin(np.pi / (m + 1) * np.arange(1, m + 1)[:, None] * np.arange(1, k + 1))
    factor = np.linalg.cholesky(columns.T @ (metric @ columns))
    coefficients = np.linalg.solve(factor, columns.T).T.copy()
    return source, target, coefficients


def evaluate(source_frame, target_frame, occupied):
    return atv.scf.OrbitalProjection("6-31G", "def2-SVP").project(source_frame, target_frame, occupied)
