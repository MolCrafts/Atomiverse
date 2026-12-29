"""Moving or turning a system, or renaming equal atoms, changes no physics."""

import numpy as np
from catalog import FORCE, POLARIZABILITIES, SYMMETRY, cases, claiming


def _rotation():
    """A turn by a general angle about a general axis."""
    matrix, upper = np.linalg.qr(np.random.default_rng(7).normal(size=(3, 3)))
    matrix = matrix * np.sign(np.diag(upper))
    return matrix * np.linalg.det(matrix)


@claiming(SYMMETRY)
def test_energy_and_forces_follow_the_symmetry_of_space(method, baseline, check):
    system = method.system()
    start = baseline(method)
    numbers = system.numbers
    size = np.linalg.norm(start.forces)
    allowed = 1e-6 * size + 1e-7 + method.grid

    def same(state, forces, what):
        bound = 10 * method.noise + 1e-12 * abs(start.energy) + method.grid
        check(f"{what}_energy", abs(state.energy - start.energy), bound, "eV")
        check(f"{what}_forces", abs(state.forces - forces), allowed, "eV/A")

    check("net_force", abs(start.forces.sum(axis=0)), allowed, "eV/A")
    same(method(system.moved([0.37, -0.21, 0.53]), FORCE), start.forces, "translation")

    i, j = next((i, j) for i in range(len(numbers)) for j in range(len(numbers) - 1, i, -1) if numbers[i] == numbers[j])
    order = np.arange(len(numbers))
    order[[i, j]] = j, i
    same(method(system.swapped(i, j), FORCE), start.forces[order], "exchange")

    if system.cell is None:
        torque = np.cross(system.xyz, start.forces).sum(axis=0)
        check("torque", abs(torque), allowed * max(1, abs(system.xyz).max()), "eV")
        turn = _rotation()
        same(method(system.rotated(turn), FORCE), start.forces @ turn.T, "rotation")


@cases("row", POLARIZABILITIES)
def test_polarizability_follows_the_symmetry_of_space(row, check):
    system = row.system()
    alpha = row.tensor(system)
    check("reciprocity", abs(alpha - alpha.T), 1e-8, "a.u.")
    check("translation", abs(row.tensor(system.moved([0.37, -0.21, 0.53])) - alpha), 1e-5, "a.u.")
    check("exchange", abs(row.tensor(system.swapped(1, 2)) - alpha), 1e-5, "a.u.")
    turn = _rotation()
    check("rotation", abs(row.tensor(system.rotated(turn)) - turn @ alpha @ turn.T), 1e-5, "a.u.")
