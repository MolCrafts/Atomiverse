"""Energy and force symmetry for energy models and independent force fits."""

import numpy as np
from catalog import claiming
from model import FORCE, FORCE_SYMMETRY, SYMMETRY

from symmetry import _rotation


@claiming(SYMMETRY)
def test_energy_and_forces_follow_the_symmetry_of_space(method, baseline, check):
    system = method.system()
    start = baseline(method)
    numbers = system.numbers
    has_forces = start.forces is not None
    allowed = 1e-6 * np.linalg.norm(start.forces) + 1e-7 + method.grid if has_forces else None

    def same(state, what, forces):
        bound = 10 * method.noise + 1e-12 * abs(start.energy) + method.grid
        check(f"{what}_energy", abs(state.energy - start.energy), bound, "eV")
        if has_forces:
            check(f"{what}_forces", abs(state.forces - forces()), allowed, "eV/A")

    if has_forces:
        check("net_force", abs(start.forces.sum(axis=0)), allowed, "eV/A")
    same(method(system.moved([0.37, -0.21, 0.53]), FORCE), "translation", lambda: start.forces)

    i, j = next((i, j) for i in range(len(numbers)) for j in range(len(numbers) - 1, i, -1) if numbers[i] == numbers[j])
    order = np.arange(len(numbers))
    order[[i, j]] = j, i
    same(method(system.swapped(i, j), FORCE), "exchange", lambda: start.forces[order])

    if system.cell is None:
        if has_forces:
            torque = np.cross(system.xyz, start.forces).sum(axis=0)
            check("torque", abs(torque), allowed * max(1, abs(system.xyz).max()), "eV")
        turn = _rotation()
        same(method(system.rotated(turn), FORCE), "rotation", lambda: start.forces @ turn.T)


@claiming(FORCE_SYMMETRY)
def test_predicted_forces_follow_translation_and_exchange(method, check):
    """Independent Cartesian force fits need neither an energy nor a vanishing resultant."""

    def forces(system):
        frame = system.frame()
        method.solve(frame, {FORCE})
        return np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])

    system = method.system()
    start = forces(system)
    check("translation", abs(forces(system.moved([0.37, -0.21, 0.53])) - start), 1e-12, "eV/A")
    last = len(start) - 1
    start[[0, last]] = start[[last, 0]]
    check("exchange", abs(forces(system.swapped(0, last)) - start), 1e-12, "eV/A")
