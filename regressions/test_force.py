"""The force is the negative gradient of the energy: F = -dE/dR."""

import numpy as np
from catalog import claiming
from model import FORCE

STEP = 0.005  # [Å]


@claiming(FORCE)
def test_force_is_the_negative_energy_gradient(method, baseline, check):
    system = method.system()
    forces = baseline(method).forces
    assert abs(forces).max() > 0.005  # the system is away from its minimum
    # Two random directions involve every component of every atom.
    for number, sample in enumerate(np.random.default_rng(3).normal(size=(2, *forces.shape))):
        direction = sample / np.linalg.norm(sample)
        far, near = (
            method(system.moved(k * STEP * direction)).energy - method(system.moved(-k * STEP * direction)).energy
            for k in (2, 1)
        )
        slope = (8 * near - far) / (12 * STEP)  # error of order STEP^4
        allowed = 10 * method.noise / STEP + 1e-5 * np.linalg.norm(forces)
        check(f"slope_{number}", abs(slope + np.vdot(forces, direction)), allowed, "eV/A")
