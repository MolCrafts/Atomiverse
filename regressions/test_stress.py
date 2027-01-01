"""The virial is the negative derivative of the energy by the strain of the cell."""

import numpy as np
from catalog import claiming
from model import STRESS

STEP = 1e-4  # small: a pair that crosses a cutoff adds an error of this order


def _strains(kind):
    if kind == "volume":
        # Uniform strain has one direction. The central difference samples both signs.
        yield np.eye(3) / np.sqrt(3)
        return
    for sample in np.random.default_rng(5).normal(size=(2, 3, 3)):
        shape = {
            "any": (sample + sample.T) / 2,
            "axes": np.diag(np.diag(sample)),
        }[kind]
        yield shape / np.linalg.norm(shape)


@claiming(STRESS)
def test_stress_is_the_negative_strain_derivative(method, check):
    system = method.system()
    virial = method(system, STRESS).virial
    assert abs(virial).max() > 0.001
    for number, strain in enumerate(_strains(method.strain)):
        far, near = (
            method(system.strained(k * STEP * strain)).energy - method(system.strained(-k * STEP * strain)).energy
            for k in (2, 1)
        )
        slope = (8 * near - far) / (12 * STEP)
        allowed = 10 * method.noise / STEP + 1e-5 * np.linalg.norm(virial)
        check(f"slope_{number}", abs(slope + np.vdot(virial, strain)), allowed, "eV")
