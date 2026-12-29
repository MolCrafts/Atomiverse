"""The virial is the negative derivative of the energy by the strain of the cell."""

import numpy as np
from catalog import STRESS, claiming

STEP = 1e-4  # small: a pair that crosses a cutoff adds an error of this order


@claiming(STRESS)
def test_stress_is_the_negative_strain_derivative(method):
    system = method.system()
    virial = method(system, STRESS).virial
    assert abs(virial).max() > 0.001
    np.testing.assert_allclose(virial, virial.T)
    for sample in np.random.default_rng(5).normal(size=(2, 3, 3)):
        shape = {
            "any": (sample + sample.T) / 2,
            "axes": np.diag(np.diag(sample)),
            "volume": np.trace(sample) * np.eye(3),
        }[method.strain]
        strain = shape / np.linalg.norm(shape)
        far, near = (
            method(system.strained(k * STEP * strain)).energy - method(system.strained(-k * STEP * strain)).energy
            for k in (2, 1)
        )
        slope = (8 * near - far) / (12 * STEP)
        allowed = 10 * method.noise / STEP + 1e-5 * np.linalg.norm(virial)
        assert abs(slope + np.vdot(virial, strain)) < allowed
