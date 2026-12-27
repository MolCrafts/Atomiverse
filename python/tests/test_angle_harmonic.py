"""Harmonic angles use raw table indices and two minimum-image legs."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

from atomiverse.driver import Evaluate
from atomiverse.potentials.angle import Harmonic


@pytest.fixture
def bend():
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(10.0)
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    atoms.insert("x", np.array([9.0, 0.0, 0.0]))
    atoms.insert("y", np.array([0.0, 0.0, 1.0]))
    atoms.insert("z", np.zeros(3))
    atoms.insert("mass", np.ones(3))
    atoms.insert("type_id", np.ones(3, dtype=np.uint64))
    frame["atoms"] = atoms
    angles = molpy.Block()
    for i, key in enumerate(("atomi", "atomj", "atomk")):
        angles.insert(key, np.array([i], dtype=np.uint64))
    angles.insert("type_id", np.array([2], dtype=np.uint64))
    frame["angles"] = angles
    return frame


def test_evaluate_sparse_periodic_bend(bend):
    driver = Evaluate(device="cpu", units="metal")
    driver.set_evaluator(Harmonic([0, 0, 2], [0, 0, np.pi / 2 - 1]))
    driver.run(bend)
    assert bend.meta["energy_angle"] == pytest.approx(2)
    np.testing.assert_allclose(bend["atoms"]["fy"], [4, -4, 0])
    np.testing.assert_allclose(bend["atoms"]["fx"], [0, 4, -4])


@pytest.mark.parametrize(
    "angles, error, message",
    [
        ([1], RuntimeError, "angle type 2"),
        ([1, 2], ValueError, "equal length"),
    ],
)
def test_evaluate_rejects_bad_coefficients(bend, angles, error, message):
    driver = Evaluate(device="cpu", units="metal")
    with pytest.raises(error, match=message):
        driver.set_evaluator(Harmonic([1], angles))
        driver.run(bend)
