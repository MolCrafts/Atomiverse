"""Local registration and per-type Fourier angle parameters."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

from atomiverse import AngleFourier
from atomiverse.driver import Evaluate
from atomiverse.potentials.angle import Fourier


def test_constructor_checks_table_lengths():
    assert AngleFourier is Fourier
    with pytest.raises(ValueError, match="equal length"):
        Fourier([1], [2], [3, 4], [5])


def test_evaluate_right_angle():
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(20.0)
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    atoms.insert("x", np.array([3.0, 0.0, 0.0]))
    atoms.insert("y", np.array([0.0, 0.0, 4.0]))
    atoms.insert("z", np.zeros(3))
    atoms.insert("type_id", np.ones(3, dtype=np.uint64))
    atoms.insert("mass", np.ones(3))
    frame["atoms"] = atoms
    angles = molpy.Block()
    for i, key in enumerate(("atomi", "atomj", "atomk")):
        angles.insert(key, np.array([i], dtype=np.uint64))
    angles.insert("type_id", np.array([0], dtype=np.uint64))
    frame["angles"] = angles
    driver = Evaluate(device="cpu", units="metal")
    driver.set_evaluator(Fourier(K=[2], C0=[3], C1=[6], C2=[1]))
    driver.run(frame)
    assert frame.meta["energy"] == pytest.approx(4)
    np.testing.assert_allclose(frame["atoms"]["fx"], [0, 3, -3])
