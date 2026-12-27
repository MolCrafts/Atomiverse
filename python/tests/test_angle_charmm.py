"""Local registration and per-type CHARMM angle parameters."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

from atomiverse import AngleCharmm
from atomiverse.driver import Evaluate
from atomiverse.potentials.angle import Charmm


def test_constructor_checks_table_lengths():
    assert AngleCharmm is Charmm
    with pytest.raises(ValueError, match="equal length"):
        Charmm([1], [2], [3, 4], [5])


def test_evaluate_endpoint_spring():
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
    driver.set_evaluator(Charmm([2], [np.pi / 2], [2.5], [4]))
    driver.run(frame)
    assert frame.meta["energy"] == pytest.approx(2.5)
    np.testing.assert_allclose(frame["atoms"]["fx"], [-3, 0, 3])
