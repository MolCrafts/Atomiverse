"""Implicit cutoff TIP4P through the local Evaluate binding."""

import math

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv

THETA = math.radians(104.52)


def test_constructor_and_shell_weights():
    pair = atv.potentials.pair.LJCutTip4pCut(1, 2, 0.15, 0.9572, THETA, 0.155, 3.15365, 5)
    assert pair.qdist() == 0.15
    assert pair.alpha() == pytest.approx(0.15 / (0.9572 * math.cos(THETA / 2)))
    assert pair.neighbor_cutoff() == pytest.approx(5.3)
    assert pair.set_special_bonds(0.25, 0.5, 0) is pair


@pytest.mark.parametrize(
    "d, theta, field", [(-1, THETA, "qdist"), (0, math.pi, "theta_hoh")]
)
def test_constructor_rejects_invalid_geometry(d, theta, field):
    with pytest.raises(ValueError, match=field):
        atv.potentials.pair.LJCutTip4pCut(1, 2, d, 0.9572, theta, 1, 3, 5)


@pytest.fixture
def waters():
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(16)
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, 7, dtype=np.int32))
    atoms.insert("type_id", np.array([1, 2, 2] * 2, dtype=np.uint64))
    atoms.insert("mass", np.array([15.9994, 1.008, 1.008] * 2))
    atoms.insert("x", np.array([1, 1.6, 1.6, 4, 4.6, 4.6]))
    atoms.insert("y", np.array([2, 2.7, 1.3] * 2))
    atoms.insert("z", np.ones(6))
    frame["atoms"] = atoms
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_neighbor(atv.neighbor.NeighborList(5.3, 0.1))
    driver.set_evaluator(atv.potentials.pair.LJCutTip4pCut(1, 2, 0.15, 0.9572, THETA, 1, 3, 5))
    return driver, frame


def test_run_keeps_temporary_pair_alive(waters):
    driver, frame = waters
    frame["atoms"].insert("charge", np.zeros(6))
    driver.run(frame)
    # At sigma only the shift at the cutoff remains.
    assert frame.meta["energy"] == pytest.approx(4 * (0.6**6 - 0.6**12))


def test_run_requires_charges(waters):
    driver, frame = waters
    with pytest.raises(RuntimeError, match="PairLJCutTip4pCut requires a charge"):
        driver.run(frame)


@pytest.mark.parametrize(
    "key, values, message",
    [
        ("tag", np.array([1, 2, 7, 4, 5, 6], dtype=np.int32), "hydrogen missing"),
        (
            "type_id",
            np.array([1, 2, 3, 1, 2, 2], dtype=np.uint64),
            "incorrect atom type",
        ),
    ],
)
def test_run_requires_hydrogen_partners(waters, key, values, message):
    driver, frame = waters
    frame["atoms"].insert("charge", np.zeros(6))
    frame["atoms"].insert(key, values)
    with pytest.raises(RuntimeError, match=message):
        driver.run(frame)
