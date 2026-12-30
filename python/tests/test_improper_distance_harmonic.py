"""Oriented point-to-plane impropers through Evaluate."""

import atomiverse as atv
import molpy
import numpy as np
import pytest


@pytest.mark.parametrize(
    "coordinate,target,expected",
    [("distance", 0.375, 0.09250320386956533), ("squared_distance", 0.140625, 0.0888239042987473)],
)
def test_run_ordered_distance(coordinate, target, expected):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(32.0)
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    xyz = np.array([[0.375, 4.625, 5.125], [31.625, 4, 4], [0.875, 4.25, 4.375], [31.875, 5.5, 4.75]])
    for axis, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, values.copy())
    atoms.insert("tag", np.array([31, 12, 87, 5], dtype=np.int32))
    atoms.insert("mass", np.ones(4))
    frame["atoms"] = atoms
    block = molpy.Block()
    block.insert("type_id", np.array([0], dtype=np.uint32))
    for row, name in enumerate(("atomi", "atomj", "atomk", "atoml")):
        block.insert(name, np.array([row], dtype=np.uint32))
    frame["impropers"] = block

    driver = atv.Evaluate(units="lj")
    driver.set_evaluator(atv.potentials.improper.DistanceHarmonic(K=[1.75], target=[target], coordinate=coordinate))
    driver.run(frame)

    assert frame.meta["units_style"] == "lj"
    for key in ("energy", "energy_improper"):
        assert frame.meta[key] == pytest.approx(expected, rel=1e-8, abs=0)
    for key in ("fx", "fy", "fz"):
        assert np.asarray(frame["atoms"][key]).shape == (4,)
    assert np.asarray(frame.meta["stress"]).shape == (6,)


def test_read_only_coefficients():
    term = atv.potentials.improper.DistanceHarmonic([2.0], [-0.5])
    assert term.coordinate == "distance"
    for key, expected in (("K", [2.0]), ("target", [-0.5])):
        getattr(term, key)[0] = 9
        assert getattr(term, key) == expected
        with pytest.raises(AttributeError):
            setattr(term, key, [9])
    with pytest.raises(AttributeError):
        term.coordinate = "squared_distance"
    assert atv.potentials.improper.DistanceHarmonic([2.0], [0.25], "squared_distance").coordinate == "squared_distance"


def test_reject_unknown_coordinate():
    with pytest.raises(ValueError, match="coordinate"):
        atv.potentials.improper.DistanceHarmonic([2], [0.5], "absolute")
