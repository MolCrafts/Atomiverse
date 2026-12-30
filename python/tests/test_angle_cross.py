"""Cross-angle arguments and results through the public classical drivers."""

import atomiverse as atv
import molpy
import numpy as np
import pytest


@pytest.mark.parametrize("driver", [atv.Evaluate, atv.md.MD])
def test_periodic_triangle(driver):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(10.0)
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    atoms.insert("x", np.array([9.25, 0.25, 0.25]))
    atoms.insert("y", np.array([9.75, 9.75, 1.25]))
    atoms.insert("z", np.full(3, 0.5))
    atoms.insert("mass", np.ones(3))
    atoms.insert("type_id", np.zeros(3, dtype=np.uint64))
    frame["atoms"] = atoms
    angles = molpy.Block()
    for key, value in (("atomi", 0), ("atomj", 1), ("atomk", 2), ("type_id", 0)):
        angles.insert(key, np.array([value], dtype=np.uint64))
    frame["angles"] = angles

    run = driver(device="cpu", units="lj")
    run.set_evaluator(atv.potentials.angle.Cross([3.25], [-1.75], [2.625], [1.05], [1.37], [np.deg2rad(107)]))
    if driver is atv.md.MD:
        run.set_integrator(atv.md.integrator.VelocityVerlet(1e-5))
        run.run(frame, 0)
    else:
        run.run(frame)

    # Planar row of AngleCross.LaunchMatchesLammpsPeriodicTriplets.
    assert frame.meta["units_style"] == "lj"
    assert frame.meta["energy_angle"] == pytest.approx(-0.1483376858547366, rel=1e-8, abs=0)
    assert frame.meta["energy"] == frame.meta["energy_angle"]
    for key in ("fx", "fy", "fz"):
        assert np.asarray(frame["atoms"][key]).shape == (3,)
    assert np.shape(frame.meta["stress"]) == (6,)


def test_constructor_exposes_read_only_tables():
    tables = {"Kss": [3.25], "Kbs0": [-1.75], "Kbs1": [2.625], "r00": [1.05], "r01": [1.37], "theta0": [1.87]}
    term = atv.potentials.angle.Cross(**tables)
    for name, values in tables.items():
        assert getattr(term, name) == values
        with pytest.raises(AttributeError):
            setattr(term, name, [0.0])


def test_constructor_rejects_mismatched_tables():
    with pytest.raises(ValueError, match="equal length"):
        atv.potentials.angle.Cross([3.25], [-1.75, 0.0], [2.625], [1.05], [1.37], [1.87])
