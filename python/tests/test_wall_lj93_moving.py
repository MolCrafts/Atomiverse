"""Moving LJ 9-3 face registration and schedule access on the public drivers."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")


@pytest.fixture
def slab():
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(12, pbc=[False, True, True])
    atoms = molpy.Block()
    atoms.insert("type_id", np.ones(2, dtype=np.uint32))
    atoms.insert("mass", np.ones(2))
    for key, values in zip("xyz", ([2.95, 8.8], [3.0, 6.0], [3.0, 6.0]), strict=True):
        atoms.insert(key, np.array(values))
        atoms.insert("v" + key, np.zeros(2))
    frame["atoms"] = atoms
    return frame


def test_ramp_is_read_only():
    fixed = atv.md.FixWallLJ93(0, -1, 2, 0.5, 1, 2.5)
    assert fixed.ramp is None
    with pytest.raises(AttributeError):
        fixed.ramp = (2.4, 2, 6)
    face = atv.md.FixWallLJ93(0, -1, 2, 0.5, 1, 2.5, ramp=(2.2, 1, 4))
    assert face.ramp == (2.2, 1, 4)
    with pytest.raises(AttributeError):
        face.ramp = (2.4, 2, 6)


def test_observer_lists_moving_wall():
    with pytest.raises(TypeError, match=r"FixWallLJ93 \(fixed or moving on CPU\)"):
        atv.md.MD(units="lj").set_observer(object())


def test_md_borrows_moving_faces(slab):
    driver = atv.md.MD(units="lj")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(0.002))
    low = atv.md.FixWallLJ93(0, -1, 2, 0.5, 1, 2.5, ramp=(2.2, 0, 4))
    high = atv.md.FixWallLJ93(0, 1, 10, 0.75, 1, 2.5, ramp=(9.8, 0, 4))
    driver.set_evaluator(low)
    driver.set_observer(high)
    driver.run(slab, 2)
    # The high face sees only the second atom in the C++ split-run test.
    assert high.last_reaction == pytest.approx(-1.1898108206611393, rel=1e-8, abs=0)
    assert low.last_reaction != 0
    assert slab["atoms"]["fx"].shape == (2,)


def test_evaluate_uses_initial_plane_and_requires_confinement(slab):
    face = atv.md.FixWallLJ93(0, -1, 2, 0.5, 1, 2.5, ramp=(2.2, 0, 4))
    point = atv.Evaluate(units="lj")
    point.set_evaluator(face)
    point.run(slab)
    assert face.last_reaction > 0
    slab.box = molpy.Box.cube(12, pbc=[False, False, True])
    with pytest.raises(RuntimeError, match="requires periodicity"):
        point.run(slab)


def test_constructor_rejects_invalid_schedule_and_unsupported_device():
    with pytest.raises(ValueError, match="first < last"):
        atv.md.FixWallLJ93(0, -1, 2, 0.5, 1, 2.5, ramp=(2.2, 4, 4))
    with pytest.raises(ValueError, match="cpu"):
        atv.md.FixWallLJ93(0, -1, 2, 0.5, 1, 2.5, ramp=(2.2, 0, 4), device="cuda")
