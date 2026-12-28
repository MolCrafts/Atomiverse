"""Force-only projections through the MD evaluator interface."""

import numpy as np
import pytest

from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

from atomiverse.md import FixLineForce, FixPlaneForce
from atomiverse.md import MD, FixGravity


@pytest.mark.parametrize("fix", [FixLineForce, FixPlaneForce])
def test_constructor_and_device_guard(fix, monkeypatch):
    projection = fix(dx=2, dy=-3, dz=5, type_id=1)
    assert projection.device == "cpu"
    with pytest.raises(AttributeError):
        projection.device = "cuda"
    with pytest.raises(ValueError, match="nonzero"):
        fix(0, 0, 0)
    with pytest.raises(ValueError, match="type_id"):
        fix(1, 0, 0, type_id=0)
    sim = MD(dt=0.01, units="lj")
    monkeypatch.setattr(sim, "device", "cuda")
    with pytest.raises(ValueError, match="same device"):
        sim.set_evaluator(projection)


@pytest.mark.parametrize("fix,sign", [(FixLineForce, 1), (FixPlaneForce, -1)])
def test_run_projects_gravity_before_first_kick(argon_frame, fix, sign):
    sim = MD(dt=0.01, units="lj")
    sim.set_evaluator(fix(1, 1, 0, type_id=1))
    sim.set_evaluator(FixGravity(2, 1, 0, 0))
    sim.run(argon_frame, 1)
    atoms = argon_frame["atoms"]
    np.testing.assert_allclose(atoms["fx"], 39.948)
    np.testing.assert_allclose(atoms["fy"], sign * 39.948)
    np.testing.assert_allclose(atoms["vy"], sign * 0.01)
