"""Public drivers and coefficient tables for restricted squared-cosine bends."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import built, needs
from atomiverse._binding import _cpp

pytestmark = needs("ATV_BUILD_POTENTIALS")
_evaluate = pytest.mark.skipif(
    not built("ATV_BUILD_POTENTIALS") or not getattr(_cpp, "_has_evaluate", False),
    reason="needs ATV_BUILD_EVALUATE",
)


def _frame(xyz):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(10.0)
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for key, column in zip("xyz", np.asarray(xyz, dtype=float).T, strict=True):
        atoms.insert(key, column.copy())
    atoms.insert("mass", np.ones(3))
    atoms.insert("type_id", np.zeros(3, dtype=np.uint64))
    frame["atoms"] = atoms
    angles = molpy.Block()
    for key, index in (("atomi", 0), ("atomj", 1), ("atomk", 2), ("type_id", 0)):
        angles.insert(key, np.array([index], dtype=np.uint64))
    frame["angles"] = angles
    return frame


@pytest.fixture(params=[pytest.param("evaluate", marks=_evaluate), pytest.param("md", marks=needs("ATV_BUILD_MD"))])
def driver(request):
    if request.param == "md":
        run = atv.md.MD(device="cpu", units="lj")
        run.set_integrator(atv.md.integrator.VelocityVerlet(1e-5))
        args = (0,)
    else:
        run = atv.Evaluate(device="cpu", units="lj")
        args = ()
    run.set_evaluator(atv.potentials.angle.CosineSquaredRestricted([5.0], [np.deg2rad(107)]))
    return run, args


def test_run_periodic_bend(driver):
    # First periodic triple in AngleCosineSquaredRestricted.LaunchMatchesPeriodicBends.
    frame = _frame([[9.25, 0.25, 0.75], [0.25, 9.75, 0.5], [0.125, 1, 9.875]])
    run, args = driver
    run.run(frame, *args)
    for key in ("energy", "energy_angle"):
        assert frame.meta[key] == pytest.approx(2.5354051684130923, rel=1e-8, abs=0)
    for key in ("fx", "fy", "fz"):
        assert np.shape(frame["atoms"][key]) == (3,)
    assert np.shape(frame.meta["stress"]) == (6,)


@pytest.mark.parametrize(
    "xyz",
    [
        [[2, 1, 1], [1, 1, 1], [0, 1, 1]],
        [[2, 1, 1], [1, 1, 1], [1, 1, 1]],
        [[2, 1, 1], [1, 1, 1], [3, 1, 1]],
        [[0.1, 0.7, 0.3], [0, 0, 0], [0.2, 1.4, 0.6]],
    ],
)
def test_run_rejects_singular_geometry(driver, xyz):
    run, args = driver
    with pytest.raises(RuntimeError, match="singular bend"):
        run.run(_frame(xyz), *args)


def test_constructor_preserves_read_only_tables():
    bend = atv.potentials.angle.CosineSquaredRestricted(K=[1, 3], theta0=[0.4, 1.8])
    assert bend.K == [1, 3]
    assert bend.theta0 == [0.4, 1.8]
    with pytest.raises(AttributeError):
        bend.K = [2, 3]
    with pytest.raises(AttributeError):
        bend.theta0 = [0, 1]
    with pytest.raises(ValueError, match="finite"):
        atv.potentials.angle.CosineSquaredRestricted([5], [np.nan])
