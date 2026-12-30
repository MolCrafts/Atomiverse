"""Real-order bending through the two local Python drivers."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD", "ATV_BUILD_POTENTIALS")


def _run_bend(xyz, term, md):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(20.0)
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for key, column in zip("xyz", zip(*xyz, strict=True), strict=True):
        atoms.insert(key, np.array(column, dtype=float))
    atoms.insert("type_id", np.zeros(3, dtype=np.uint64))
    atoms.insert("mass", np.ones(3))
    frame["atoms"] = atoms
    angles = molpy.Block()
    for j, key in enumerate(("atomi", "atomj", "atomk")):
        angles.insert(key, np.array([j], dtype=np.uint64))
    angles.insert("type_id", np.zeros(1, dtype=np.uint64))
    frame["angles"] = angles

    driver = (atv.md.MD if md else atv.Evaluate)(device="cpu", units="metal")
    driver.set_evaluator(term)
    if md:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        driver.set_thermo(1, keywords=["pe", "press"])
        driver.run(frame, 0)
    else:
        driver.run(frame)
    return frame


@pytest.mark.parametrize("md", [False, True], ids=["Evaluate", "MD"])
def test_run_bend(md):
    # Same 60° bend as LaunchThirdHarmonicIsStationaryAtSixtyDegrees.
    term = atv.potentials.angle.FourierSimple(K=[2], C=[0.5], n=[-3])
    frame = _run_bend([(1, 1, 0), (0, 0, 0), (0, 1, 1)], term, md)
    assert frame.meta["units_style"] == "metal"
    assert frame.meta["energy"] == frame.meta["energy_angle"] == 1.0
    assert np.shape(frame.meta["stress"]) == (6,)
    for key in ("fx", "fy", "fz"):
        assert frame["atoms"][key].shape == (3,)


@pytest.mark.parametrize("md", [False, True], ids=["Evaluate", "MD"])
def test_run_rejects_fractional_mode_at_oblique_pi(md):
    term = atv.potentials.angle.FourierSimple(K=[1], C=[1], n=[0.5])
    with pytest.raises(RuntimeError, match="no gradient at pi"):
        _run_bend([(0, 0, 0), (1.1, 1.3, 0), (2.2, 2.6, 0)], term, md)


def test_rows_preserve_signed_coefficients():
    term = atv.potentials.angle.FourierSimple(K=[-2], C=[-0.25], n=[-3.5])
    np.testing.assert_array_equal(term.rows, [[-2, -0.25, -3.5]])
    with pytest.raises(AttributeError):
        term.rows = []
