"""Distance from the first atom to the moving plane of three partners."""

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv


def test_run_periodic_distance(bonded_frame):
    # Axial case from ImproperDistance.LaunchMatchesPeriodicDistance.
    frame = bonded_frame
    atoms = frame["atoms"]
    atoms["x"] = np.array([0.25, 19.75, 0.75, 19.75])
    atoms["y"] = np.array([1.25, 1.0, 1.0, 2.0])
    atoms["z"] = np.array([2.5, 2.0, 2.0, 2.0])
    frame["impropers"]["type_id"] = np.array([1], dtype=np.uint32)

    driver = atv.Evaluate(units="lj")
    driver.set_evaluator(atv.potentials.improper.Distance(K2=[0, 2.75], K4=[0, 1.125]))
    driver.run(frame)
    assert frame.meta["energy"] == frame.meta["energy_improper"] == 0.7578125
    assert np.shape(frame.meta["stress"]) == (6,)
    assert np.column_stack([frame["atoms"]["f" + key] for key in "xyz"]).shape == (4, 3)


def test_read_only_coefficients():
    term = atv.potentials.improper.Distance(K2=[2.75], K4=[1.125])
    assert term.K2 == [2.75]
    assert term.K4 == [1.125]
    with pytest.raises(AttributeError):
        term.K2 = [0.0]
    with pytest.raises(AttributeError):
        term.K4 = [0.0]


def test_rejects_mismatched_coefficients():
    with pytest.raises(ValueError, match="equal length"):
        atv.potentials.improper.Distance(K2=[2.75], K4=[])
