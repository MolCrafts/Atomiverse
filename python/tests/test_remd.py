"""Temperature replica exchange on public molpy frames."""

import atomiverse as atv
import numpy as np
import pytest
from _domains import needs

pytestmark = needs("ATV_BUILD_MD", "ATV_BUILD_PATH")


@pytest.mark.parametrize(
    "override",
    [
        dict(temperatures=[1]),
        dict(temperatures=[1, 1]),
        dict(temperatures=[0, 2]),
        dict(temperatures=[1, np.inf]),
        dict(dt=np.nan),
        dict(dt=0),
        dict(steps_per_exchange=0),
        dict(thermostat_tau=-1),
        dict(units="bogus"),
    ],
)
def test_constructor_rejects_invalid_parameters(override):
    with pytest.raises(ValueError, match=r"unknown style|temperatures|dt|steps_per_exchange|thermostat_tau"):
        atv.md.Remd(**(dict(temperatures=[1, 2], dt=0.001, units="lj") | override))


def test_run_requires_spring_and_topology(bonded_frame, argon_frame):
    driver = atv.md.Remd([1, 2], 0.001, units="lj")
    with pytest.raises(ValueError, match="set_evaluator"):
        driver.run(bonded_frame, 1)
    driver.set_evaluator(atv.potentials.bond.Harmonic([1.0], []))
    with pytest.raises(ValueError, match="type_id"):
        driver.run(bonded_frame, 1)
    with pytest.raises(ValueError, match="bonds"):
        driver.run(argon_frame, 1)


@pytest.mark.parametrize("rounds, attempts", [(3, 5), (4, 6)])
def test_run_restarts_streams_and_writes_cold_geometry(bonded_frame, rounds, attempts):
    driver = atv.md.Remd([1, 2, 3, 4], 0.001, 5, 7, 0.1, "lj")
    driver.set_evaluator(atv.potentials.bond.Harmonic([2.5], [1.0]))
    bonded_frame["atoms"]["vx"] = np.arange(4, dtype=float)
    bonded_frame["atoms"]["fx"] = np.arange(4, dtype=float) + 2
    replay = bonded_frame.copy()
    x = np.asarray(replay["atoms"]["x"]).copy()
    driver.run(bonded_frame, rounds)
    accepts = driver.exchange_accepts
    assert driver.exchange_attempts == attempts
    assert not np.array_equal(x, bonded_frame["atoms"]["x"])
    assert np.isfinite(bonded_frame.meta["energy"])
    for key in ("vx", "fx"):
        np.testing.assert_array_equal(bonded_frame["atoms"][key], replay["atoms"][key])
    driver.run(replay, rounds)
    assert driver.exchange_attempts == attempts
    assert driver.exchange_accepts == accepts
    for key in "xyz":
        np.testing.assert_array_equal(bonded_frame["atoms"][key], replay["atoms"][key])
    with pytest.raises(AttributeError):
        driver.exchange_accepts = 0


@pytest.mark.parametrize("mass", [0.0, -1.0, np.inf, np.nan, None])
def test_run_rejects_invalid_replica_before_writeback(bonded_frame, mass):
    driver = atv.md.Remd([1, 2], 0.001, units="lj")
    driver.set_evaluator(atv.potentials.bond.Harmonic([2.5], [1.0]))
    atoms = bonded_frame["atoms"]
    if mass is None:
        for axis in "xyz":
            atoms[axis] = np.zeros(4)
    else:
        atoms["mass"] = np.array([mass, 1.0, 1.0, 1.0])
    bonded_frame.meta["energy"] = 42.0
    original = bonded_frame.copy()
    with pytest.raises(ValueError, match="bond" if mass is None else "mass"):
        driver.run(bonded_frame, 1)
    assert bonded_frame.meta["energy"] == 42.0
    assert driver.exchange_attempts == 0
    for axis in "xyz":
        np.testing.assert_array_equal(bonded_frame["atoms"][axis], original["atoms"][axis])
