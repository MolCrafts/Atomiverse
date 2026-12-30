"""Generalized FENE bonds in both local drivers."""

import atomiverse as atv
import numpy as np
import pytest
from test_bond_harmonic_restrain import _chain

_TABLES = {"K": [30], "R0": [1.5], "E0": [1], "r0": [1], "n": [14], "m": [7]}


def _run(driver_type, r):
    frame = _chain([(3, 4, 5), (3 + r, 4, 5)], [0])
    driver = driver_type(device="cpu", units="lj")
    driver.set_evaluator(atv.potentials.bond.FeneNM(**_TABLES))
    if driver_type is atv.md.MD:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        driver.set_thermo(1, keywords=["pe", "press"])
        driver.run(frame, 0)
    else:
        driver.run(frame)
    return frame


@pytest.mark.parametrize("driver_type", [atv.Evaluate, atv.md.MD])
def test_dimer(driver_type):
    # BondFeneNM.LaunchTalliesUnshiftedCoreAndIndependentRequests pins this dimer.
    frame = _run(driver_type, 0.9375)
    assert frame.meta["energy"] == frame.meta["energy_bond"]
    assert frame.meta["energy_bond"] == pytest.approx(16.043242298164717, rel=1e-8, abs=0)
    assert frame.meta["energy_pair"] == 0
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_allclose(
        np.asarray(atoms["fx"])[order], [32.75515481875391, -32.75515481875391], rtol=1e-8, atol=0
    )
    np.testing.assert_array_equal(atoms["fy"], [0, 0])
    np.testing.assert_array_equal(atoms["fz"], [0, 0])
    np.testing.assert_allclose(frame.meta["stress"], [-30.70795764258179, 0, 0, 0, 0, 0], rtol=1e-8, atol=0)


@pytest.mark.parametrize("driver_type", [atv.Evaluate, atv.md.MD])
def test_fatal_extension(driver_type):
    with pytest.raises(RuntimeError, match="overstretched"):
        _run(driver_type, 1.66)


@pytest.mark.parametrize("name", _TABLES)
def test_read_only_coefficients(name):
    term = atv.potentials.bond.FeneNM(**_TABLES)
    values = getattr(term, name)
    assert values == _TABLES[name]
    values.clear()
    assert getattr(term, name) == _TABLES[name]
    with pytest.raises(AttributeError):
        setattr(term, name, values)
