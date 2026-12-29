"""Public registration of periodic point-charge multipoles."""

import molpy
import numpy as np
import pytest
from _domains import built, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse.longrange import PeriodicFMM


def test_periodic_fmm_registration():
    assert atv.longrange.PeriodicFMM is PeriodicFMM
    evaluator = PeriodicFMM(order=30, shells=4, special=[0, 0, 0.5], leaf_capacity=64)
    assert evaluator.device == "cpu"
    for driver in [atv.Evaluate] + ([atv.md.MD] if built("ATV_BUILD_MD") else []):
        simulation = driver(units="lj")
        assert simulation.set_evaluator(evaluator) is simulation


def test_periodic_fmm_rejects_empty_leaves():
    with pytest.raises(ValueError, match="capacity"):
        PeriodicFMM(leaf_capacity=0)


def test_periodic_fmm_accepts_grouped_neutral_charges():
    charges = np.repeat([1.0, 0.1, -1.0, -0.1], 10_000)
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(40.0)
    atoms = molpy.Block()
    atoms.insert("type_id", np.zeros(charges.size, dtype=np.uint64))
    atoms.insert("mass", np.ones(charges.size))
    atoms.insert("charge", charges)
    rows = np.arange(charges.size)
    for i, axis in enumerate("xyz"):
        atoms.insert(axis, ((rows // 40**i) % 40).astype(float))
    frame["atoms"] = atoms
    driver = atv.Evaluate(units="lj")
    driver.set_evaluator(PeriodicFMM(order=8, shells=2, leaf_capacity=128))
    driver.run(frame)
    assert np.isfinite(frame.meta["energy"])
