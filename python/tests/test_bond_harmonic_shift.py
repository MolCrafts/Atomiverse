"""Shifted harmonic bonds in Evaluate and MD."""

import gc

import atomiverse as atv
import numpy as np
import pytest
from test_pair_mirrors import _frame


def test_read_only_parameters():
    values = {"Umin": [2, -1], "r0": [1, 1.5], "rc": [1.5, 1]}
    term = atv.potentials.bond.HarmonicShift(**values)
    assert term.truncate is False
    for key, expected in values.items():
        copy = getattr(term, key)
        assert copy == expected
        copy[0] = 42
        assert getattr(term, key) == expected
        with pytest.raises(AttributeError):
            setattr(term, key, copy)
    with pytest.raises(AttributeError):
        term.truncate = True


def test_evaluate_shifted_bond():
    # The C++ dimer test pins this energy, force and virial at r = 1.25.
    frame = _frame([(0, 0, 0), (1.25, 0, 0)], [0, 0], None, bonds=[(0, 1)])
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_evaluator(atv.potentials.bond.HarmonicShift([2], [1], [1.5], truncate=True))
    driver.run(frame)
    assert frame.meta["energy"] == frame.meta["energy_bond"] == -1.5
    np.testing.assert_array_equal(frame["atoms"]["fx"], [4, -4])
    np.testing.assert_array_equal(frame.meta["stress"], [-5, 0, 0, 0, 0, 0])

    frame["atoms"].insert("x", np.array([10.0, 11.875]))
    driver.run(frame)
    assert frame.meta["energy_bond"] == 0
    np.testing.assert_array_equal(frame["atoms"]["fx"], [0, 0])


def test_mixed_plan_keeps_exclusions():
    frame = _frame([(0, 0, 0), (1.25, 0, 0)], [0, 0], None, bonds=[(0, 1)])
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    driver.set_evaluator(atv.potentials.bond.HarmonicShift([2], [1], [1.5]))
    driver.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5, s12=0))
    driver.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5))
    driver.run(frame)
    # Only the unscaled pair contributes alongside the bond.
    reference = atv.Evaluate(device="cpu", units="lj")
    reference.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    reference.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5))
    mixed = frame.meta["energy"]
    reference.run(frame)
    assert mixed == pytest.approx(frame.meta["energy"] - 1.5)


def test_invalid_tables_raise():
    with pytest.raises(ValueError, match="matching nonempty"):
        atv.potentials.bond.HarmonicShift([2], [], [1.5])


def test_md_retains_temporary_evaluator(bonded_frame):
    driver = atv.md.MD(device="cpu", units="lj")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(1e-5))
    driver.set_evaluator(atv.potentials.bond.HarmonicShift([2], [1], [1.5], truncate=True))
    gc.collect()
    driver.run(bonded_frame, 0)
    # At r = r0, the potential is -Umin.
    assert bonded_frame.meta["energy_bond"] == -2
