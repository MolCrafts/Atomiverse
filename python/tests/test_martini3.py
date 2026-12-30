"""OpenMM 8.6.1.dev-b399af4, Reference platform, getState energy and forces.

The example gives the exact coordinates and Martini v3.0.0 DPPC v1 and W tables.
CutoffPeriodic at 1.1 nm without switching or tails. CustomNonbondedForce
uses shifted 12-6, NonbondedForce uses q/sqrt(15), epsilon=0 and D=1e16.
Both omit bonded pairs. Periodic HarmonicBondForce and CustomAngleForce
use k/2 times the squared displacement in length and cosine respectively.
Rows are masks 1, 2, 4, 8, 15 in kJ/mol and kJ/mol/nm, input order.
"""

import runpy
from pathlib import Path

import atomiverse as atv
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
DPPC = runpy.run_path(str(ROOT / "examples/python/martini3.py"))
PIN = np.load(ROOT / "tests/data/reference/martini3_dppc.npy")


def compile_fragment(frame, **kwargs):
    params = {"pairs": DPPC["PAIRS"], "bonds": DPPC["BONDS"], "angles": DPPC["ANGLES"]}
    return atv.forcefield.compile_martini3(frame, **(params | kwargs))


def evaluate(model, term=None):
    driver = atv.Evaluate(units=model.units)
    driver.set_neighbor(atv.neighbor.NeighborList(model.cutoff, 2.75))
    for evaluator in model.evaluators if term is None else [model.evaluators[term]]:
        driver.set_evaluator(evaluator)
    driver.run(model.frame)
    atoms = model.frame["atoms"]
    return np.r_[model.frame.meta["energy"], np.column_stack([atoms["f" + k] for k in "xyz"]).ravel()]


@pytest.mark.parametrize("mask, term", [(1, 0), (2, 0), (4, 1), (8, 2), (15, None)])
def test_compile_martini3_reference(mask, term):
    frame = DPPC["fragment"]()
    tags = np.arange(28, 0, -1, dtype=np.int32)
    frame["atoms"].insert("tag", tags)
    pairs = DPPC["PAIRS"]
    if mask == 1:
        frame["atoms"]["charge"] = np.zeros(28)
    if mask == 2:
        pairs = {key: (s, 0.0) for key, (s, _) in pairs.items()}
    model = compile_fragment(frame, pairs=pairs)
    actual = evaluate(model, term)
    expected = PIN[[1, 2, 4, 8, 15].index(mask)] / np.r_[4.184, np.full(84, 41.84)]
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0)
    np.testing.assert_array_equal(model.frame["atoms"]["tag"], tags)
    assert "type_id" not in frame["atoms"]
    assert "fx" not in frame["atoms"]
    if mask == 15:
        for key, value in zip(
            ("energy_pair", "energy_bond", "energy_angle"), (PIN[:2, 0].sum(), PIN[2, 0], PIN[3, 0]), strict=True
        ):
            assert model.frame.meta[key] == pytest.approx(value / 4.184, rel=1e-8, abs=0)
