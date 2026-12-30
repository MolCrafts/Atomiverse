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
import molpy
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


def axial(x=(29.0, 2.0, 5.0)):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(30.0)
    frame.meta["units_style"] = "real"
    a = molpy.Block()
    a["type_id"] = np.full(3, 80013, dtype=np.uint64)
    a["mass"] = np.full(3, 72.0)
    a["charge"] = np.array([1.0, 0.5, -1.0])
    a["x"] = np.array(x)
    a["y"] = np.zeros(3)
    a["z"] = np.zeros(3)
    frame["atoms"] = a
    b = molpy.Block()
    b["atomi"] = np.array([0, 1], dtype=np.uint64)
    b["atomj"] = np.array([1, 2], dtype=np.uint64)
    b["type_id"] = np.array([300, 300], dtype=np.uint64)
    frame["bonds"] = b
    return frame


def test_compile_martini3_keeps_13_and_images_bonds():
    # Two 0.3 nm stretches at equilibrium. D=4, rc=1 nm, r13=.6 nm.
    # Only the end charges interact. krf=1/3, crf=4/3, in nm units.
    model = atv.forcefield.compile_martini3(
        axial(),
        pairs={(80013, 80013): (0.47, 0.0)},
        bonds={300: (0.3, 7000)},
        cutoff_nm=1.0,
        dielectric_in=2.0,
        dielectric_out=8.0,
    )
    np.testing.assert_array_equal(model.frame["atoms"]["type_id"], 0)
    np.testing.assert_array_equal(model.frame["bonds"]["type_id"], 0)
    a = -138.93545764438198 / 2
    energy = a * (1 / 0.6 + 0.6**2 / 3 - 4 / 3) / 4.184
    force = -0.6 * a * (0.6**-3 - 2 / 3) / 41.84
    np.testing.assert_allclose(evaluate(model), [energy, force, 0, 0, 0, 0, 0, -force, 0, 0], rtol=1e-8, atol=0)


def test_compile_martini3_cutoff_and_exclusions_are_exact():
    frame = axial(x=(0.0, 3.0, 15.0))
    model = atv.forcefield.compile_martini3(frame, pairs={(80013, 80013): (0.47, 4.0)}, bonds={300: (0.3, 7000)})
    np.testing.assert_array_equal(evaluate(model, 0), 0)


def test_compile_martini3_converts_units():
    # 1 eV/particle = 96.48533212331002 kJ/mol from exact e and N_A.
    model = compile_fragment(DPPC["fragment"](), units="metal")
    assert model.units == model.frame.meta["units_style"] == "metal"
    np.testing.assert_allclose(
        evaluate(model), PIN[4] / 96.48533212331002 / np.r_[1, np.full(84, 10)], rtol=1e-8, atol=0
    )


def test_mixed_cross_fails_the_reference():
    pairs = DPPC["PAIRS"].copy()
    pairs["Q5", "C1"] = (0.47, 2.046)
    wrong = evaluate(compile_fragment(DPPC["fragment"](), pairs=pairs))
    assert abs(wrong[0] * 4.184 - PIN[4, 0]) > 1e-8 * abs(PIN[4, 0])


@pytest.mark.parametrize("key", [("Q5", "C1"), ("W", "W")])
def test_compile_martini3_requires_every_pair(key):
    pairs = DPPC["PAIRS"].copy()
    del pairs[key]
    with pytest.raises(atv.forcefield.ForceFieldError, match="missing Martini 3 pair"):
        compile_fragment(DPPC["fragment"](), pairs=pairs)


def test_compile_martini3_rejects_asymmetric_table():
    pairs = DPPC["PAIRS"] | {("C1", "Q5"): (0.47, 2.046)}
    with pytest.raises(atv.forcefield.ForceFieldError, match="conflicting"):
        compile_fragment(DPPC["fragment"](), pairs=pairs)


def test_compile_martini3_requires_angle_parameters():
    with pytest.raises(atv.forcefield.ForceFieldError, match="angle type"):
        compile_fragment(DPPC["fragment"](), angles={"harmonic": (100, 20)})


@pytest.mark.parametrize("fault", ["charge", "mass", "atomi", "nrexcl", "box", "exclusions"])
def test_compile_martini3_rejects_invalid_frame(fault):
    frame = DPPC["fragment"]()
    if fault == "charge":
        del frame["atoms"]["charge"]
    elif fault == "mass":
        frame["atoms"]["mass"] = np.full(28, np.nan)
    elif fault == "atomi":
        frame["bonds"]["atomi"] = np.full(22, 28, dtype=np.uint64)
    elif fault == "nrexcl":
        frame.meta["nrexcl"] = 3
    elif fault == "box":
        frame.box = molpy.Box.cube(18.0)
    else:
        frame["exclusions"] = frame["bonds"]
    with pytest.raises(atv.forcefield.ForceFieldError):
        compile_fragment(frame)


@pytest.mark.parametrize("cutoff", [None, 5.0])
def test_compile_martini3_requires_covering_list(cutoff):
    model = compile_fragment(DPPC["fragment"]())
    driver = atv.Evaluate(units=model.units)
    if cutoff is not None:
        driver.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.25))
    driver.set_evaluator(model.evaluators[0])
    with pytest.raises((RuntimeError, ValueError), match=r"(?i)neighbor|cutoff"):
        driver.run(model.frame)
