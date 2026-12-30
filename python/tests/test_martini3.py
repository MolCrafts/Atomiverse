"""Martini 3 compiler interface. PairMartini3 pins the periodic DPPC energy and forces in C++."""

import atomiverse as atv
import molpy
import numpy as np
import pytest


def axial():
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(30.0)
    frame.meta["units_style"] = "real"
    a = molpy.Block()
    a["type_id"] = np.full(3, 80013, dtype=np.uint64)
    a["tag"] = np.array([3, 2, 1], dtype=np.int32)
    a["mass"] = np.full(3, 72.0)
    a["charge"] = np.array([1.0, 0.5, -1.0])
    a["x"] = np.array([29.0, 2.0, 5.0])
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
    frame = axial()
    model = atv.forcefield.compile(
        frame,
        pairs={(80013, 80013): (0.47, 0.0)},
        bonds={300: (0.3, 7000)},
        cutoff_nm=1.0,
        dielectric_in=2.0,
        dielectric_out=8.0,
    )
    assert model.units == "real"
    assert model.cutoff == 10
    np.testing.assert_array_equal(model.frame["atoms"]["type_id"], 0)
    np.testing.assert_array_equal(model.frame["bonds"]["type_id"], 0)
    driver = atv.Evaluate(units=model.units)
    driver.set_neighbor(atv.neighbor.NeighborList(model.cutoff, 2.75))
    for evaluator in model.evaluators:
        driver.set_evaluator(evaluator)
    driver.run(model.frame)
    atoms = model.frame["atoms"]
    np.testing.assert_array_equal(atoms["tag"], frame["atoms"]["tag"])
    np.testing.assert_array_equal(frame["atoms"]["type_id"], 80013)
    assert "fx" not in frame["atoms"]
    # Same 1–3 pair as PairMartini3.LaunchExcludesOnlyDirectBondsAcrossCellFace.
    a = -138.93545764438198 / 2
    energy = a * (1 / 0.6 + 0.6**2 / 3 - 4 / 3) / 4.184
    assert model.frame.meta["energy"] == pytest.approx(energy, rel=1e-8, abs=0)
    assert np.column_stack([atoms["f" + k] for k in "xyz"]).shape == (3, 3)


PAIRS = {("Q5", "Q5"): (0.47, 6.45), ("Q5", "C1"): (0.62, 2.046), ("C1", "C1"): (0.47, 3.39)}
BONDS = {300: (0.3, 7000)}
ANGLES = {"tail": (180, 35)}


@pytest.fixture
def beads():
    frame = axial()
    del frame["atoms"]["type_id"]
    frame["atoms"]["type"] = np.array(["Q5", "C1", "C1"])
    angle = molpy.Block()
    for key, index in zip(("atomi", "atomj", "atomk"), range(3), strict=True):
        angle[key] = np.array([index], dtype=np.uint64)
    angle["type"] = np.array(["tail"])
    frame["angles"] = angle
    return frame


def test_compile_martini3_converts_units(beads):
    model = atv.forcefield.compile(frame=beads, pairs=PAIRS, bonds=BONDS, angles=ANGLES, units="metal")
    assert model.units == model.frame.meta["units_style"] == "metal"
    assert model.cutoff == 11
    assert len(model.evaluators) == 3
    assert "type_id" not in beads["atoms"]
    np.testing.assert_array_equal(model.frame["atoms"]["type_id"], [1, 0, 0])


def test_compile_rejects_mixed_inputs(beads):
    with pytest.raises(atv.forcefield.ForceFieldError, match="without a force field"):
        atv.forcefield.compile(object(), beads, pairs=PAIRS)
    with pytest.raises(atv.forcefield.ForceFieldError, match="kspace"):
        atv.forcefield.compile(beads, pairs=PAIRS, kspace_order=5)
    with pytest.raises(TypeError, match="pairs"):
        atv.forcefield.compile(beads, bonds=BONDS)


@pytest.mark.parametrize("key", [("Q5", "C1"), ("C1", "C1")])
def test_compile_martini3_requires_every_pair(beads, key):
    pairs = PAIRS.copy()
    del pairs[key]
    with pytest.raises(atv.forcefield.ForceFieldError, match="missing Martini 3 pair"):
        atv.forcefield.compile(beads, pairs=pairs, bonds=BONDS, angles=ANGLES)


def test_compile_martini3_rejects_asymmetric_table(beads):
    pairs = PAIRS | {("C1", "Q5"): (0.47, 2.046)}
    with pytest.raises(atv.forcefield.ForceFieldError, match="conflicting"):
        atv.forcefield.compile(beads, pairs=pairs, bonds=BONDS, angles=ANGLES)


def test_compile_martini3_requires_angle_parameters(beads):
    with pytest.raises(atv.forcefield.ForceFieldError, match="angle type"):
        atv.forcefield.compile(beads, pairs=PAIRS, bonds=BONDS, angles={"harmonic": (100, 20)})


@pytest.mark.parametrize("fault", ["charge", "mass", "atomi", "nrexcl", "box", "exclusions"])
def test_compile_martini3_rejects_invalid_frame(beads, fault):
    if fault == "charge":
        del beads["atoms"]["charge"]
    elif fault == "mass":
        beads["atoms"]["mass"] = np.full(3, np.nan)
    elif fault == "atomi":
        beads["bonds"]["atomi"] = np.full(2, 3, dtype=np.uint64)
    elif fault == "nrexcl":
        beads.meta["nrexcl"] = 3
    elif fault == "box":
        beads.box = molpy.Box.cube(18.0)
    else:
        beads["exclusions"] = beads["bonds"]
    with pytest.raises(atv.forcefield.ForceFieldError):
        atv.forcefield.compile(beads, pairs=PAIRS, bonds=BONDS, angles=ANGLES)


@pytest.mark.parametrize("cutoff", [None, 5.0])
def test_compile_martini3_requires_covering_list(beads, cutoff):
    model = atv.forcefield.compile_martini3(beads, pairs=PAIRS, bonds=BONDS, angles=ANGLES)
    driver = atv.Evaluate(units=model.units)
    if cutoff is not None:
        driver.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.25))
    driver.set_evaluator(model.evaluators[0])
    with pytest.raises((RuntimeError, ValueError), match=r"(?i)neighbor|cutoff"):
        driver.run(model.frame)
