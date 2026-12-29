"""GB-Neck2 through Evaluate, with explicit signed screens and shuffled tags."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS", "ATV_BUILD_NEIGHBOR", "ATV_BUILD_EVALUATE")

import atomiverse as atv

GbN2 = atv.potentials.GbN2

# OpenMM 8.6.1.dev-b399af4 Reference, GBSAGBn2Force, kappa=0, eps=1/78.5.
# Rows contain endpoint flag, periodic flag, group (polar, total, ACE alone),
# xyz (nm), getPotentialEnergy (kJ/mol), getForces (kJ/mol/nm). Positions
# bracket containment, overlap, neck and cutoff edges by 1e-6 nm.
PINS = np.load(Path(__file__).parents[2] / "tests/data/reference/gb_n2.npy")


@pytest.mark.parametrize("index", range(len(PINS)))
def test_run_matches_screening_and_radius_response(index):
    row = PINS[index]
    endpoint, periodic, group = row[:3]
    xyz = row[3:12].reshape(3, 3) * 10
    if not periodic:
        xyz += 8
    frame = molpy.Frame()
    frame.meta["units_style"] = "real"
    frame.box = molpy.Box.cube(25, pbc=[bool(periodic)] * 3)
    atoms = molpy.Block()
    for key, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, values.copy())
    atoms.insert("tag", np.array([12, 7, 19], dtype=np.int32))
    atoms.insert("charge", np.zeros(3) if group == 2 else np.array([0.34, -0.51, 0.0]))
    atoms.insert("type_id", np.arange(3, dtype=np.uint64))
    frame["atoms"] = atoms
    gb = GbN2(
        [1.0, 2.0, 1.8] if endpoint else [1.17, 1.775, 1.8],
        [1.425952, 1.058554, -0.703469],
        [0.78844, 0.733756, 0.867814],
        [0.798699, 0.506378, 0.876635],
        [0.437334, 0.205844, 0.387882],
        mode=GbN2.Mode.CutoffPeriodic if periodic else GbN2.Mode.NoCutoff,
        cutoff=10.0 if periodic else None,
        ace=bool(group),
    )
    driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(10 if periodic else 12, 0))
    driver.set_evaluator(gb).run(frame)
    np.testing.assert_array_equal(frame["atoms"]["tag"], [12, 7, 19])
    assert frame.meta["energy"] == pytest.approx(row[12] / 4.184, rel=1e-8, abs=0)
    forces = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
    np.testing.assert_allclose(forces.ravel(), row[13:] / 41.84, rtol=1e-8, atol=0)
    if group == 0:
        assert gb.ace_energy == 0
    if group == 2:
        assert gb.polar_energy == 0
