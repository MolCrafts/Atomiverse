"""Distance from the first atom to the moving plane of three partners."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), periodic LJ units, pair_style zero 4,
# improper_style distance, improper_coeff 1 2.75 1.125 and 2 0.625 3.25.
# run 0 pre yes post no, thermo_modify norm no. Rows in parameter order contain
# pe, eimp, volume times pxx pyy pzz pxy pxz pyz (zero velocities), gather_atoms f
# by tag (padded to five atoms). Endpoints below use zero-based Frame rows.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/improper_distance.npy")


@pytest.mark.parametrize("md", [False, pytest.param(True, marks=needs("ATV_BUILD_MD"))])
@pytest.mark.parametrize("row", range(6), ids=["plus", "minus", "reverse", "mixed", "flat", "axial"])
def test_run_periodic_distance(row, md):
    xyz = [(11.890625, 0.984375, 0.453125), (11.75, 1, 13.75), (1, 1.25, 0.25), (11.5, 2.5, 0.5)]
    topology = [(0, 1, 2, 3, 1)]
    if row == 1:
        xyz[0] = (0.171875, 1.515625, 13.484375)
    elif row == 2:
        topology = [(0, 1, 3, 2, 1)]
    elif row == 3:
        xyz.append((11.8515625, 1.9140625, 13.9453125))
        topology.append((4, 1, 2, 3, 2))
    elif row >= 4:
        xyz = [(0.25, 1.25, 2 if row == 4 else 2.5), (11.75, 1, 2), (0.75, 1, 2), (11.75, 2, 2)]

    frame = molpy.Frame()
    frame.box = molpy.Box.ortho([12.0, 13.0, 14.0])
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for key, values in zip("xyz", np.array(xyz).T, strict=True):
        atoms.insert(key, values.copy())
    atoms.insert("tag", np.arange(1, len(xyz) + 1, dtype=np.int32))
    atoms.insert("mass", np.ones(len(xyz)))
    atoms.insert("type_id", np.ones(len(xyz), dtype=np.uint64))
    frame["atoms"] = atoms
    terms = molpy.Block()
    for key, column in zip(("atomi", "atomj", "atomk", "atoml", "type_id"), np.array(topology).T, strict=True):
        terms.insert(key, column.astype(np.uint64))
    frame["impropers"] = terms

    driver = (atv.md.MD if md else atv.Evaluate)(units="lj")
    driver.set_evaluator(atv.potentials.improper.Distance([0, 2.75, 0.625], [0, 1.125, 3.25]))
    if md:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        driver.set_thermo(1, keywords=["pe", "press"])
        driver.run(frame, 0)
    else:
        driver.run(frame)
    forces = np.column_stack([frame["atoms"]["f" + key] for key in "xyz"])
    forces = forces[np.argsort(frame["atoms"]["tag"])]
    actual = np.r_[frame.meta["energy"], frame.meta["energy_improper"], frame.meta["stress"], forces.ravel()]
    expected = _PINS[row, : len(actual)]
    np.testing.assert_array_equal(actual[expected == 0], 0.0)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0)
    if row in (0, 1):
        # Barycentric coordinates of the vertex projection on BCD.
        weights = np.array([5 / 8, 1 / 4, 1 / 8])
        np.testing.assert_allclose(forces[1:], -weights[:, None] * forces[0], rtol=1e-8, atol=0)


@pytest.mark.parametrize("key", ["K2", "K4"])
def test_read_only_coefficients(key):
    tables = {"K2": [2.75], "K4": [1.125]}
    term = atv.potentials.improper.Distance(**tables)
    with pytest.raises(AttributeError):
        setattr(term, key, [0.0])
    assert getattr(term, key) == tables[key]
